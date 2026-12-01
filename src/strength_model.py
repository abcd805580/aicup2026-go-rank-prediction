"""強度分數模型（v2026-11-11）：每一手一個分數 β，很多手平均之後才要求「高等級的平均高於低等級」。

依據
----
* Chen, Shih, Wu — Strength Estimation and Human-Like Strength Adjustment in Games（ICLR 2025）：
  generalized Bradley-Terry 的 listwise 損失。每個等級取一批 (局面, 這一手)，分數取平均（= 強度的幾何平均），
  損失只要求各等級的平均照等級排好：
      L = −log Π_i  e^{β̄_i} / Σ_{j≤i} e^{β̄_j}        （i 由最強往下）
* Kuboki et al.（AIIDE 2025，主辦單位的實驗室）：把這個分數加在「各等級落子似然」上，10 盤 +6.1、20 盤 +4.0 個百分點。

和現有 GoRankPolicyNet 的差別
----------------------------
* 主幹**看得到「這一手」**（第 11 層不拿掉）：要判斷的是「這個局面下走這一手，強不強」。
* 損失是在「同一個等級、很多位不同玩家的手」平均之後才算，沒有壓力去記住某一位玩家的棋風；
  現在的 r06～r11 是每盤各算一次分類損失。
* 另外保留一個 10 級的分類頭（cls），同樣在跨玩家平均之後才算損失，當第二種證據。

初始化：主幹、head_conv、第一層全連接直接用 r09 的（同架構、同一批驗證／保留玩家），
輸入層「這一手」那個通道的權重從 0 開始——所以第 0 步的 cls 輸出和 r09 的直接頭完全一樣，之後才學著用這一手。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.rank_model import MOVE_PLANE, ResBlock


class GoStrengthScoreNet(nn.Module):
    def __init__(self, in_ch: int = 18, ch: int = 192, blocks: int = 10,
                 num_classes: int = 10, head_ch: int = 32, dropout: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(*[ResBlock(ch) for _ in range(blocks)])
        self.head_conv = nn.Sequential(
            nn.Conv2d(ch, head_ch, 1, bias=False),
            nn.BatchNorm2d(head_ch),
            nn.ReLU(inplace=True),
        )
        self.fc_in = nn.Linear(head_ch * 19 * 19 + 2 * ch, 256)
        self.drop = nn.Dropout(dropout)
        self.beta_head = nn.Linear(256, 1)
        self.cls_head = nn.Linear(256, num_classes)

    def forward(self, x):
        """x: (N, C, 19, 19)，含「這一手」。回傳 (β (N,), 等級 logits (N, 類別數))，都是 float32。"""
        idx = x[:, MOVE_PLANE].flatten(1).argmax(1)
        h = self.trunk(self.stem(x))
        n, c = h.shape[0], h.shape[1]
        at_move = h.flatten(2).gather(2, idx.view(n, 1, 1).expand(n, c, 1)).squeeze(2)
        spatial = self.head_conv(h).flatten(1)
        pooled = F.adaptive_avg_pool2d(h, 1).flatten(1)
        f = self.drop(F.relu(self.fc_in(torch.cat([spatial, pooled, at_move], dim=1))))
        return self.beta_head(f).float().squeeze(1), self.cls_head(f).float()


def init_from_policy(model: GoStrengthScoreNet, policy_state: dict) -> list[str]:
    """用 GoRankPolicyNet 的權重初始化（同樣的 ch／blocks）。回傳被複製的參數名稱。

    stem、trunk、head_conv 原樣複製；fc.0 → fc_in；fc.3 → cls_head；beta_head 維持隨機初始化。
    輸入層「這一手」的通道歸零：policy 模型的主幹一直看不到這一手，那個通道的權重沒有被訓練過。
    """
    src = {k.replace("_orig_mod.", ""): v for k, v in policy_state.items()}
    own = model.state_dict()
    new, copied = {}, []
    for k, v in src.items():
        if k.startswith(("stem.", "trunk.", "head_conv.")):
            tgt = k
        elif k.startswith("fc.0."):
            tgt = "fc_in." + k[len("fc.0."):]
        elif k.startswith("fc.3."):
            tgt = "cls_head." + k[len("fc.3."):]
        else:
            continue                                  # policy 頭、lik_scale 用不到
        if tgt not in own:
            raise ValueError(f"來源模型的參數 {k} 在強度分數模型裡找不到對應（{tgt}）")
        if own[tgt].shape != v.shape:
            raise ValueError(f"{k} 的形狀 {tuple(v.shape)} 和這次的模型 {tuple(own[tgt].shape)} 不同：--ch／--blocks 要和來源一樣")
        new[tgt] = v.clone()
        copied.append(tgt)
    need = [k for k in own if k.startswith(("stem.", "trunk.", "head_conv.", "fc_in.", "cls_head."))
            and not k.endswith("num_batches_tracked")]
    missing = [k for k in need if k not in new]
    if missing:
        raise ValueError(f"來源模型缺少 {len(missing)} 個參數（例如 {missing[0]}）：不是同架構的 policy 模型？")
    new["stem.0.weight"][:, MOVE_PLANE] = 0
    model.load_state_dict(new, strict=False)
    return copied


def listwise_bt_loss(bbar: torch.Tensor) -> torch.Tensor:
    """bbar: (名單數, 等級數)，每格 = 那個等級一批手的平均 β；欄位依等級由弱到強。

    Plackett-Luce：最強的先被選出來，第 i 級是在「第 i 級以下（含）」裡被選中的機率
    e^{β̄_i} / Σ_{j≤i} e^{β̄_j}；最弱的那一級沒有對手，不計。回傳各名單的平均。
    """
    lse = torch.logcumsumexp(bbar, dim=1)
    return (lse[:, 1:] - bbar[:, 1:]).sum(1).mean()


def composite_logp(logits: torch.Tensor, lists: int, ranks: int, m: int) -> torch.Tensor:
    """(名單 × 等級 × m 手, 類別數) → (名單 × 等級, 類別數)：同一格 m 手的 log 機率平均。"""
    return F.log_softmax(logits.float(), dim=-1).view(lists * ranks, m, -1).mean(1)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------------------
# 評估（numpy）：每盤的平均 β → 模擬測試題 → 分數

def gaussian_class_logp(x, mu, var):
    """一維高斯的類別對數似然：x (題,)，mu (類別,)，var 純量。回傳 (題, 類別)。"""
    import numpy as np

    x = np.asarray(x, dtype=np.float64)[:, None]
    return -0.5 * (x - np.asarray(mu)[None, :]) ** 2 / var


def beta_question_metrics(beta_game, y, players, per_player: int = 8, seed: int = 0) -> dict:
    """訓練中看 β 有沒有學到東西（不是最後的誠實估計，那個在 meta_strength）。

    題目照測試分布組（5／10／15／20 盤）；每題的 β = 各盤平均。
      corr   題目 β 和等級的相關
      score  玩家分兩半：一半估「各等級的平均 β 與共同變異數」，另一半用它做貝氏決策計分，兩邊互換取平均
    """
    import numpy as np

    from src.rank_metric import bayes_decision, make_questions, strength_score

    beta_game = np.asarray(beta_game, dtype=np.float64)
    qs, lab, pq = make_questions(np.asarray(players), np.asarray(y), per_player, "test", seed=seed)
    if not qs:
        return {"corr": float("nan"), "score": float("nan"), "n_questions": 0}
    qb = np.array([beta_game[q].mean() for q in qs])
    corr = float(np.corrcoef(qb, lab)[0, 1]) if qb.std() > 0 else float("nan")
    up = np.unique(pq)
    half = np.random.default_rng(seed).permutation(up)
    in_a = np.isin(pq, half[: len(up) // 2])
    classes = np.unique(lab)
    scores, weights = [], []
    for fit, te in ((in_a, ~in_a), (~in_a, in_a)):
        if not fit.any() or not te.any():
            continue
        gm = qb[fit].mean()
        mu = np.array([qb[fit & (lab == c)].mean() if (fit & (lab == c)).any() else gm for c in classes])
        res = qb[fit] - mu[np.searchsorted(classes, lab[fit])]
        var = max(float(res.var()), 1e-8)
        lp = gaussian_class_logp(qb[te], mu, var)
        p = np.exp(lp - lp.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        full = np.zeros((p.shape[0], int(classes.max()) + 1))
        full[:, classes] = p
        scores.append(strength_score(lab[te], bayes_decision(full)))
        weights.append(int(te.sum()))
    score = float(np.average(scores, weights=weights)) if scores else float("nan")
    return {"corr": corr, "score": score, "n_questions": len(qs)}

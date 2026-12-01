"""棋力預測網路：19x19 上的小型 ResNet。

輸入 (C=18, 19, 19) 特徵平面（含「這一手下在哪」），輸出 10 類棋力。
GoStrengthNet：直接分類（r01～r03）。GoRankPolicyNet：依等級模仿落子、用似然判斷（r04 起）。
預設 ch=128 / blocks=8 約 8M 參數，在 A100 上 bf16 一個 step 很快，
瓶頸通常是資料端而不是 GPU，所以不要一開始就把模型開太大。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = self.b2(self.c2(y))
        return F.relu(x + y, inplace=True)


class GoStrengthNet(nn.Module):
    def __init__(self, in_ch: int = 18, ch: int = 128, blocks: int = 8,
                 num_classes: int = 10, head_ch: int = 32, dropout: float = 0.1):
        super().__init__()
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
        self.fc = nn.Sequential(
            nn.Linear(head_ch * 19 * 19 + ch, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        h = self.trunk(self.stem(x))
        spatial = self.head_conv(h).flatten(1)          # 保留位置資訊
        pooled = F.adaptive_avg_pool2d(h, 1).flatten(1)  # 全局統計
        return self.fc(torch.cat([spatial, pooled], dim=1))


MOVE_PLANE = 11    # 「這一手」的位置（見 go_board.make_planes）
EMPTY_PLANE = 2    # 空點：下這手之前，只有空點能落子


class GoRankPolicyNet(nn.Module):
    """棋力 =「這一手，像哪個等級的人會下的」。

    GoStrengthNet 只拿到「這盤棋的等級」一個 10 類標籤當監督；可是每一手棋本身就是一道
    361 選 1 的題目：「這個等級的人，在這個局面會下哪裡」。這個模型把那份資訊也用上：

      * 主幹只看下這手**之前**的盤面（輸入的第 11 層「這一手」先拿掉）
      * policy 頭：對 10 個等級各畫一張 19x19 落點機率（只在空點上歸一化）
      * 取實際落點在每個等級下的 log 機率 → ℓ（10 維，每個等級「會下這手」的對數似然）
      * 等級 logits = 直接頭（和 GoStrengthNet 相同 + 落點那一格的特徵）+ s·(ℓ − ℓ 的平均)
      * 訓練時另外加 policy 損失 −ℓ[真實等級]：所有手都是監督，訊號比 10 類標籤多得多

    這就是 Maia / KataGo HumanSL「依段位模仿落子」再用似然判斷段位的想法（見 docs/prior_work_survey.md），
    差別是從頭用比賽自己的 100 萬盤訓練，不用外部模型。
    forward 只回傳等級 logits，所以評估、推論、TTA 都和原本的模型共用同一套程式。
    """

    def __init__(self, in_ch: int = 18, ch: int = 128, blocks: int = 8,
                 num_classes: int = 10, head_ch: int = 32, dropout: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(*[ResBlock(ch) for _ in range(blocks)])
        self.policy = nn.Conv2d(ch, num_classes, 1)          # 每個等級一張落點 logits
        # 從「每個等級的落點分布都一樣（均勻）」開始：一開始似然項全為 0，只靠直接頭，
        # 不會被隨機初始化的 policy 帶偏；之後 policy 學到多少，似然項就貢獻多少
        nn.init.zeros_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)
        self.head_conv = nn.Sequential(
            nn.Conv2d(ch, head_ch, 1, bias=False),
            nn.BatchNorm2d(head_ch),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Linear(head_ch * 19 * 19 + 2 * ch, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        self.lik_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, return_lik: bool = False):
        move = x[:, MOVE_PLANE].flatten(1)                    # (N, 361) one-hot
        idx = move.argmax(1)                                  # 落點
        has_move = (move.sum(1) > 0).float()
        x_in = x.clone()
        x_in[:, MOVE_PLANE] = 0                               # 主幹看不到這一手
        h = self.trunk(self.stem(x_in))
        n, c = h.shape[0], h.shape[1]

        pol = self.policy(h).float().flatten(2)               # (N, 等級, 361)
        empty = x[:, EMPTY_PLANE].flatten(1) > 0.5
        pol = pol.masked_fill(~empty[:, None, :], -1e9)
        logp = F.log_softmax(pol, dim=-1)
        lik = logp.gather(2, idx.view(n, 1, 1).expand(n, self.num_classes, 1)).squeeze(2)
        lik = lik * has_move[:, None]                         # 沒有落點（理論上不會發生）就不提供似然

        at_move = h.flatten(2).gather(2, idx.view(n, 1, 1).expand(n, c, 1)).squeeze(2)
        spatial = self.head_conv(h).flatten(1)
        pooled = F.adaptive_avg_pool2d(h, 1).flatten(1)
        direct = self.fc(torch.cat([spatial, pooled, at_move], dim=1)).float()
        logits = direct + self.lik_scale * (lik - lik.mean(1, keepdim=True))
        return (logits, lik) if return_lik else logits

    def details(self, x) -> dict:
        """每一手的細節（v2026-11-06，推論特徵用；forward 不變）：
        logits（等級）、lik（各等級 policy 對實際那一手的 log 機率）、
        top1（實際那一手是不是該等級 policy 的第一選擇）、ent（各等級落點分布的熵）。"""
        move = x[:, MOVE_PLANE].flatten(1)
        idx = move.argmax(1)
        has_move = (move.sum(1) > 0).float()
        x_in = x.clone()
        x_in[:, MOVE_PLANE] = 0
        h = self.trunk(self.stem(x_in))
        n, c = h.shape[0], h.shape[1]
        pol = self.policy(h).float().flatten(2)
        empty = x[:, EMPTY_PLANE].flatten(1) > 0.5
        pol = pol.masked_fill(~empty[:, None, :], -1e9)
        logp = F.log_softmax(pol, dim=-1)
        lik = logp.gather(2, idx.view(n, 1, 1).expand(n, self.num_classes, 1)).squeeze(2)
        lik = lik * has_move[:, None]
        at_move = h.flatten(2).gather(2, idx.view(n, 1, 1).expand(n, c, 1)).squeeze(2)
        spatial = self.head_conv(h).flatten(1)
        pooled = F.adaptive_avg_pool2d(h, 1).flatten(1)
        direct = self.fc(torch.cat([spatial, pooled, at_move], dim=1)).float()
        logits = direct + self.lik_scale * (lik - lik.mean(1, keepdim=True))
        top1 = (pol.argmax(-1) == idx[:, None]).float() * has_move[:, None]
        ent = -(logp.exp() * logp.masked_fill(~empty[:, None, :], 0.0)).sum(-1)
        return {"logits": logits, "lik": lik, "top1": top1, "ent": ent}


MODEL_CHOICES = ("direct", "policy", "kata")
POLICY_MODELS = ("policy", "kata")     # 有「依等級模仿落子」的似然項、有 details() 的模型


def build_model(cfg) -> nn.Module:
    kind = getattr(cfg, "model", "direct") or "direct"
    if kind == "kata":          # KataGo 人類棋風網路當主幹（v2026-11-12）；另外一個檔，沒用到就不需要 KataGo 的程式
        from .kata_model import build_kata
        return build_kata(cfg)
    cls = {"direct": GoStrengthNet, "policy": GoRankPolicyNet}[kind]
    return cls(in_ch=cfg.in_ch, ch=cfg.ch, blocks=cfg.blocks,
               num_classes=cfg.num_classes, dropout=cfg.dropout)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

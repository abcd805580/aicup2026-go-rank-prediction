"""KataGo 人類棋風網路當主幹的「等級條件落子」模型（v2026-11-12，--model kata）。

想法：r04 起的做法是「10 個等級各畫一張落點機率，看實際那一手像哪個等級會下的」，主幹是我們從頭練的 CNN。
這裡把主幹換成 KataGo 的人類棋風網路 b18c384nbt-humanv0（看過遠多於這份資料的人類對局），
再用比賽的 100 萬盤微調成「這份資料的 10 個等級」：

  主幹        KataGo 的 18 個區塊（384 通道），輸入是 KataGo 自己的 22 個盤面平面 + 19 個全域數值（src/kata_board.py）
  段位設定    KataGo 原本用「對局雙方的段位、時間、來源」當條件；這裡固定成一組中性的設定，存成可以微調的向量
  落子        每個等級的落點分數 = KataGo 原本的人類落子分數（10 個等級共用）＋ 等級各自的修正（1x1 卷積，從 0 開始）
              → 一開始 10 個等級完全一樣，似然項是 0，和 r04 的起點相同
  直接頭      和 GoRankPolicyNet 一樣（主幹特徵 → 10 類），新初始化
  forward、details 的輸出格式和 GoRankPolicyNet 相同，所以評估、每盤特徵、合併證據都沿用同一套程式。

k07（v2026-11-19，--kata-rank-input meta，KataMetaRankNet）：等級改從 KataGo 原本的「對局資訊」入口進去
  每個等級一個可學的向量（初始 = KataGo 的對局資訊編碼器在那個段位設定下的輸出），加在主幹入口，影響全部 18 個區塊；
  k02～k06 是固定一組中性設定、只在最後一層加每個等級的修正（五個主幹的答案相關 0.999）。
  訓練：每個局面只算「真實等級」那一次（條件落子損失，和 KataGo 練人類棋風網路的方式相同），計算量和 k02 一樣；
  推論：10 個等級各算一次主幹（計算量 10 倍）。沒有直接頭：logits = 各等級的落子似然 − 平均。

輸入 x：(N, 59, 19, 19) = 我們的 18 個平面（只拿「這一手」和「空點」）＋ KataGo 22 ＋ 全域 19（鋪成整張）。

外部資源（報告要揭露）
  * KataGo 程式（https://github.com/lightvector/KataGo，MIT 授權）：python/ 的模型定義，固定用 v1.15.3（釋出人類棋風網路的版本）
  * 網路 b18c384nbt-humanv0.ckpt（KataGo v1.15.0 的釋出檔，https://github.com/lightvector/KataGo/releases/tag/v1.15.0；
    KataGo Neural Network License，https://katagotraining.org/network_license/，MIT 類，要附版權與授權聲明）
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .go_board import C_PLANES
from .kata_board import KATA_BIN, KATA_GLOBAL, KATA_PLANES
from .rank_model import EMPTY_PLANE, MOVE_PLANE

KATAGO_REPO = "https://github.com/lightvector/KataGo.git"
KATAGO_TAG = "v1.15.3"
KATAGO_COMMIT = "cd0ed6c0712088ddb901be68189ba7fa1439a9e7"
CKPT_NAME = "b18c384nbt-humanv0.ckpt"
CKPT_URL = "https://github.com/lightvector/KataGo/releases/download/v1.15.0/" + CKPT_NAME     # KataGo v1.15.0 的釋出檔
CKPT_BYTES = 323752318
CKPT_SHA256 = "84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27"
META_CHANNELS = 192
DEFAULT_META_RANK = 11          # 中性的段位設定：雙方 2 級（1 = 9 段 … 9 = 1 段、10 = 1 級 … 29 = 20 級）
# k07：10 個等級各自的起始段位設定（D=10~12k → 11 級、C=7~9k → 8 級、B=4~6k → 5 級、A=1~3k → 2 級、1D～6D → 1～6 段）。
# 這份資料的段位刻度和 KataGo 學的（KGS 等）不完全一樣，所以只當起點，向量本身會再學。
LEVEL_META_RANKS = (20, 17, 14, 11, 9, 8, 7, 6, 5, 4)


def katago_python_dir() -> Path:
    """KataGo 的 python 資料夾：環境變數 KATAGO_PY，否則 /content/KataGo/python。"""
    return Path(os.environ.get("KATAGO_PY", "/content/KataGo/python"))


def import_katago(pydir: str | Path | None = None):
    """載入 KataGo 的模型定義。回傳 (model_pytorch 模組, modelconfigs 模組)。"""
    pydir = Path(pydir) if pydir and (Path(pydir) / "model_pytorch.py").exists() else katago_python_dir()
    if not (pydir / "model_pytorch.py").exists():
        raise SystemExit(f"找不到 KataGo 的 python 程式（{pydir}/model_pytorch.py）。\n"
                         f"請先跑：python -m src.kata_setup（會下載 KataGo {KATAGO_TAG} 的 python 資料夾與 {CKPT_NAME}）")
    if str(pydir) not in sys.path:
        sys.path.insert(0, str(pydir))
    import model_pytorch            # noqa: PLC0415
    import modelconfigs             # noqa: PLC0415
    return model_pytorch, modelconfigs


def meta_row(rank: int = DEFAULT_META_RANK) -> np.ndarray:
    """KataGo 的對局資訊向量（192 維，照 python/sgfmetadata.py 的 get_metadata_row 第 1 版）。

    固定的設定：雙方都是人類、段位 rank、KGS、讀秒制（20 分 + 30 秒 x 5）、2020-03-01。
    雙方段位相同，所以黑白輪到誰都是同一個向量。
    """
    import datetime
    import math

    r = np.zeros(META_CHANNELS, np.float32)
    r[0] = r[1] = 1.0                                   # 雙方都是人類
    n = min(int(rank), 34)
    r[6:6 + n] = 1.0                                    # 輪到的人的段位（溫度計編碼）
    r[40:40 + n] = 1.0                                  # 對方的段位
    r[74] = 0.5                                         # 是否升降級對局：不知道（KGS）
    r[79] = 1.0                                         # 讀秒制
    r[82] = 0.4 * (math.log(1200.0 + 60.0) - 6.5)
    r[83] = 0.3 * (math.log(30.0 + 1.0) - 3.0)
    r[84] = 0.5 * (math.log(5 + 2.0) - 1.5)
    r[85] = 0.25 * (math.log(0 + 2.0) - 1.5)
    r[86] = 0.0                                         # 0.5 * log(盤面 361 / 361)
    days = (datetime.date(2020, 3, 1) - datetime.date(1970, 1, 1)).days
    period = 7.0
    factor = pow(80000.0, 1.0 / 31)
    for i in range(32):
        rev = days / period
        r[87 + 2 * i] = math.cos(rev * 6.283185307179586476925)
        r[88 + 2 * i] = math.sin(rev * 6.283185307179586476925)
        period *= factor
    r[151 + 2] = 1.0                                    # 來源：KGS
    return r


def load_humansl_state(ckpt_path: str | Path) -> tuple[dict, dict]:
    """讀 KataGo 的 .ckpt：回傳 (模型設定, 權重)。有 SWA 平均權重就用它（官方匯出的 .bin.gz 也是用 SWA）。"""
    st = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    config = st["config"]
    if "swa_model" in st:
        sd = {k[len("module."):]: v for k, v in st["swa_model"].items() if k.startswith("module.")}
    else:
        sd = {}
        for k, v in st["model"].items():
            while k.startswith("module.") or k.startswith("_orig_mod."):
                k = k[len("module."):] if k.startswith("module.") else k[len("_orig_mod."):]
            sd[k] = v
    sd = {k: v for k, v in sd.items() if "score_belief_offset" not in k and "score_belief_parity" not in k}
    return config, sd


def build_katago(config: dict, pydir=None):
    """照設定建一個 KataGo 的 Model（還沒有權重）。"""
    model_pytorch, _ = import_katago(pydir)
    m = model_pytorch.Model(config, 19)
    m.initialize()
    return m


class RankTower(nn.Module):
    """k09（v2026-11-20）：更大的等級頭。k02～k08 每個等級對共用落子分數的修正只是一層 1×1 卷積（rank_delta）；
    這裡另外加 n 個殘差塊（3×3 卷積）＋整盤池化的偏移，最後 1×1 卷積出 10 個等級的修正，加在 rank_delta 上。
    每個殘差塊的第二層與最後的 1×1 都從 0 開始：剛建好時輸出全是 0，模型和起點（例如 k03）的答案完全一樣。"""

    def __init__(self, c_in: int, ch: int = 256, blocks: int = 2, num_classes: int = 10):
        super().__init__()
        self.inp = nn.Conv2d(c_in, ch, 3, padding=1)
        self.convs = nn.ModuleList()
        for _ in range(blocks):
            c1, c2 = nn.Conv2d(ch, ch, 3, padding=1), nn.Conv2d(ch, ch, 3, padding=1)
            nn.init.zeros_(c2.weight)
            nn.init.zeros_(c2.bias)
            self.convs.append(nn.ModuleList([c1, c2]))
        self.gpool = nn.Linear(2 * ch, ch)
        nn.init.zeros_(self.gpool.weight)
        nn.init.zeros_(self.gpool.bias)
        self.out = nn.Conv2d(ch, num_classes, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h):
        x = F.relu(self.inp(h))
        for c1, c2 in self.convs:
            x = F.relu(x + c2(F.relu(c1(x))))
        g = torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)
        x = F.relu(x + self.gpool(g)[:, :, None, None])
        return self.out(x)


class KataRankPolicyNet(nn.Module):
    def __init__(self, kata: nn.Module, meta_vec: torch.Tensor, num_classes: int = 10, head_ch: int = 32,
                 dropout: float = 0.1, unfreeze: int = 0, tower_blocks: int = 0, tower_ch: int = 256):
        super().__init__()
        self.num_classes = num_classes
        self.kata = kata
        # 用不到的頭（勝率、目數、地域…）拿掉，存檔小一點；主幹之後接的是我們自己的頭
        for name in ("value_head", "intermediate_value_head", "intermediate_policy_head",
                     "norm_intermediate_trunkfinal", "act_intermediate_trunkfinal"):
            if hasattr(kata, name):
                setattr(kata, name, None)
        kata.metadata_encoder = None                       # 改用下面這個向量（= 中性設定經過編碼器的輸出）
        c = int(kata.c_trunk)
        self.c_trunk = c
        self.n_blocks = len(kata.blocks)
        self.meta_bias = nn.Parameter(meta_vec.detach().clone().float().view(c))
        self.rank_delta = nn.Conv2d(c, num_classes, 1)     # 每個等級對共用落子分數的修正，從 0 開始
        nn.init.zeros_(self.rank_delta.weight)
        nn.init.zeros_(self.rank_delta.bias)
        # k09：更大的等級頭（0 = 沒有，k02～k08 都是 0）
        self.rank_tower = RankTower(c, int(tower_ch), int(tower_blocks), num_classes) if int(tower_blocks) > 0 else None
        self.head_conv = nn.Sequential(nn.Conv2d(c, head_ch, 1, bias=False), nn.BatchNorm2d(head_ch), nn.ReLU(inplace=True))
        self.fc = nn.Sequential(nn.Linear(head_ch * 19 * 19 + 2 * c, 256), nn.ReLU(inplace=True),
                                nn.Dropout(dropout), nn.Linear(256, num_classes))
        self.lik_scale = nn.Parameter(torch.tensor(1.0))
        self.n_frozen = self.n_blocks
        self.set_unfreeze(unfreeze)

    # ---- 哪些部分要練 ----
    def set_unfreeze(self, unfreeze: int) -> None:
        """unfreeze = 主幹最後幾個區塊要一起練。0 = 主幹全部凍結（只練新的頭）；-1 或 ≥ 區塊數 = 整個主幹都練。"""
        nb = self.n_blocks
        u = nb if (unfreeze < 0 or unfreeze >= nb) else int(unfreeze)
        self.n_frozen = nb - u
        full = self.n_frozen == 0
        k = self.kata
        for mod in (k.conv_spatial, k.linear_global):
            for p in mod.parameters():
                p.requires_grad_(full)
        self.meta_bias.requires_grad_(full)
        for i, blk in enumerate(k.blocks):
            for p in blk.parameters():
                p.requires_grad_(i >= self.n_frozen)
        for mod in (k.norm_trunkfinal, k.policy_head):
            for p in mod.parameters():
                p.requires_grad_(u > 0)

    def backbone_parameters(self):
        return [p for p in self.kata.parameters() if p.requires_grad] + ([self.meta_bias] if self.meta_bias.requires_grad else [])

    def head_parameters(self):
        return (list(self.rank_delta.parameters()) + list(self.head_conv.parameters()) + list(self.fc.parameters())
                + [self.lik_scale] + (list(self.rank_tower.parameters()) if self.rank_tower is not None else []))

    def rank_correction(self, h):
        """每個等級對共用落子分數的修正 (N, 等級, 19, 19)：rank_delta（1×1）＋ k09 的 rank_tower。"""
        d = self.rank_delta(h)
        return d if self.rank_tower is None else d + self.rank_tower(h)

    def train(self, mode: bool = True):
        super().train(mode)
        self.kata.eval()        # KataGo 主幹的正規化層一律用存下來的統計量（微調時不更新），和推論時一致
        return self

    # ---- 前向 ----
    def _trunk(self, x, bias=None, nograd_frozen: bool = True):
        """bias：加在主幹入口的對局資訊向量，(通道,) 或 (N, 通道)；None = self.meta_bias（k02～k06 的中性設定）。
        nograd_frozen：凍結的區塊不算梯度（省記憶體）；k07 的等級向量在入口，梯度要穿過凍結的區塊，所以傳 False。"""
        k = self.kata
        kb = x[:, C_PLANES:C_PLANES + KATA_BIN]
        kg = x[:, C_PLANES + KATA_BIN:KATA_PLANES, 0, 0]
        mask = kb[:, 0:1].contiguous()
        mask_sum_hw = torch.sum(mask, dim=(2, 3), keepdim=True)
        mask_sum = torch.sum(mask)
        kw = dict(mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None)
        if bias is None:
            bias = self.meta_bias
        bias = bias.view(-1, self.c_trunk, 1, 1) if bias.dim() == 2 else bias.view(1, -1, 1, 1)

        def stem():
            return k.conv_spatial(kb) + k.linear_global(kg).unsqueeze(-1).unsqueeze(-1) + bias.to(kb.dtype)

        nf = self.n_frozen
        if nf > 0 and nograd_frozen:
            with torch.no_grad():
                out = stem()
                for blk in k.blocks[:nf]:
                    out = blk(out, **kw)
            start = nf
        else:
            out = stem()
            start = 0                   # 不分凍結與否，全部區塊照樣算（凍結的參數本身 requires_grad=False）
        for blk in k.blocks[start:]:
            out = blk(out, **kw)
        h = k.act_trunkfinal(k.norm_trunkfinal(out, mask=mask, mask_sum=mask_sum))
        # KataGo 的落子頭，只取第 0 個輸出（人類落子），不含 pass
        ph = k.policy_head
        outg = ph.actg(ph.biasg(ph.conv1g(h), mask=mask, mask_sum=mask_sum))
        outg = ph.gpool(outg, mask=mask, mask_sum_hw=mask_sum_hw).squeeze(-1).squeeze(-1)
        outp = ph.conv1p(h) + ph.linear_g(outg).unsqueeze(-1).unsqueeze(-1)
        outp = ph.act2(ph.bias2(outp, mask=mask, mask_sum=mask_sum))
        base = F.conv2d(outp, ph.conv2p.weight[0:1])                  # (N, 1, 19, 19)
        return h, base

    def _outputs(self, x):
        move = x[:, MOVE_PLANE].flatten(1)
        idx = move.argmax(1)
        has_move = (move.sum(1) > 0).float()
        h, base = self._trunk(x)
        n, c = h.shape[0], h.shape[1]
        pol = (base + self.rank_correction(h)).float().flatten(2)     # (N, 等級, 361)
        empty = x[:, EMPTY_PLANE].flatten(1) > 0.5
        pol = pol.masked_fill(~empty[:, None, :], -1e9)
        logp = F.log_softmax(pol, dim=-1)
        lik = logp.gather(2, idx.view(n, 1, 1).expand(n, self.num_classes, 1)).squeeze(2) * has_move[:, None]
        at_move = h.flatten(2).gather(2, idx.view(n, 1, 1).expand(n, c, 1)).squeeze(2)
        spatial = self.head_conv(h).flatten(1)
        pooled = F.adaptive_avg_pool2d(h, 1).flatten(1)
        direct = self.fc(torch.cat([spatial, pooled, at_move], dim=1)).float()
        logits = direct + self.lik_scale * (lik - lik.mean(1, keepdim=True))
        return logits, lik, pol, logp, idx, has_move, empty

    def forward(self, x, return_lik: bool = False):
        logits, lik = self._outputs(x)[:2]
        return (logits, lik) if return_lik else logits

    def details(self, x) -> dict:
        logits, lik, pol, logp, idx, has_move, empty = self._outputs(x)
        top1 = (pol.argmax(-1) == idx[:, None]).float() * has_move[:, None]
        ent = -(logp.exp() * logp.masked_fill(~empty[:, None, :], 0.0)).sum(-1)
        return {"logits": logits, "lik": lik, "top1": top1, "ent": ent}

    @torch.no_grad()
    def base_policy_logp(self, x) -> torch.Tensor:
        """KataGo 原本的人類落子機率（只在空點上歸一化）的 log，(N, 361)。對齊檢查用。"""
        h, base = self._trunk(x)
        pol = base.float().flatten(1)
        empty = x[:, EMPTY_PLANE].flatten(1) > 0.5
        return F.log_softmax(pol.masked_fill(~empty, -1e9), dim=-1)


HEADS_UNUSED = ("value_head", "intermediate_value_head", "intermediate_policy_head",
                "norm_intermediate_trunkfinal", "act_intermediate_trunkfinal")


class KataMetaRankNet(KataRankPolicyNet):
    """k07：每個等級一個 KataGo 對局資訊向量（加在主幹入口），10 個等級各跑一次主幹與人類落子頭。

    沒有 rank_delta、直接頭、lik_scale；可學的「頭」只有 level_meta（等級數 × 通道）。
    train_rank 訓練時呼叫 cond_lik（每個局面只算真實等級那一次）；forward／details 算全部等級（評估與每盤特徵）。
    """
    rank_input = "meta"

    def __init__(self, kata: nn.Module, level_vecs: torch.Tensor, num_classes: int = 10, unfreeze: int = 0):
        nn.Module.__init__(self)
        level_vecs = torch.as_tensor(level_vecs).detach().float()
        c = int(kata.c_trunk)
        if tuple(level_vecs.shape) != (num_classes, c):
            raise ValueError(f"等級向量的形狀要是 ({num_classes}, {c})，收到 {tuple(level_vecs.shape)}")
        self.num_classes = num_classes
        self.kata = kata
        for name in HEADS_UNUSED:
            if hasattr(kata, name):
                setattr(kata, name, None)
        kata.metadata_encoder = None
        self.c_trunk = c
        self.n_blocks = len(kata.blocks)
        self.level_meta = nn.Parameter(level_vecs.clone())
        self.n_frozen = self.n_blocks
        self.set_unfreeze(unfreeze)

    def set_unfreeze(self, unfreeze: int) -> None:
        nb = self.n_blocks
        u = nb if (unfreeze < 0 or unfreeze >= nb) else int(unfreeze)
        self.n_frozen = nb - u
        full = self.n_frozen == 0
        k = self.kata
        for mod in (k.conv_spatial, k.linear_global):
            for p in mod.parameters():
                p.requires_grad_(full)
        for i, blk in enumerate(k.blocks):
            for p in blk.parameters():
                p.requires_grad_(i >= self.n_frozen)
        for mod in (k.norm_trunkfinal, k.policy_head):
            for p in mod.parameters():
                p.requires_grad_(u > 0)
        self.level_meta.requires_grad_(True)            # 等級向量一定要練（它就是這個模型的「頭」）

    def backbone_parameters(self):
        return [p for p in self.kata.parameters() if p.requires_grad]

    def head_parameters(self):
        return [self.level_meta]

    def _logp(self, x, bias):
        """(N, 361)：只在空點上歸一化的人類落子 log 機率（對局資訊 = bias）。"""
        _, base = self._trunk(x, bias, nograd_frozen=False)
        pol = base.float().flatten(1)
        empty = x[:, EMPTY_PLANE].flatten(1) > 0.5
        return F.log_softmax(pol.masked_fill(~empty, -1e9), dim=-1)

    @staticmethod
    def _move(x):
        move = x[:, MOVE_PLANE].flatten(1)
        return move.argmax(1), (move.sum(1) > 0).float()

    def cond_lik(self, x, levels) -> torch.Tensor:
        """(N,)：每個局面在「指定等級」的設定下，實際那一手的 log 機率（沒有這一手的局面 = 0）。訓練用，一個局面算一次主幹。"""
        idx, has_move = self._move(x)
        logp = self._logp(x, self.level_meta[levels])
        return logp.gather(1, idx[:, None]).squeeze(1) * has_move

    def _all_levels(self, x):
        idx, has_move = self._move(x)
        empty = x[:, EMPTY_PLANE].flatten(1) > 0.5
        lik, top1, ent = [], [], []
        for c in range(self.num_classes):
            logp = self._logp(x, self.level_meta[c])
            lik.append(logp.gather(1, idx[:, None]).squeeze(1) * has_move)
            top1.append((logp.argmax(1) == idx).float() * has_move)
            ent.append(-(logp.exp() * logp.masked_fill(~empty, 0.0)).sum(1))
        return torch.stack(lik, 1), torch.stack(top1, 1), torch.stack(ent, 1)

    def forward(self, x, return_lik: bool = False):
        lik = self._all_levels(x)[0]
        logits = lik - lik.mean(1, keepdim=True)
        return (logits, lik) if return_lik else logits

    def details(self, x) -> dict:
        lik, top1, ent = self._all_levels(x)
        return {"logits": lik - lik.mean(1, keepdim=True), "lik": lik, "top1": top1, "ent": ent}

    @torch.no_grad()
    def base_policy_logp(self, x) -> torch.Tensor:
        """10 個等級向量平均的設定下的人類落子 log 機率（對齊檢查用）。"""
        return self._logp(x, self.level_meta.mean(0))


def parse_level_ranks(v, num_classes: int = 10) -> tuple[int, ...]:
    """--kata-level-ranks："20,17,…" 或 list → 每個等級的起始段位設定（1 = 9 段 … 29 = 20 級）。"""
    if v is None or v == "":
        r = LEVEL_META_RANKS
    elif isinstance(v, str):
        r = tuple(int(t) for t in v.replace(" ", "").split(",") if t)
    else:
        r = tuple(int(t) for t in v)
    if len(r) != num_classes or not all(1 <= t <= 34 for t in r):
        raise SystemExit(f"--kata-level-ranks 要給 {num_classes} 個 1～34 的整數（1 = 9 段 … 29 = 20 級），收到 {v!r}")
    return r


def encode_meta(kata: nn.Module, row: np.ndarray) -> torch.Tensor:
    """中性設定經過 KataGo 的對局資訊編碼器之後的向量（加在主幹入口的那 384 維）。"""
    enc = kata.metadata_encoder
    if enc is None:
        return torch.zeros(int(kata.c_trunk))
    with torch.no_grad():
        return enc.forward(torch.from_numpy(row).float().view(1, -1), None).view(-1)


def build_kata(cfg) -> nn.Module:
    """rank_model.build_model 走這裡。cfg 要有 kata_config（存檔裡帶著）或 kata_ckpt（第一次，從 KataGo 的 .ckpt 開始）。"""
    pydir = getattr(cfg, "kata_py", None)
    config = getattr(cfg, "kata_config", None)
    sd = None
    if not config:
        ck = getattr(cfg, "kata_ckpt", None)
        if not ck:
            raise SystemExit("--model kata 需要 --kata-ckpt（KataGo 的 b18c384nbt-humanv0.ckpt）")
        if not Path(ck).exists():
            raise SystemExit(f"找不到 {ck}：請先跑 python -m src.kata_setup")
        config, sd = load_humansl_state(ck)
        cfg.kata_config = config
    kata = build_katago(config, pydir)
    if sd is not None:
        missing, unexpected = kata.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith(("value_head", "intermediate_"))]
        if bad or unexpected:
            raise SystemExit(f"KataGo 權重和模型定義對不上（缺 {bad[:5]}、多 {list(unexpected)[:5]}）："
                             f"請確認 KataGo 的 python 程式是 {KATAGO_TAG}")
    unfreeze = int(getattr(cfg, "kata_unfreeze", 0) or 0)
    if (getattr(cfg, "kata_rank_input", "head") or "head") == "meta":
        if int(getattr(cfg, "kata_rank_tower", 0) or 0) > 0:
            raise SystemExit("--kata-rank-tower 只能和 --kata-rank-input head 一起用（k07 沒有 rank_delta）")
        if kata.metadata_encoder is None:
            raise SystemExit("--kata-rank-input meta 需要有對局資訊編碼器的 KataGo 網路（人類棋風網路 b18c384nbt-humanv0）")
        ranks = parse_level_ranks(getattr(cfg, "kata_level_ranks", None), int(cfg.num_classes))
        vecs = torch.stack([encode_meta(kata, meta_row(r)) for r in ranks])
        return KataMetaRankNet(kata, vecs, num_classes=int(cfg.num_classes), unfreeze=unfreeze)
    vec = encode_meta(kata, meta_row(int(getattr(cfg, "kata_meta_rank", DEFAULT_META_RANK) or DEFAULT_META_RANK)))
    return KataRankPolicyNet(kata, vec, num_classes=int(cfg.num_classes), dropout=float(getattr(cfg, "dropout", 0.0)),
                             unfreeze=int(getattr(cfg, "kata_unfreeze", 0) or 0),
                             tower_blocks=int(getattr(cfg, "kata_rank_tower", 0) or 0),
                             tower_ch=int(getattr(cfg, "kata_tower_ch", 256) or 256))

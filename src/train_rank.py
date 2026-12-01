"""訓練競賽二（棋力等級預測）的主程式。

針對 Colab 的三個現實問題做了處理：
1. **session 會被砍**：每 `--save-every` step 原子性寫一份 last.pt 到 Drive，
   重跑同一個指令會自動續訓（step / optimizer / scheduler 全部接回去）。
2. **A100 有時數預算**：`--max-hours` 到點就乾淨收工並存檔。
3. **Drive IO 很慢**：訓練過程只讀 /content 的本機檔案，
   Drive 只用來寫 checkpoint 和 log（低頻、大檔）。

範例
----
  python -m src.train_rank --data /content/data/train --ckpt /content/drive/MyDrive/比賽/AICUP2026_Go/checkpoints/v1 \
      --steps 60000 --batch-games 96 --k 8 --ch 128 --blocks 8 --max-hours 5
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src import run_registry
from src.handicap import resolve_train
from src.packed_dataset import (AUGMENT_CHOICES, SIDES, PackedGoGames, handicap_mode, holdout_split,
                                split_by_player_stratified, split_indices)
from src.rank_metric import (NUM_LEVELS, random_baseline, soft_targets,  # noqa: F401
                             summarize_logp)
from src.rank_model import MODEL_CHOICES, POLICY_MODELS, build_model, count_params


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="packed 訓練資料目錄")
    ap.add_argument("--ckpt", required=True, type=Path, help="checkpoint 目錄（放 Drive）")
    # 資料
    ap.add_argument("--k", type=int, default=8, help="每盤取樣幾個手數")
    ap.add_argument("--min-ply", type=int, default=10)
    ap.add_argument("--max-ply", type=int, default=None,
                    help="只取前 N 手來取樣。收官階段的棋力訊號較弱，想只看中盤可以設這個")
    ap.add_argument("--batch-games", type=int, default=96, help="實際 batch = batch_games * k")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-players-per-rank", type=int, default=20,
                    help="每個等級抽幾位玩家當驗證集（按玩家切、各等級一樣多）")
    ap.add_argument("--val-games-per-player", type=int, default=30,
                    help="每位驗證玩家最多取幾盤，避免重度玩家主導分數")
    ap.add_argument("--val-frac", type=float, default=0.02, help="只在 --no-group-split 時使用")
    ap.add_argument("--val-games", type=int, default=4000, help="只在 --no-group-split 時使用")
    ap.add_argument("--no-group-split", action="store_true",
                    help="關掉按玩家切驗證集。預設是開的：官方訓練集有 player_id，"
                         "按棋譜隨機切會讓同一位玩家同時出現在 train/val，分數嚴重高估")
    ap.add_argument("--mmap", action="store_true", help="RAM 不夠時改用 mmap 讀 moves.npy")
    ap.add_argument("--augment", choices=list(AUGMENT_CHOICES), default="none",
                    help="d4：訓練時把每個局面隨機旋轉/翻轉成 8 種等價版本之一。"
                         "r01 實測模型會背訓練棋譜（每看完一輪 loss 就階梯式下降、驗證分數停滯），"
                         "擴增讓背棋譜變難。只作用在訓練，驗證不轉")
    ap.add_argument("--handicap", choices=["off", "fix"], default="off",
                    help="讓子棋（HD≥2，約 3%%）：fix = 補上讓子石、黑白對調成實際顏色（官方 Q&A Q13）。"
                         "需要 v2026-10-23 以後打包的資料（有 hd.npy）")
    ap.add_argument("--handicap-color", choices=["label", "actual", "auto"], default="label",
                    help="讓子棋的 color 欄位指的是棋譜標記（label）還是實際顏色（actual）；"
                         "auto = 讀讓子棋檢查（python -m src.handicap）寫的 handicap.json")
    # 模型
    ap.add_argument("--in-ch", type=int, default=18)
    ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--num-classes", type=int, default=NUM_LEVELS)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--model", choices=list(MODEL_CHOICES), default="direct",
                    help="direct：直接分類（r01～r03）。policy：依等級模仿落子、用「像哪個等級會下的」"
                         "似然判斷（r04 起），每一手都提供監督")
    ap.add_argument("--policy-weight", type=float, default=1.0,
                    help="--model policy 時，落子預測損失的權重")
    # KataGo 人類棋風網路當主幹（--model kata，v2026-11-12）
    ap.add_argument("--kata-ckpt", type=Path, default=None,
                    help="KataGo 的 b18c384nbt-humanv0.ckpt（python -m src.kata_setup 會下載）。只在第一次開始時用")
    ap.add_argument("--kata-py", type=Path, default=None, help="KataGo 的 python 資料夾（預設看環境變數 KATAGO_PY，否則 /content/KataGo/python）")
    ap.add_argument("--kata-unfreeze", type=int, default=0,
                    help="主幹最後幾個區塊一起練：0 = 主幹凍結、只練新的頭；-1 = 整個主幹都練")
    ap.add_argument("--kata-lr-mult", type=float, default=0.1, help="主幹的學習率 = --lr 乘上這個倍數（新的頭用 --lr）")
    ap.add_argument("--kata-meta-rank", type=int, default=11,
                    help="固定給 KataGo 的段位設定（1 = 9 段 … 9 = 1 段、10 = 1 級 … 29 = 20 級），預設 2 級")
    ap.add_argument("--kata-rank-input", choices=["head", "meta"], default="head",
                    help="等級從哪裡進模型。head（k02～k06）：段位設定固定成 --kata-meta-rank，最後一層加每個等級的修正；"
                         "meta（k07，v2026-11-19）：每個等級一個 KataGo 對局資訊向量、從主幹入口進去，"
                         "訓練每個局面只算真實等級那一次（條件落子損失），推論 10 個等級各算一次")
    ap.add_argument("--kata-rank-tower", type=int, default=0,
                    help="（k09，v2026-11-20）更大的等級頭：每個等級的修正除了 1×1 卷積，再加這麼多個殘差塊（3×3 卷積）；"
                         "0 = 沒有（k02～k08）。新加的部分從 0 開始，--init-from 舊的存檔時答案和起點完全一樣")
    ap.add_argument("--kata-tower-ch", type=int, default=256, help="--kata-rank-tower 的通道數")
    ap.add_argument("--kata-level-ranks", type=str, default=None,
                    help="--kata-rank-input meta：10 個等級的起始段位設定（逗號分隔，預設 20,17,14,11,9,8,7,6,5,4 = 11 級…6 段）")
    # 最佳化
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--loss-level", choices=["game", "move"], default="game",
                    help="game：同一盤的 K 手 log-prob 先平均再算 loss（預設）；"
                         "move：每一手各自算 loss。真實資料上單手的棋力訊號極弱，"
                         "逐手訓練在小規模下會停在均勻分布學不起來")
    ap.add_argument("--soft-alpha", type=float, default=0.3,
                    help="軟標籤權重：把 ±1 鄰居納入目標，貼合評分函數。0 = 純 hard CE")
    ap.add_argument("--clip", type=float, default=2.0)
    ap.add_argument("--compile", action="store_true")
    # 流程
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--max-hours", type=float, default=0.0, help="0 = 不限")
    ap.add_argument("--stall-warn-step", type=int, default=6000,
                    help="過了這個 step 分數還貼著亂猜水準，就印出警告（0 = 不檢查）")
    ap.add_argument("--seed", type=int, default=0,
                    help="決定驗證玩家怎麼切（所有要互相比較或 ensemble 的實驗都要一樣）")
    ap.add_argument("--train-side", choices=list(SIDES[::2]), default="target",
                    help="訓練時取哪一方的手：target = 只取目標玩家（r01～r07）；both = 雙方都取，"
                         "標籤仍是目標玩家的等級（v2026-11-05d）。驗證一律只看目標玩家，分數才能和舊實驗比")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="從另一個 checkpoint 的權重開始（微調）；優化器和學習率排程重新開始。"
                         "只在第一次開始時用，續訓時忽略。模型架構要一樣")
    ap.add_argument("--holdout-per-rank", type=int, default=0,
                    help="階段 B（v2026-11-07）：驗證玩家以外，每個等級再保留幾位玩家「訓練時完全不看」，"
                         "之後在他們身上學「怎麼合併證據」（move_features --split holdout）。0 = 不保留（r01～r08）")
    ap.add_argument("--holdout-games-per-player", type=int, default=25,
                    help="保留玩家每人最多取幾盤算特徵（只影響 move_features，不影響訓練：保留玩家的盤全部不訓練）")
    ap.add_argument("--holdout-seed", type=int, default=1001, help="決定保留哪些玩家")
    ap.add_argument("--init-seed", type=int, default=None,
                    help="模型初始權重的 seed（預設 = --seed）。同樣設定換 init-seed 再練一次，"
                         "驗證玩家不變、模型不同，可以拿來做 ensemble")
    return ap.parse_args(argv)


def clean_args(a) -> dict:
    """存進 checkpoint 的設定只留 JSON 型別。

    直接存 argparse 的 Namespace 會夾帶 pathlib.PosixPath，
    torch>=2.6 預設 weights_only=True 會直接拒絕載入，續訓就死在這裡。
    """
    out = {}
    for k, v in vars(a).items():
        out[k] = str(v) if isinstance(v, Path) else v
    return out


def load_ckpt(path: Path, map_location):
    """自家存的 checkpoint，明確用 weights_only=False（跨 torch 版本都能載）。"""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # torch < 2.0 沒有這個參數
        return torch.load(path, map_location=map_location)


ARCH_KEYS = ["in_ch", "ch", "blocks", "num_classes", "model", "kata_rank_input", "kata_rank_tower", "kata_tower_ch"]
# --init-from 時可以「從沒有到有」的架構設定（新加的部分從 0 開始，答案和起點一樣）
GROWABLE_KEYS = ("kata_rank_tower", "kata_tower_ch")
# 決定「哪些玩家是驗證集」的設定。續訓時改了它們，已經拿來訓練過的玩家會跑進驗證集，
# 分數虛高而且完全看不出來，所以跟換模型架構一樣直接擋下。
SPLIT_KEYS = ["val_players_per_rank", "val_games_per_player", "seed",
              "no_group_split", "val_frac", "val_games", "holdout_per_rank", "holdout_seed"]
# 舊 checkpoint 沒存過的新參數，比較時當作預設值（r01 是在加入 --augment 之前訓的）
LEGACY_DEFAULTS = {"augment": "none", "model": "direct", "policy_weight": 1.0, "kata_rank_input": "head",
                   "kata_rank_tower": 0, "kata_tower_ch": 256,
                   "handicap": "off", "handicap_color": "label", "handicap_stones": False,
                   "train_side": "target", "holdout_per_rank": 0, "holdout_seed": 1001}


def check_resume_compat(saved: dict, a) -> None:
    """續訓前先確認設定沒被改掉。

    最常見的意外：想開新實驗卻沿用了舊的 --ckpt，
    結果 load_state_dict 炸掉（運氣好），或是參數形狀剛好對得上而
    安靜地接著練一個你以為換掉的模型（運氣不好，這種最可怕）。
    """
    if not saved:
        return
    bad = [k for k in ARCH_KEYS if str(saved.get(k, LEGACY_DEFAULTS.get(k))) != str(getattr(a, k))]
    if bad:
        detail = ", ".join(f"{k}: 存檔={saved.get(k, LEGACY_DEFAULTS.get(k))} 現在={getattr(a, k)}"
                           for k in bad)
        raise SystemExit(
            f"這個 checkpoint 目錄是用不同的模型架構訓的（{detail}）。\n"
            f"要開新實驗請換一個 --ckpt 目錄名稱；真的要覆蓋就先手動刪掉 {a.ckpt}。")
    # 保留玩家的設定：舊 checkpoint 沒存過 = 沒有保留（0），不能續訓時才加上
    bad = [k for k in SPLIT_KEYS if (k in saved or k in LEGACY_DEFAULTS)
           and str(saved.get(k, LEGACY_DEFAULTS.get(k))) != str(getattr(a, k))]
    if bad:
        detail = ", ".join(f"{k}: 存檔={saved.get(k, LEGACY_DEFAULTS.get(k))} 現在={getattr(a, k)}" for k in bad)
        raise SystemExit(
            f"續訓時不能改驗證集的切法（{detail}）。\n"
            f"改了的話，已經拿來訓練過的玩家會混進驗證集，分數會虛高。\n"
            f"請把這些參數改回和上次一樣；想用新的切法就換一個 --ckpt 目錄開新實驗。")
    if handicap_mode(bool(getattr(a, "handicap_stones", False)), getattr(a, "handicap_color", "label")) != "off":
        before = saved.get("data_hd_games")
        now = getattr(a, "data_hd_games", None)
        if before is None or now is None or int(before) != int(now):
            raise SystemExit(
                f"這個 checkpoint（{a.ckpt}）練的時候用的資料和現在不同（讓子棋盤數 存檔={before} 現在={now}）。\n"
                "通常是：用官方 v1.0 的資料（沒有讓子資訊）開始練，之後換成 v1.1。兩份資料混著練，讓子棋的處理前後不一致。\n"
                f"請換一個 --ckpt 目錄名稱重新開始（或先把 {a.ckpt} 改名保留）。")
    for k in ["k", "min_ply", "soft_alpha", "lr", "steps", "data", "augment", "policy_weight",
              "handicap", "handicap_color", "train_side"]:
        before = saved.get(k, LEGACY_DEFAULTS.get(k))
        if str(before) != str(getattr(a, k)):
            print(f"  [注意] {k} 和上次不同（存檔={before} 現在={getattr(a, k)}）；"
                  f"續訓會沿用新值")


def init_weights(model, a) -> None:
    """--init-from：從另一個 checkpoint 的權重開始（只載模型；優化器、步數、best 都重新開始）。"""
    src = Path(a.init_from)
    if not src.exists():
        raise SystemExit(f"--init-from 找不到 {src}")
    ck = load_ckpt(src, "cpu")
    saved = ck.get("args", {})
    bad = [k for k in ARCH_KEYS if str(saved.get(k, LEGACY_DEFAULTS.get(k))) != str(getattr(a, k))]
    grow = int(saved.get("kata_rank_tower", 0) or 0) == 0 and int(getattr(a, "kata_rank_tower", 0) or 0) > 0
    if grow:                    # 來源沒有等級頭殘差塊、這次有：新加的從 0 開始，其他照樣要一致
        bad = [k for k in bad if k not in GROWABLE_KEYS]
    if bad:
        raise SystemExit("--init-from 的模型架構和這次不同：" + ", ".join(
            f"{k}: 來源={saved.get(k, LEGACY_DEFAULTS.get(k))} 這次={getattr(a, k)}" for k in bad))
    bad = [k for k in SPLIT_KEYS if not k.startswith("holdout") and k in saved and str(saved[k]) != str(getattr(a, k))]
    if bad:
        # 來源模型訓練時看過的玩家，在這次的切法下可能變成驗證玩家 → 驗證分數虛高
        raise SystemExit("--init-from 的驗證集切法和這次不同（" + ", ".join(
            f"{k}: 來源={saved.get(k)} 這次={getattr(a, k)}" for k in bad) + "），驗證分數會虛高")
    if int(a.holdout_per_rank) > 0 and any(
            str(saved.get(k, LEGACY_DEFAULTS[k])) != str(getattr(a, k)) for k in ("holdout_per_rank", "holdout_seed")):
        # 來源模型看過這次要保留的玩家 → 在保留玩家上學到的權重又會偏向「看過的玩家」
        raise SystemExit(f"--init-from 的來源模型沒有保留同一批玩家（來源 holdout_per_rank="
                         f"{saved.get('holdout_per_rank', 0)}），它訓練時看過這次要保留的玩家；請從頭訓練")
    state = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
    if grow:
        missing, unexpected = (getattr(model, "_orig_mod", model)).load_state_dict(state, strict=False)
        if unexpected or any(not k.startswith("rank_tower.") for k in missing) or not missing:
            raise SystemExit(f"--init-from 加等級頭殘差塊時權重對不上（缺 {missing[:5]}、多 {list(unexpected)[:5]}）")
        print(f"[init] 等級頭殘差塊 {a.kata_rank_tower} 個（{a.kata_tower_ch} 通道）是新加的、從 0 開始（{len(missing)} 個參數張量）")
    else:
        (getattr(model, "_orig_mod", model)).load_state_dict(state)
    print(f"[init] 權重來自 {src}（step {ck.get('step')}）；優化器與學習率排程重新開始")


def atomic_save(obj, path: Path):
    """Drive 上直接覆寫很容易寫壞，先寫 .tmp 再 replace。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lr_at(step: int, a) -> float:
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    t = (step - a.warmup) / max(1, a.steps - a.warmup)
    return a.lr * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


def build_target_table(alpha: float, num_classes: int, device) -> torch.Tensor | None:
    """(C, C) 查表：第 y 列就是標籤 y 的訓練目標分布。

    原本每個 step 都要 y.cpu().numpy() 去算軟標籤，那是一次強制的 GPU 同步，
    在 batch 768 的訓練迴圈裡是白白浪費。目標分布只由標籤決定，
    所以事先算好一張表放在 device 上，之後只要 table[y] 就好。
    """
    if alpha <= 0:
        return None
    soft = torch.from_numpy(soft_targets(np.arange(num_classes), num_classes)).to(device)
    onehot = torch.eye(num_classes, device=device, dtype=soft.dtype)
    return (1 - alpha) * onehot + alpha * soft


def loss_fn(logits, y, target_table):
    logp = F.log_softmax(logits.float(), dim=-1)
    if target_table is None:
        return F.nll_loss(logp, y)
    return -(target_table[y] * logp).sum(-1).mean()


def game_level_logits(logits, b: int, k: int):
    """把同一盤 K 手的 log-prob 平均（= 機率的幾何平均），當成整盤的 logits。

    這和評估時的聚合方式完全相同，也是 Chen et al.（ICLR 2025）的做法：
    強度分數在多個局面上取平均之後才進損失函數。
    單一手棋幾乎看不出棋力（真實資料上逐手訓練會停在 ln10 學不起來），
    聚合後每個訓練樣本的訊號強 K 倍。
    """
    return F.log_softmax(logits.float(), dim=-1).view(b, k, -1).mean(1)


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int, set_id=None):
    """兩種分數：

    * score_bayes    單盤：K 個手數的 log-prob 平均 -> bayes 決策。
    * score_question 模擬測試題：同一位玩家 5~20 盤聚合成一題。
                     **這個才對應排行榜**，也是挑 best.pt 的依據。
    """
    model.eval()
    logps, ys, gs = [], [], []
    for planes, y, g in loader:
        b, k = planes.shape[0], planes.shape[1]
        x = planes.flatten(0, 1).to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        lp = F.log_softmax(logits.float(), dim=-1).view(b, k, -1).mean(1)
        logps.append(lp.cpu().numpy())
        ys.append(y.numpy())
        gs.append(g.numpy())
    model.train()
    lp = np.concatenate(logps)
    y = np.concatenate(ys)
    g = np.concatenate(gs)
    return summarize_logp(lp, y, set_id[g] if set_id is not None else None)


def main(argv=None):
    a = parse_args(argv)
    # 暖機步數不能超過總步數的 10%，否則學習率從頭到尾都在往上爬、永遠不會下降
    # （例如用預設 --warmup 1000 跑 600 步的短測試）
    if a.warmup > a.steps // 10:
        new_warmup = max(1, a.steps // 10)
        print(f"  [注意] --warmup {a.warmup} 對 --steps {a.steps} 來說太長，自動調成 {new_warmup}")
        a.warmup = new_warmup
    if a.k <= 0:
        raise SystemExit("--k 0（每一手都用）只能用在推論；訓練時每盤取固定手數，例如 --k 8")
    init_seed = a.seed if a.init_seed is None else a.init_seed
    torch.manual_seed(init_seed)
    np.random.seed(init_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.ckpt.mkdir(parents=True, exist_ok=True)

    last_path, best_path = a.ckpt / "last.pt", a.ckpt / "best.pt"
    if a.model == "kata":
        from src.kata_board import KATA_PLANES
        a.in_ch = KATA_PLANES                       # 我們的 18 + KataGo 22 + 全域 19
        if a.kata_py is not None:
            os.environ["KATAGO_PY"] = str(a.kata_py)
        # KataGo 的模型設定：續訓看 last.pt、微調看 --init-from，都沒有才讀 KataGo 的 .ckpt
        src_ck = last_path if last_path.exists() else a.init_from
        a.kata_config = load_ckpt(src_ck, "cpu").get("args", {}).get("kata_config") if src_ck is not None and Path(src_ck).exists() else None
        if a.kata_config is None and (a.kata_ckpt is None or not Path(a.kata_ckpt).exists()):
            raise SystemExit(f"--model kata 第一次開始需要 --kata-ckpt（找不到 {a.kata_ckpt}）：請先跑 python -m src.kata_setup")
        if a.compile:
            raise SystemExit("--model kata 不支援 --compile")
    elif a.kata_rank_input != "head":
        raise SystemExit("--kata-rank-input meta 只能和 --model kata 一起用")
    elif int(a.kata_rank_tower) > 0:
        raise SystemExit("--kata-rank-tower 只能和 --model kata 一起用")
    if int(a.kata_rank_tower) < 0 or int(a.kata_tower_ch) < 1:
        raise SystemExit("--kata-rank-tower 要 ≥ 0、--kata-tower-ch 要 ≥ 1")
    base = PackedGoGames(a.data, k=a.k, min_ply=a.min_ply, max_ply=a.max_ply,
                         in_ram=not a.mmap).with_inputs(a.model)
    a.handicap_stones, a.handicap_color = resolve_train(a.handicap == "fix", a.handicap_color, a.data)
    hmode = handicap_mode(a.handicap_stones, a.handicap_color)
    if hmode != "off" and not base.has_hd:
        raise SystemExit(f"--handicap {a.handicap} 需要 {a.data}/hd.npy：請用 v2026-10-23 以後的程式重新打包")
    # 資料裡有幾盤讓子棋：存進 checkpoint，續訓時用來確認「還是同一份資料」
    a.data_hd_games = int((base.hd >= 2).sum())
    if hmode != "off" and not (base.hd >= 1).any():
        raise SystemExit(f"--handicap {a.handicap} 沒有作用：{a.data} 沒有任何讓先／讓子棋（HD 全是 0），"
                         "這是官方訓練集 v1.0 打包的。請下載 v1.1 重新打包（notebook 第 3 節）、重跑讓子棋檢查（6.0）")
    base = base.with_handicap(hmode)
    labeled = np.nonzero(base.labels >= 0)[0]
    by_player = (not a.no_group_split) and (base.set_id >= 0).any()
    if by_player:
        tr, va = split_by_player_stratified(
            base.set_id, base.labels, a.val_players_per_rank,
            a.val_games_per_player, seed=a.seed)
    else:
        tr, va = split_indices(len(labeled), a.val_frac, a.seed, a.val_games)
        tr, va = labeled[tr], labeled[va]
    a.holdout_players = a.holdout_games = 0
    if a.holdout_per_rank > 0:
        if not by_player:
            raise SystemExit("--holdout-per-rank 要按玩家切（不能和 --no-group-split 一起用）")
        hp, _ = holdout_split(base.set_id, base.labels, va, a.holdout_per_rank,
                              a.holdout_games_per_player, seed=a.holdout_seed)
        keep = ~np.isin(base.set_id[tr], hp)
        a.holdout_players, a.holdout_games = int(hp.size), int((~keep).sum())
        print(f"保留玩家（訓練時完全不看，之後拿來學怎麼合併證據）：{hp.size} 位 / 拿掉 {a.holdout_games} 盤"
              f"（原本訓練盤數的 {a.holdout_games / max(1, len(tr)):.1%}）")
        tr = tr[keep]

    # subset 是 shallow copy，moves.npy 只會被載入一次（100 萬盤約 400MB）
    train_ds = base.subset(tr, train=True, augment=a.augment).with_side(a.train_side)
    val_ds = base.subset(va, train=False, seed=a.seed)
    common = dict(num_workers=a.workers, pin_memory=device.type == "cuda",
                  persistent_workers=a.workers > 0, drop_last=True)
    if a.workers > 0:
        common["prefetch_factor"] = 4
    train_ld = DataLoader(train_ds, batch_size=a.batch_games, shuffle=True, **common)
    val_ld = DataLoader(val_ds, batch_size=a.batch_games, shuffle=False,
                        num_workers=a.workers // 2, pin_memory=device.type == "cuda")

    model = build_model(a).to(device).to(memory_format=torch.channels_last)
    meta_cond = getattr(model, "rank_input", "head") == "meta"
    if a.compile:
        model = torch.compile(model)
    if a.model == "kata":
        # 新的頭用 --lr，KataGo 主幹用 --lr x --kata-lr-mult（預訓練的權重步子要小）
        groups = [{"params": model.head_parameters(), "lr_mult": 1.0}]
        bb = model.backbone_parameters()
        if bb:
            groups.append({"params": bb, "lr_mult": float(a.kata_lr_mult)})
        opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.wd)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    target_table = build_target_table(a.soft_alpha, a.num_classes, device)

    step, best = 0, -1.0
    cfg = clean_args(a)
    if last_path.exists():
        ck = load_ckpt(last_path, device)
        check_resume_compat(ck.get("args", {}), a)
        if a.model == "kata" and int(ck.get("args", {}).get("kata_unfreeze", 0)) != int(a.kata_unfreeze):
            raise SystemExit(f"續訓時不能改 --kata-unfreeze（存檔 {ck['args'].get('kata_unfreeze')}、現在 {a.kata_unfreeze}）："
                             "要換成練更多區塊，請開一個新的 --ckpt 目錄，用 --init-from 接這個存檔")
        # torch.compile 會在 key 前面加 _orig_mod.，
        # 「用 --compile 訓練、之後忘了加 --compile 續訓」是很常見的情況，這裡統一剝掉
        state = {kk.replace("_orig_mod.", ""): v for kk, v in ck["model"].items()}
        (getattr(model, "_orig_mod", model)).load_state_dict(state)
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best", -1.0)
        elapsed_before = float(ck.get("seconds", 0.0))
        print(f"[resume] 從 step {step} 續訓，目前最佳分數 = {best:.4f}"
              f"（已累計 {elapsed_before/3600:.1f} 小時）")
        if step >= a.steps:
            # 「全部執行」會把已經練完的實驗再按一次，這時什麼都不要動（不重存、不多寫 log）
            print(f"這個實驗已經練完（{step} / {a.steps} 步），這次不用再訓練。"
                  f"要練更久就把 --steps 調大再跑一次。")
            return
    else:
        elapsed_before = 0.0
        if a.init_from is not None:
            init_weights(model, a)
        (a.ckpt / "config.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        dup = run_registry.duplicates(a.ckpt, cfg)
        if dup:
            print(f"  [注意] 這組設定和既有的 run 完全相同：{', '.join(dup)}"
                  f"\n         確定不是重跑的話就繼續，否則可以直接用那個 run 的結果。")
    run_registry.upsert(a.ckpt, cfg, status="running", step=step, best=best,
                seconds=elapsed_before)

    if by_player:
        from collections import Counter
        from src.rank_metric import LEVEL_ORDER
        vc = Counter(base.labels[va].tolist())
        print("驗證集（按玩家切、各等級分層）：",
              f"{len(np.unique(base.set_id[va]))} 位玩家 /", len(va), "盤 | 各等級盤數",
              " ".join(f"{LEVEL_ORDER[k]}:{vc.get(k, 0)}" for k in range(a.num_classes)))
    print(f"train {len(tr)} 盤 / val {len(va)} 盤 | 參數 {count_params(model)/1e6:.2f}M "
          f"| batch {a.batch_games}x{a.k}={a.batch_games*a.k} | 亂猜基準 {random_baseline():.4f}"
          + (" | 擴增 d4（訓練局面隨機旋轉/翻轉）" if a.augment == "d4" else "")
          + (f" | 模型 policy（依等級模仿落子，落子損失權重 {a.policy_weight}）" if a.model == "policy" else "")
          + (f" | 模型 kata（KataGo 人類棋風主幹；一起練的區塊 {model.n_blocks - model.n_frozen}/{model.n_blocks}，"
             f"主幹學習率 x{a.kata_lr_mult}，落子損失權重 {a.policy_weight}）" if a.model == "kata" else "")
          + (f" | 等級頭加 {a.kata_rank_tower} 個殘差塊（{a.kata_tower_ch} 通道，k09）" if int(a.kata_rank_tower) > 0 else "")
          + (" | 等級從 KataGo 對局資訊入口進去（k07：訓練只算真實等級的條件落子損失，推論 10 個等級各算一次）"
             if meta_cond else "")
          + (f" | 讓子棋 {hmode}（{int((base.hd >= 2).sum())} 盤）" if hmode != "off" else "")
          + (" | 訓練取雙方的手（標籤＝目標玩家的等級；驗證只看目標玩家）" if a.train_side == "both" else ""))

    log_path = a.ckpt / "log.csv"
    if log_path.exists():
        with log_path.open(encoding="utf-8") as fh:
            header = fh.readline()
        if "score_question" not in header:
            log_path.rename(log_path.with_name("log_old_format.csv"))
    new_log = not log_path.exists()
    log_fh = log_path.open("a", newline="", encoding="utf-8")
    log = csv.writer(log_fh)
    if new_log:
        log.writerow(["step", "loss", "lr", "sec_per_step", "acc", "score_argmax", "score_bayes",
                      "mae", "score_question"])

    t0 = time.time()
    tlast = t0
    running = 0.0
    running_pol = 0.0
    nrun = 0
    stop = False
    model.train()
    while not stop:
        for planes, y, _ in train_ld:
            if step >= a.steps:
                stop = True
                break
            lr = lr_at(step, a)
            for g in opt.param_groups:
                g["lr"] = lr * g.get("lr_mult", 1.0)

            b, k = planes.shape[0], planes.shape[1]
            x = planes.flatten(0, 1).to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if meta_cond:
                    lik_true = model.cond_lik(x, y.repeat_interleave(k))
                elif a.model in POLICY_MODELS:
                    logits, lik = model(x, return_lik=True)
                else:
                    logits = model(x)
            if meta_cond:
                # k07：只有條件落子損失（真實等級設定下實際那一手的 -log 機率）；等級的判斷在推論時用貝氏定理（10 個等級各算一次）
                pol_loss = -lik_true.float().mean()
                loss = rank_loss = pol_loss
                running_pol += pol_loss.item()
            elif a.loss_level == "game":
                loss = loss_fn(game_level_logits(logits, b, k), y, target_table)
            else:
                loss = loss_fn(logits, y.repeat_interleave(k), target_table)
            if not meta_cond:
                rank_loss = loss
            if a.model in POLICY_MODELS and not meta_cond:
                # 落子預測：在「真實等級」那張落點分布下，實際落點的 -log 機率
                pol_loss = -lik.float().gather(1, y.repeat_interleave(k)[:, None]).mean()
                loss = loss + a.policy_weight * pol_loss
                running_pol += pol_loss.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()

            running += rank_loss.item()      # log 的 loss 只記棋力那一項，不同模型的曲線才能比
            nrun += 1
            step += 1

            if step % a.log_every == 0:
                sps = (time.time() - tlast) / a.log_every
                tlast = time.time()
                pol_txt = f" 落子 {running_pol/max(nrun,1):.3f}" if a.model in POLICY_MODELS else ""
                print(f"step {step:>7} loss {running/max(nrun,1):.4f}{pol_txt} lr {lr:.2e} {sps*1000:.0f} ms/step")
                log.writerow([step, round(running / max(nrun, 1), 5), lr, round(sps, 4), "", "", "", "", ""])
                log_fh.flush()
                running, running_pol, nrun = 0.0, 0.0, 0

            if step % a.eval_every == 0:
                m = evaluate(model, val_ld, device, a.num_classes,
                             set_id=base.set_id if by_player else None)
                # 挑 best 用「模擬測試題」的分數；沒有玩家資訊時退回單盤分數
                sel = m["score_question"] if by_player and m["n_questions"] else m["score_bayes"]
                print(f"  [eval] step {step} | 單盤 acc {m['acc']:.4f} "
                      f"argmax {m['score_argmax']:.4f} bayes {m['score_bayes']:.4f} "
                      f"mae {m['mae']:.3f}"
                      + (f" | 模擬測試題 {m['score_question']:.4f}（{m['n_questions']} 題）"
                         if by_player else ""))
                log.writerow([step, "", "", "", m["acc"], m["score_argmax"], m["score_bayes"],
                              m["mae"], m["score_question"]])
                log_fh.flush()
                run_registry.upsert(a.ckpt, cfg, status="running", step=step,
                            best=max(best, sel),
                            seconds=elapsed_before + (time.time() - t0),
                            last_eval=m)
                if a.stall_warn_step and step >= a.stall_warn_step \
                        and best < random_baseline() + 0.03 and sel < random_baseline() + 0.03:
                    print("\n" + "!" * 70)
                    print(f"  [警告] 已經 {step} 步，分數 {sel:.4f} 仍貼著亂猜水準 {random_baseline():.4f}。")
                    print("  模型可能卡在均勻分布（loss ≈ 2.3026）。與其燒完剩下的 GPU 額度，")
                    print("  建議先停下來調整：加大 --k、調整 --lr，或先用 feature_baseline_rank 當保底。")
                    print("!" * 70 + "\n")
                if sel > best:
                    best = sel
                    atomic_save({"model": (getattr(model, "_orig_mod", model)).state_dict(),
                                 "opt": opt.state_dict(),
                                 "step": step, "best": best, "args": cfg,
                                 "seconds": elapsed_before + (time.time() - t0)}, best_path)
                    print(f"  [best] {best:.4f} -> {best_path}")

            if step % a.save_every == 0:
                atomic_save({"model": (getattr(model, "_orig_mod", model)).state_dict(),
                                 "opt": opt.state_dict(),
                             "step": step, "best": best, "args": cfg,
                                 "seconds": elapsed_before + (time.time() - t0)}, last_path)

            if a.max_hours and (time.time() - t0) / 3600 >= a.max_hours:
                print(f"[stop] 到達 --max-hours {a.max_hours}，存檔收工")
                stop = True
                break

    atomic_save({"model": (getattr(model, "_orig_mod", model)).state_dict(),
                                 "opt": opt.state_dict(),
                 "step": step, "best": best, "args": cfg,
                                 "seconds": elapsed_before + (time.time() - t0)}, last_path)
    log_fh.close()
    run_registry.upsert(a.ckpt, cfg,
                status="done" if step >= a.steps else "paused",
                step=step, best=best, seconds=elapsed_before + (time.time() - t0))
    print(f"結束於 step {step}，最佳分數 = {best:.4f}")
    print(f"登記簿: python -m src.run_registry --dir {a.ckpt.parent}")


if __name__ == "__main__":
    main()

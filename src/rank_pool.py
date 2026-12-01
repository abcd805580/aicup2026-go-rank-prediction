"""整盤池化的等級頭（v2026-11-19b，試驗；notebook 第 29 節）。

來源：競賽一 11/18～19 的實驗（盤面認人模型 cnnid：每一手過 MLP → 整盤平均 → 向量；訓練時每盤 4 手 → 32 手，
單獨訊號 0.46 → 0.58）。競賽二到目前為止的等級證據都是「逐手」的：每一手各自算 10 級 log 似然或 logits，
再平均／加權相加（k02 訓練時也只在 8 手的 log 機率上平均），模型裡沒有「先把一盤很多手的特徵池化、再判斷等級」。

模型（每一手 → 每盤 → 10 級）
  * 每一手：主幹看「下這手之前」的盤面，取「實際落點那一格的特徵」＋「整盤平均」＋「主幹各等級 policy 對這手的 log 機率 10 維」，
    過兩層 MLP（512 維、GELU）
  * 每盤：訓練時每盤隨機取 k 手（目標玩家的手、第 min_ply 手起、8 種轉法隨機；預設 32 手），推論時取全部；平均 → 線性 → 10 級 logits
  * 損失：等級交叉熵（軟標籤 0.3，和 train_rank 相同）
  * 主幹：GoRankPolicyNet（r09）或 KataRankPolicyNet（k02 等；建議 --freeze-backbone）
  * 訓練玩家：和主幹訓練時完全同一組切法，**驗證玩家與保留玩家都排除**（切法從主幹的 checkpoint 讀、重算一次並核對）

評估（每 --eval-every 步）：驗證玩家，以及「訓練玩家抽樣」（看有沒有背人：兩者的差距和主幹自己的逐手證據比）。
開始訓練前，先用同樣抽到的手量一次主幹自己的逐手證據（每盤平均 log 機率）當對照。

  python -m src.rank_pool train --data /content/data/train --init <r09 last.pt> --out <ckpt 資料夾> --k 32 --batch 64 --steps 30000
  python -m src.rank_pool feats --ckpt <ckpt 資料夾>/last.pt --data /content/data/train --base <主幹的 feats_val__*.npz> --out <新的 feats 檔>

feats：把主幹的每盤特徵檔（src.move_features 的輸出）裡的 lp（t_lp_*、o_lp_*、lp_target、lp_opponent）換成池化頭的
log softmax（目標玩家的手、對手的手各算一次），其他欄位原樣保留——之後 meta_tied／meta_pool 不用改，直接當一個新的證據成員。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HEAD_HID = 512
NUM_LEVELS = 10
SPLIT_KEYS = ("seed", "val_players_per_rank", "val_games_per_player", "holdout_per_rank", "holdout_games_per_player",
              "holdout_seed")


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def backbone_kind(backbone) -> str:
    if all(hasattr(backbone, k) for k in ("stem", "trunk", "policy")):
        return "policy"
    if hasattr(backbone, "kata") and hasattr(backbone, "rank_delta"):
        return "kata"
    raise SystemExit("主幹要是 GoRankPolicyNet（r09 等）或 KataRankPolicyNet（k02 等）")


def build_ranknet(backbone, hid: int = HEAD_HID, num_levels: int = NUM_LEVELS, freeze_backbone: bool = False):
    torch, nn, F = _torch()
    from src.rank_model import EMPTY_PLANE, MOVE_PLANE
    kind = backbone_kind(backbone)

    class RankPoolNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.kind = kind
            self.freeze = bool(freeze_backbone)
            ch = backbone.stem[0].out_channels if kind == "policy" else int(backbone.c_trunk)
            self.ch = ch
            self.mlp = nn.Sequential(nn.Linear(2 * ch + num_levels, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU())
            self.out = nn.Linear(hid, num_levels)
            nn.init.zeros_(self.out.weight)                  # 一開始 10 級一樣（logits = 0）
            nn.init.zeros_(self.out.bias)
            if self.freeze:
                for p in self.backbone.parameters():
                    p.requires_grad_(False)

        def train(self, mode: bool = True):
            super().train(mode)
            if self.freeze:
                self.backbone.eval()                         # 凍結時正規化層也不動
            return self

        def head_parameters(self):
            return list(self.mlp.parameters()) + list(self.out.parameters())

        def _features(self, x):
            """(h, 每個等級的落點 logits (N, 等級, 361))。主幹看不到「這一手」。"""
            b = self.backbone
            if self.kind == "policy":
                x_in = x.clone()
                x_in[:, MOVE_PLANE] = 0
                h = b.trunk(b.stem(x_in))
                return h, b.policy(h).float().flatten(2)
            h, base = b._trunk(x)
            return h, (base + (b.rank_correction(h) if hasattr(b, "rank_correction") else b.rank_delta(h))).float().flatten(2)

        def per_move(self, x):
            """x：(N, C, 19, 19) → (N, hid)。"""
            move = x[:, MOVE_PLANE].flatten(1)
            idx = move.argmax(1)
            if self.freeze:
                with torch.no_grad():
                    h, pol = self._features(x)
            else:
                h, pol = self._features(x)
            n, c = h.shape[0], h.shape[1]
            at = h.flatten(2).gather(2, idx.view(n, 1, 1).expand(n, c, 1)).squeeze(2)
            pooled = h.mean((2, 3))
            empty = x[:, EMPTY_PLANE].flatten(1) > 0.5
            pol = pol.masked_fill(~empty[:, None, :], -1e9)
            lik = F.log_softmax(pol, -1).gather(2, idx.view(n, 1, 1).expand(n, pol.shape[1], 1)).squeeze(2)
            lik = (lik.clamp(min=-30.0) + 6.0) / 3.0           # 大約標準化到 0 附近（和競賽一相同）
            return self.mlp(torch.cat([at.float(), pooled.float(), lik], 1))

        def pool(self, m, lengths):
            """m：(總手數, hid)，lengths：每盤幾手 → (盤數, 等級) logits。"""
            seg = torch.repeat_interleave(torch.arange(len(lengths), device=m.device), lengths)
            s = torch.zeros(len(lengths), m.shape[1], device=m.device, dtype=m.dtype).index_add_(0, seg, m)
            return self.out(s / lengths.to(m.dtype)[:, None]).float()

        def forward(self, x, lengths):
            return self.pool(self.per_move(x), lengths)

    return RankPoolNet()


# ---------------------------------------------------------------------------------------------- 資料切法
def splits(data: Path, tr: dict):
    """和主幹訓練時（train_rank）完全同一組切法：回傳 (訓練盤, 驗證盤, 保留玩家)。"""
    from src.packed_dataset import holdout_split, split_by_player_stratified
    labels = np.load(Path(data) / "labels.npy").astype(np.int64)
    set_id = np.load(Path(data) / "set_id.npy")
    trn, va = split_by_player_stratified(set_id, labels, int(tr.get("val_players_per_rank", 20)),
                                         int(tr.get("val_games_per_player", 30)), seed=int(tr.get("seed", 0)))
    hp = np.array([], dtype=set_id.dtype)
    n_ho = int(tr.get("holdout_per_rank", 0) or 0)
    if n_ho > 0:
        hp, _ = holdout_split(set_id, labels, va, n_ho, int(tr.get("holdout_games_per_player", 25)),
                              seed=int(tr.get("holdout_seed", 1001)))
        if "holdout_players" in tr and int(tr["holdout_players"]) != hp.size:
            raise SystemExit(f"保留玩家數和主幹訓練時不同（{tr['holdout_players']} vs {hp.size}）：資料不一樣？")
        trn = trn[~np.isin(set_id[trn], hp)]
    vp = np.unique(set_id[va])
    assert not np.isin(set_id[trn], vp).any() and not np.isin(set_id[trn], hp).any()
    return trn, va, hp


def _backbone(init: Path, dev):
    from src.infer_utils import load_model
    model, ck = load_model(Path(init), dev)
    backbone_kind(model)
    return model, ck.get("args", {})


def _base_dataset(data: Path, tr: dict, k: int, train: bool):
    from src.packed_dataset import PackedGoGames, handicap_mode
    base = PackedGoGames(data, k=k, min_ply=int(tr.get("min_ply", 10)), max_ply=tr.get("max_ply"),
                         train=train).with_inputs(tr.get("model"))
    if train:
        color = tr.get("handicap_color", "label")
        mode = handicap_mode(bool(tr.get("handicap_stones", False)), color if color in ("label", "actual") else "label")
        if mode != "off" and base.has_hd:
            base = base.with_handicap(mode)
    return base


# ---------------------------------------------------------------------------------------------- 訓練
def _evaluate(model, loader, dev, set_id, use_amp, adt):
    """池化頭與主幹自己的逐手證據（每盤平均 log 機率），同一組抽到的手。"""
    torch, nn, F = _torch()
    from src.rank_metric import summarize_logp
    lp_head, lp_base, ys, gs = [], [], [], []
    model.eval()
    with torch.no_grad():
        for planes, y, g in loader:
            B, K = planes.shape[0], planes.shape[1]
            x = planes.view(B * K, *planes.shape[2:]).to(dev, non_blocking=True).float()
            x = x.contiguous(memory_format=torch.channels_last)
            lengths = torch.full((B,), K, dtype=torch.long, device=dev)
            with torch.autocast(device_type=dev.type, dtype=adt, enabled=use_amp):
                lg = model(x, lengths)
                bl = model.backbone(x)
            lp_head.append(F.log_softmax(lg.float(), -1).cpu().numpy())
            lp_base.append(F.log_softmax(bl.float(), -1).view(B, K, -1).mean(1).cpu().numpy())
            ys.append(y.numpy())
            gs.append(g.numpy())
    model.train()
    y, g = np.concatenate(ys), np.concatenate(gs)
    return (summarize_logp(np.concatenate(lp_head), y, set_id[g]), summarize_logp(np.concatenate(lp_base), y, set_id[g]))


def cmd_train(a) -> None:
    torch, nn, F = _torch()
    from torch.utils.data import DataLoader
    from src.infer_utils import amp_dtype
    from src.train_rank import build_target_table
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    backbone, tr = _backbone(a.init, dev)
    model = build_ranknet(backbone, a.hid, int(tr.get("num_classes", NUM_LEVELS)), a.freeze_backbone).to(dev)
    model = model.to(memory_format=torch.channels_last)
    groups = [{"params": model.head_parameters(), "lr": a.lr}]
    bb = [p for p in model.backbone.parameters() if p.requires_grad]
    if bb:
        groups.append({"params": bb, "lr": a.lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    base_lr = [g["lr"] for g in opt.param_groups]
    trn, va, hp = splits(a.data, tr)
    set_id = np.load(Path(a.data) / "set_id.npy")
    if a.max_games:
        trn = trn[:a.max_games]
    rng = np.random.default_rng(a.seed + 7)
    tsamp = np.sort(rng.choice(trn, min(a.train_eval_games, trn.size), replace=False))
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items() if k != "func"}
    cfg["backbone_kind"] = model.kind
    cfg["backbone_args"] = {k: tr.get(k) for k in ("in_ch", "ch", "blocks", "num_classes", "model", "min_ply", "max_ply")}
    cfg["split"] = {k: tr.get(k) for k in SPLIT_KEYS}
    cfg["n_train_games"], cfg["n_holdout_players"] = int(trn.size), int(hp.size)
    step = 0
    ck = out / "last.pt"
    if ck.exists():
        st = torch.load(ck, map_location=dev, weights_only=False)
        if st["cfg"].get("init") != cfg["init"] or st["cfg"].get("hid") != cfg["hid"] or \
                bool(st["cfg"].get("freeze_backbone")) != bool(cfg["freeze_backbone"]):
            raise SystemExit(f"{ck} 是用不同的主幹或設定練的；要開新實驗請換一個 --out")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        print(f"[resume] 從 step {step} 續訓", flush=True)
        if step >= a.steps:
            print(f"已經練完（{step} / {a.steps} 步）", flush=True)
            return
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    base = _base_dataset(a.data, tr, a.k, True)
    train_ds = base.subset(trn, train=True, augment=a.augment).with_side("target")
    seed = int(tr.get("seed", 0))
    val_ds = _base_dataset(a.data, tr, a.k, False).subset(va, train=False, seed=seed).with_side("target")
    tsm_ds = _base_dataset(a.data, tr, a.k, False).subset(tsamp, train=False, seed=seed).with_side("target")
    common = dict(num_workers=a.workers, pin_memory=dev.type == "cuda")
    val_ld = DataLoader(val_ds, batch_size=a.batch, shuffle=False, **common)
    tsm_ld = DataLoader(tsm_ds, batch_size=a.batch, shuffle=False, **common)
    print(f"訓練 {trn.size} 盤（排除驗證玩家 {np.unique(set_id[va]).size} 位、保留玩家 {hp.size} 位）；"
          f"驗證 {va.size} 盤、訓練玩家抽樣 {tsamp.size} 盤；每盤 {a.k} 手、每批 {a.batch} 盤；主幹 {Path(a.init).parent.name}"
          f"（{model.kind}，{'凍結' if a.freeze_backbone else f'一起練、學習率 {a.lr_backbone:g}'}）；頭學習率 {a.lr:g}", flush=True)
    use_amp = dev.type == "cuda"
    adt = amp_dtype(dev) if use_amp else torch.float32
    table = build_target_table(a.soft_alpha, NUM_LEVELS, dev)
    log = open(out / "log.csv", "a", encoding="utf-8")
    if step == 0:
        log.write("step,which,acc,score_bayes,score_question,base_acc,base_score_bayes,base_score_question\n")

    def do_eval():
        for name, ld in (("val", val_ld), ("train_sample", tsm_ld)):
            h, b = _evaluate(model, ld, dev, set_id, use_amp, adt)
            print(f"  [eval] step {step} {('驗證玩家' if name == 'val' else '訓練玩家抽樣'):6s} | 池化頭 acc {h['acc']:.4f} bayes "
                  f"{h['score_bayes']:.4f} 模擬測試題 {h['score_question']:.4f} | 主幹逐手 acc {b['acc']:.4f} bayes {b['score_bayes']:.4f} "
                  f"模擬測試題 {b['score_question']:.4f}", flush=True)
            log.write(f"{step},{name},{h['acc']:.5f},{h['score_bayes']:.5f},{h['score_question']:.5f},"
                      f"{b['acc']:.5f},{b['score_bayes']:.5f},{b['score_question']:.5f}\n")
            log.flush()

    if step == 0 and a.eval_every > 0:
        do_eval()
    t_start = time.time()
    step0 = step
    done, epoch = False, 0
    model.train()
    while not done:
        gen = torch.Generator().manual_seed(a.seed + 1000 * epoch + step)
        ld = DataLoader(train_ds, batch_size=a.batch, shuffle=True, generator=gen, drop_last=True,
                        persistent_workers=False, **common)
        for planes, y, _ in ld:
            lr_f = min(1.0, (step + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / a.steps)))
            for pg, b in zip(opt.param_groups, base_lr):
                pg["lr"] = b * lr_f
            B, K = planes.shape[0], planes.shape[1]
            x = planes.view(B * K, *planes.shape[2:]).to(dev, non_blocking=True).float()
            x = x.contiguous(memory_format=torch.channels_last)
            y = y.to(dev)
            lengths = torch.full((B,), K, dtype=torch.long, device=dev)
            with torch.autocast(device_type=dev.type, dtype=adt, enabled=use_amp):
                logits = model(x, lengths)
            logp = F.log_softmax(logits.float(), -1)
            loss = -(table[y] * logp).sum(-1).mean() if table is not None else F.nll_loss(logp, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 2.0)
            opt.step()
            step += 1
            if step % a.log_every == 0:
                acc = (logits.argmax(1) == y).float().mean().item()
                el = time.time() - t_start
                print(f"step {step} | loss {loss.item():.4f} | 本批 acc {acc:.3f} | lr×{lr_f:.3f} | "
                      f"{el / 60:.1f} 分（{1000 * el / max(1, step - step0):.0f} 毫秒／步，含評估）", flush=True)
            done = step >= a.steps or (time.time() - t_start) / 3600 > a.max_hours
            if step % a.save_every == 0 or done:
                tmp = out / "last.pt.tmp"
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg}, tmp)
                os.replace(tmp, ck)
            if a.eval_every > 0 and (step % a.eval_every == 0 or (done and step >= a.steps)):
                do_eval()
            if done:
                break
        epoch += 1
    log.close()
    print(f"訓練結束：step {step}（{(time.time() - t_start) / 3600:.2f} 小時）", flush=True)


# ---------------------------------------------------------------------------------------------- 推論
def load_ranknet(ckpt: Path, dev=None):
    torch, nn, F = _torch()
    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(ckpt, map_location=dev, weights_only=False)
    c = st["cfg"]
    if not Path(c["init"]).exists():
        raise SystemExit(f"找不到主幹 {c['init']}（只用來建網路的形狀，權重會被覆蓋）")
    backbone, tr = _backbone(c["init"], dev)
    model = build_ranknet(backbone, c["hid"], int(tr.get("num_classes", NUM_LEVELS)), c.get("freeze_backbone", False)).to(dev)
    model.load_state_dict(st["model"])
    model.eval()
    return model, c, tr, dev


def game_logp(model, dev, data: Path, tr: dict, games: np.ndarray, side: str, syms=1, batch_games: int = 32,
              workers: int = 8, chunk: int = 2048) -> np.ndarray:
    """每盤取這一方的全部手（第 min_ply 手起）→ (盤數, 10) 池化頭的 log softmax（syms 向對稱平均 logits），順序 = games。"""
    torch, nn, F = _torch()
    from torch.utils.data import DataLoader
    from src.infer_utils import amp_dtype, sym_torch
    from src.move_features import sym_set
    from src.packed_dataset import collate_varlen
    ds = _base_dataset(data, tr, 0, False).with_side(side).subset(np.asarray(games, np.int64), train=False, seed=0)
    ds.k = 0
    ld = DataLoader(ds, batch_size=batch_games, shuffle=False, num_workers=workers, pin_memory=dev.type == "cuda",
                    collate_fn=collate_varlen)
    use_amp = dev.type == "cuda"
    adt = amp_dtype(dev) if use_amp else torch.float32
    ss = sym_set(syms)
    out, order = [], []
    with torch.no_grad():
        for planes, lens, _, g in ld:
            tot = None
            for s in ss:
                hs = []
                for a0 in range(0, planes.shape[0], chunk):
                    x = sym_torch(planes[a0:a0 + chunk].to(dev, non_blocking=True).float(), s)
                    x = x.contiguous(memory_format=torch.channels_last)
                    with torch.autocast(device_type=dev.type, dtype=adt, enabled=use_amp):
                        hs.append(model.per_move(x).float())
                lg = model.pool(torch.cat(hs, 0), lens.to(dev))
                tot = lg if tot is None else tot + lg
            out.append(F.log_softmax(tot / len(ss), -1).cpu().numpy())
            order.append(g.numpy())
    order = np.concatenate(order) if order else np.zeros(0, np.int64)
    if not np.array_equal(order, np.asarray(games)):
        raise RuntimeError("推論結果的盤順序和要求的不一樣")
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, NUM_LEVELS), np.float32)


def replace_lp(zb, lp_t: np.ndarray, lp_o: np.ndarray) -> dict:
    """主幹的每盤特徵檔 → 同樣的內容，但 lp（t_lp_*、o_lp_*、lp_target、lp_opponent）換成池化頭的。"""
    names = [str(n) for n in zb["names"]]
    col = {n: i for i, n in enumerate(names)}
    X = np.array(zb["X"], dtype=np.float32, copy=True)
    for k in range(NUM_LEVELS):
        X[:, col[f"t_lp_{k}"]] = lp_t[:, k]
        X[:, col[f"o_lp_{k}"]] = lp_o[:, k]
    d = {k: zb[k] for k in zb.files}
    d["X"], d["lp_target"], d["lp_opponent"] = X, lp_t.astype(np.float32), lp_o.astype(np.float32)
    return d


def cmd_feats(a) -> None:
    model, c, tr, dev = load_ranknet(a.ckpt)
    zb = np.load(a.base)
    games = np.asarray(zb["games"], np.int64)
    labels = np.load(Path(a.data) / "labels.npy")
    if "y" in zb.files and len(zb["y"]) and (zb["y"] >= 0).all() and not np.array_equal(zb["y"], labels[games]):
        raise SystemExit(f"{a.base} 的盤和 --data 對不上（標籤不同）")
    t0 = time.time()
    lp = {}
    for side in ("target", "opponent"):
        lp[side] = game_logp(model, dev, Path(a.data), tr, games, side, a.syms, a.batch_games, a.workers)
        print(f"{side}：{len(games)} 盤，{time.time() - t0:.0f}s", flush=True)
    d = replace_lp(zb, lp["target"], lp["opponent"])
    d["pool_ckpt"] = np.array(str(Path(a.ckpt).parent.name))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **d)
    print(f"池化頭的每盤特徵 {len(games)} 盤 -> {a.out}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="整盤池化的等級頭（試驗）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True, type=Path)
    t.add_argument("--init", required=True, type=Path, help="主幹的 last.pt（r09、k02 …；要有保留玩家的切法）")
    t.add_argument("--out", required=True, type=Path)
    t.add_argument("--k", type=int, default=32, help="訓練時每盤取幾手")
    t.add_argument("--batch", type=int, default=64, help="每批幾盤")
    t.add_argument("--steps", type=int, default=30000)
    t.add_argument("--lr", type=float, default=5e-4, help="頭的學習率")
    t.add_argument("--lr-backbone", type=float, default=1e-4)
    t.add_argument("--freeze-backbone", action="store_true", help="主幹凍結、只練頭（k02 這種大主幹建議用）")
    t.add_argument("--wd", type=float, default=0.01)
    t.add_argument("--warmup", type=int, default=500)
    t.add_argument("--hid", type=int, default=HEAD_HID)
    t.add_argument("--soft-alpha", type=float, default=0.3)
    t.add_argument("--augment", choices=("none", "d4"), default="d4")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--log-every", type=int, default=200)
    t.add_argument("--save-every", type=int, default=1000)
    t.add_argument("--eval-every", type=int, default=5000)
    t.add_argument("--train-eval-games", type=int, default=5000, help="看有沒有背人：訓練玩家抽幾盤一起評估")
    t.add_argument("--max-games", type=int, default=0, help="只用前 N 盤訓練（測試用）")
    t.add_argument("--max-hours", type=float, default=4.0)
    t.set_defaults(func=cmd_train)
    f = sub.add_parser("feats")
    f.add_argument("--ckpt", required=True, type=Path)
    f.add_argument("--data", required=True, type=Path)
    f.add_argument("--base", required=True, type=Path, help="主幹的每盤特徵檔（src.move_features 的輸出），決定盤與欄位")
    f.add_argument("--out", required=True, type=Path)
    f.add_argument("--syms", default="1", help="幾向對稱（1/2/4/8）")
    f.add_argument("--batch-games", type=int, default=32)
    f.add_argument("--workers", type=int, default=8)
    f.set_defaults(func=cmd_feats)
    a = ap.parse_args(argv)
    if a.cmd == "train" and a.warmup > max(1, a.steps // 10):
        a.warmup = max(1, a.steps // 10)
    a.func(a)


if __name__ == "__main__":
    main()

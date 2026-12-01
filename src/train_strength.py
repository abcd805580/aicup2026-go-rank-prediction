"""訓練強度分數模型（v2026-11-11，notebook 第 20 節）。模型與依據見 src/strength_model.py。

和 train_rank 的差別只有兩件事：
1. 一個 batch = 幾份「名單」。一份名單裡每個等級一格，每格 m 手，預設來自 **8 位不同的玩家**（每位 1 盤 2 手）。
   玩家是在同一個等級裡**均等**抽的（不是照盤數：train_rank 是每盤一個樣本，下很多盤的玩家佔大部分）。
2. 損失在「每一格平均之後」才算：β 用 listwise Bradley-Terry（只要求各等級的平均排好），
   cls 用和 train_rank 一樣的軟標籤交叉熵。

驗證玩家、保留玩家的切法和 train_rank 完全一樣（同一套函數、同樣的 seed），
所以用 r09 的權重初始化（--init-from）不會偷看到保留玩家，之後也能在保留玩家上學怎麼合併。

  python -m src.train_strength --data /content/data/train --ckpt .../checkpoints/s01_score_ch192_b10_m16_ho80 \\
      --init-from .../checkpoints/r09_policy_ch192_b10_k8_sym8_180k_ho80/last.pt \\
      --ch 192 --blocks 10 --steps 60000 --holdout-per-rank 80 --max-hours 4

斷線後原封不動再跑一次會續訓；練完再跑會直接跳過。
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src import run_registry
from src.go_board import NEIGH, replay_and_sample
from src.packed_dataset import (AUGMENT_CHOICES, PackedGoGames, apply_symmetry, holdout_split,
                                split_by_player_stratified)
from src.rank_metric import NUM_LEVELS, random_baseline, summarize_logp
from src.strength_model import (GoStrengthScoreNet, beta_question_metrics, composite_logp, count_params,
                                init_from_policy, listwise_bt_loss)
from src.train_rank import atomic_save, build_target_table, clean_args, load_ckpt, lr_at

ARCH_KEYS = ["in_ch", "ch", "blocks", "num_classes", "model"]
SPLIT_KEYS = ["val_players_per_rank", "val_games_per_player", "seed",
              "holdout_per_rank", "holdout_games_per_player", "holdout_seed"]
LOG_HEADER = ["step", "loss_bt", "loss_cls", "lr", "sec_per_step", "beta_corr", "beta_score",
              "cls_score_bayes", "score_question"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="強度分數模型：跨玩家聚合 + listwise Bradley-Terry")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--init-from", type=Path, default=None,
                    help="GoRankPolicyNet 的 checkpoint（同樣的 --ch／--blocks、同一批驗證／保留玩家），拿它的主幹當起點")
    # 名單
    ap.add_argument("--lists", type=int, default=5, help="每個 batch 幾份名單；實際 batch = lists × 等級數 × m")
    ap.add_argument("--m", type=int, default=16, help="每一格（一份名單裡的一個等級）幾手")
    ap.add_argument("--plies-per-game", type=int, default=2, help="每盤取幾手（m 要能被它整除）")
    ap.add_argument("--comp-players", type=int, default=0,
                    help="每一格來自幾位不同的玩家；0 = 每盤都換一位（m / plies-per-game 位）。1 = 整格同一位玩家")
    ap.add_argument("--min-ply", type=int, default=10)
    ap.add_argument("--augment", choices=list(AUGMENT_CHOICES), default="d4")
    ap.add_argument("--workers", type=int, default=8)
    # 驗證／保留玩家（要和 --init-from 的來源一樣）
    ap.add_argument("--val-players-per-rank", type=int, default=20)
    ap.add_argument("--val-games-per-player", type=int, default=30)
    ap.add_argument("--holdout-per-rank", type=int, default=0)
    ap.add_argument("--holdout-games-per-player", type=int, default=25)
    ap.add_argument("--holdout-seed", type=int, default=1001)
    ap.add_argument("--seed", type=int, default=0, help="決定驗證玩家（和 train_rank 的 --seed 同一個意思）")
    # 模型
    ap.add_argument("--in-ch", type=int, default=18)
    ap.add_argument("--ch", type=int, default=192)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--num-classes", type=int, default=NUM_LEVELS)
    ap.add_argument("--dropout", type=float, default=0.1)
    # 最佳化
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--bt-weight", type=float, default=1.0, help="β 的 listwise Bradley-Terry 損失權重")
    ap.add_argument("--cls-weight", type=float, default=1.0, help="cls（10 級、聚合後的交叉熵）損失權重")
    ap.add_argument("--soft-alpha", type=float, default=0.3)
    ap.add_argument("--clip", type=float, default=2.0)
    ap.add_argument("--eval-k", type=int, default=16, help="評估時每盤取幾手（固定取樣）")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--max-hours", type=float, default=0.0, help="0 = 不限")
    ap.add_argument("--list-seed", type=int, default=None, help="測試用：名單的抽樣固定下來")
    return ap.parse_args(argv)


class ListDataset(Dataset):
    """一個 item = 一份名單：(等級數, m, C, 19, 19) 的局面，外加每一格用了哪些 (玩家, 盤)。"""

    def __init__(self, base: PackedGoGames, games: np.ndarray, m: int, plies_per_game: int, comp_players: int,
                 num_classes: int, augment: str = "none", length: int = 1 << 40, seed: int | None = None):
        if m % plies_per_game:
            raise SystemExit(f"--m {m} 要能被 --plies-per-game {plies_per_game} 整除")
        self.sub = base.subset(games, train=True)
        self.sub.k = plies_per_game
        self.m, self.ppg, self.gpc = m, plies_per_game, m // plies_per_game
        self.comp_players = self.gpc if comp_players <= 0 else min(comp_players, self.gpc)
        self.augment = augment
        self.length = length
        self.seed = seed
        games = np.asarray(games, dtype=np.int64)
        sid = np.asarray(base.set_id)[games]
        order = np.argsort(sid, kind="stable")
        self.games_sorted = games[order]
        self.players, self.pg_start = np.unique(sid[order], return_index=True)
        self.pg_end = np.append(self.pg_start[1:], len(games))
        plab = np.asarray(base.labels)[self.games_sorted[self.pg_start]]
        self.rank_players = [np.nonzero(plab == r)[0] for r in range(num_classes)]
        empty = [r for r, p in enumerate(self.rank_players) if p.size == 0]
        if empty:
            raise SystemExit(f"等級 {empty} 沒有任何可訓練的玩家：資料太少，或 --holdout-per-rank 太大")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int):
        rng = np.random.default_rng() if self.seed is None else np.random.default_rng(self.seed * 1_000_003 + i)
        R = len(self.rank_players)
        planes = None
        info = np.zeros((R, self.gpc, 2), np.int64)
        for r in range(R):
            pool = self.rank_players[r]
            ps = rng.choice(pool, size=self.comp_players, replace=pool.size < self.comp_players)
            for j in range(self.gpc):
                p = int(ps[j % self.comp_players])
                g = int(self.games_sorted[rng.integers(self.pg_start[p], self.pg_end[p])])
                seq, tc, off = self.sub.game_input(g)
                plies = self.sub._pick_plies(seq[off:], tc, rng) + off
                x = replay_and_sample(seq, NEIGH, plies.astype(np.int32))
                if self.augment == "d4":
                    x = np.stack([apply_symmetry(q, int(s)) for q, s in zip(x, rng.integers(0, 8, size=x.shape[0]))])
                if planes is None:
                    planes = np.zeros((R, self.m) + x.shape[1:], np.float32)
                planes[r, j * self.ppg:(j + 1) * self.ppg] = x
                info[r, j] = (self.players[p], g)
        return torch.from_numpy(planes), torch.from_numpy(info)


def check_compat(saved: dict, a, what: str) -> None:
    bad = [k for k in ARCH_KEYS if str(saved.get(k)) != str(getattr(a, k))]
    if bad:
        raise SystemExit(f"{what}是用不同的模型架構訓的（" + ", ".join(
            f"{k}: 存檔={saved.get(k)} 現在={getattr(a, k)}" for k in bad) + f"）。要開新實驗請換一個 --ckpt 目錄名稱。")
    bad = [k for k in SPLIT_KEYS if str(saved.get(k)) != str(getattr(a, k))]
    if bad:
        raise SystemExit("續訓時不能改驗證／保留玩家的切法（" + ", ".join(
            f"{k}: 存檔={saved.get(k)} 現在={getattr(a, k)}" for k in bad) + "）：已經訓練過的玩家會混進驗證集。")


def init_weights(model, a) -> None:
    src = Path(a.init_from)
    if not src.exists():
        raise SystemExit(f"--init-from 找不到 {src}")
    ck = load_ckpt(src, "cpu")
    saved = ck.get("args", {})
    if (saved.get("model") or "direct") != "policy":
        raise SystemExit(f"--init-from 要是 policy 模型（train_rank --model policy），這個是 {saved.get('model')}")
    bad = [k for k in ("in_ch", "ch", "blocks", "num_classes") if str(saved.get(k)) != str(getattr(a, k))]
    if bad:
        raise SystemExit("--init-from 的模型架構和這次不同：" + ", ".join(
            f"{k}: 來源={saved.get(k)} 這次={getattr(a, k)}" for k in bad))
    bad = [k for k in ("val_players_per_rank", "val_games_per_player", "seed")
           if k in saved and str(saved[k]) != str(getattr(a, k))]
    if bad:
        raise SystemExit("--init-from 的驗證集切法和這次不同（" + ", ".join(
            f"{k}: 來源={saved.get(k)} 這次={getattr(a, k)}" for k in bad) + "），驗證分數會虛高")
    if int(a.holdout_per_rank) > 0 and (int(saved.get("holdout_per_rank", 0)) != int(a.holdout_per_rank)
                                        or int(saved.get("holdout_seed", 1001)) != int(a.holdout_seed)):
        raise SystemExit(f"--init-from 的來源模型沒有保留同一批玩家（來源 holdout_per_rank={saved.get('holdout_per_rank', 0)}、"
                         f"holdout_seed={saved.get('holdout_seed', 1001)}），它訓練時看過這次要保留的玩家；"
                         "請用保留同一批玩家的模型（r09），或不給 --init-from 從頭訓練")
    copied = init_from_policy(model, ck["model"])
    print(f"[init] 主幹與直接頭來自 {src}（step {ck.get('step')}，{len(copied)} 個參數）；「這一手」的輸入通道從 0 開始，β 頭重新初始化")


@torch.no_grad()
def evaluate(model, loader, device, set_id) -> dict:
    """驗證玩家：每盤固定取 eval-k 手 → 每盤的平均 β、平均 log 機率 → 模擬測試題。"""
    model.eval()
    betas, lps, ys, gs = [], [], [], []
    for planes, y, g in loader:
        b, k = planes.shape[0], planes.shape[1]
        x = planes.flatten(0, 1).to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            beta, logits = model(x)
        betas.append(beta.float().view(b, k).mean(1).cpu().numpy())
        lps.append(F.log_softmax(logits.float(), dim=-1).view(b, k, -1).mean(1).cpu().numpy())
        ys.append(y.numpy())
        gs.append(g.numpy())
    model.train()
    y, g = np.concatenate(ys), np.concatenate(gs)
    cls = summarize_logp(np.concatenate(lps), y, set_id[g])
    bm = beta_question_metrics(np.concatenate(betas), y, set_id[g])
    return {"beta_corr": bm["corr"], "beta_score": bm["score"], "cls_score_bayes": cls["score_bayes"],
            "score_question": cls["score_question"], "n_questions": cls["n_questions"]}


def main(argv=None):
    a = parse_args(argv)
    a.model = "score"
    if a.warmup > a.steps // 10:
        a.warmup = max(1, a.steps // 10)
        print(f"  [注意] --warmup 對 --steps {a.steps} 來說太長，自動調成 {a.warmup}")
    if a.bt_weight <= 0 and a.cls_weight <= 0:
        raise SystemExit("--bt-weight 和 --cls-weight 不能都是 0")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.ckpt.mkdir(parents=True, exist_ok=True)

    base = PackedGoGames(a.data, k=a.eval_k, min_ply=a.min_ply)
    if not (base.set_id >= 0).any():
        raise SystemExit("資料沒有玩家編號（set_id），不能按玩家抽樣")
    tr, va = split_by_player_stratified(base.set_id, base.labels, a.val_players_per_rank,
                                        a.val_games_per_player, seed=a.seed)
    a.holdout_players = a.holdout_games = 0
    if a.holdout_per_rank > 0:
        hp, _ = holdout_split(base.set_id, base.labels, va, a.holdout_per_rank,
                              a.holdout_games_per_player, seed=a.holdout_seed)
        keep = ~np.isin(base.set_id[tr], hp)
        a.holdout_players, a.holdout_games = int(hp.size), int((~keep).sum())
        print(f"保留玩家（訓練時完全不看，之後拿來學怎麼合併證據）：{hp.size} 位 / 拿掉 {a.holdout_games} 盤")
        tr = tr[keep]
    tr = tr[base.hd[tr] < 2]                # 讓 2 子以上的棋不訓練（測試題沒有，特徵也不算）
    va = va[base.hd[va] < 2]
    comp_players = a.comp_players
    train_ds = ListDataset(base, tr, a.m, a.plies_per_game, comp_players, a.num_classes, a.augment, seed=a.list_seed)
    val_ds = base.subset(va, train=False, seed=a.seed)
    common = dict(num_workers=a.workers, pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    if a.workers > 0:
        common["prefetch_factor"] = 4
    train_ld = DataLoader(train_ds, batch_size=a.lists, shuffle=False, **common)
    val_ld = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=a.workers // 2,
                        pin_memory=device.type == "cuda")

    model = GoStrengthScoreNet(a.in_ch, a.ch, a.blocks, a.num_classes, dropout=a.dropout)
    model = model.to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    target_table = build_target_table(a.soft_alpha, a.num_classes, device)

    cfg = clean_args(a)
    # 登記簿的欄位沿用 train_rank 的名字：k = 每格幾手、batch_games = 名單數；其餘寫進 loss_level
    reg_cfg = {**cfg, "k": a.m, "batch_games": a.lists,
               "loss_level": f"list-bt{a.bt_weight:g}-cls{a.cls_weight:g}-cp{train_ds.comp_players}-ppg{a.plies_per_game}"}
    step, best = 0, -1.0
    last_path, best_path = a.ckpt / "last.pt", a.ckpt / "best.pt"
    if last_path.exists():
        ck = load_ckpt(last_path, device)
        check_compat(ck.get("args", {}), a, f"這個 checkpoint 目錄（{a.ckpt}）")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best", -1.0)
        elapsed_before = float(ck.get("seconds", 0.0))
        print(f"[resume] 從 step {step} 續訓，目前最佳 = {best:.4f}（已累計 {elapsed_before / 3600:.1f} 小時）")
        if step >= a.steps:
            print(f"這個實驗已經練完（{step} / {a.steps} 步），這次不用再訓練。")
            return
    else:
        elapsed_before = 0.0
        if a.init_from is not None:
            init_weights(model, a)
        (a.ckpt / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    run_registry.upsert(a.ckpt, reg_cfg, status="running", step=step, best=best, seconds=elapsed_before)

    n_pl = [int(p.size) for p in train_ds.rank_players]
    print(f"train {len(tr)} 盤 / {len(train_ds.players)} 位玩家（各等級 {min(n_pl)}～{max(n_pl)} 位）| "
          f"val {len(np.unique(base.set_id[va]))} 位玩家 / {len(va)} 盤 | 參數 {count_params(model) / 1e6:.2f}M | "
          f"batch {a.lists} 份名單 × {a.num_classes} 級 × {a.m} 手 = {a.lists * a.num_classes * a.m}"
          f"（每格 {train_ds.comp_players} 位玩家、每盤 {a.plies_per_game} 手）| 亂猜基準 {random_baseline():.4f}")

    log_path = a.ckpt / "log.csv"
    new_log = not log_path.exists()
    log_fh = log_path.open("a", newline="", encoding="utf-8")
    log = csv.writer(log_fh)
    if new_log:
        log.writerow(LOG_HEADER)

    def save(path):
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "args": cfg,
                     "seconds": elapsed_before + (time.time() - t0)}, path)

    t0 = tlast = time.time()
    run_bt = run_cls = 0.0
    nrun = 0
    R = a.num_classes
    y = torch.arange(R, device=device).repeat(a.lists)
    model.train()
    for planes, _ in train_ld:
        if step >= a.steps:
            break
        lr = lr_at(step, a)
        for g in opt.param_groups:
            g["lr"] = lr
        nl = planes.shape[0]
        x = planes.flatten(0, 2).to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            beta, logits = model(x)
        loss_bt = listwise_bt_loss(beta.view(nl, R, a.m).mean(2))
        clp = composite_logp(logits, nl, R, a.m)
        yy = y[: nl * R]
        loss_cls = F.nll_loss(clp, yy) if target_table is None else -(target_table[yy] * clp).sum(-1).mean()
        loss = a.bt_weight * loss_bt + a.cls_weight * loss_cls
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        run_bt += loss_bt.item()
        run_cls += loss_cls.item()
        nrun += 1
        step += 1

        if step % a.log_every == 0:
            sps = (time.time() - tlast) / a.log_every
            tlast = time.time()
            print(f"step {step:>7} bt {run_bt / nrun:.4f} cls {run_cls / nrun:.4f} lr {lr:.2e} {sps * 1000:.0f} ms/step", flush=True)
            log.writerow([step, round(run_bt / nrun, 5), round(run_cls / nrun, 5), lr, round(sps, 4), "", "", "", ""])
            log_fh.flush()
            run_bt = run_cls = 0.0
            nrun = 0

        if step % a.eval_every == 0:
            m = evaluate(model, val_ld, device, base.set_id)
            # 挑 best：兩種證據的模擬測試題分數平均（哪個損失權重是 0 就不算它）
            parts = ([m["beta_score"]] if a.bt_weight > 0 else []) + ([m["score_question"]] if a.cls_weight > 0 else [])
            sel = float(np.mean(parts))
            print(f"  [eval] step {step} | β：和等級的相關 {m['beta_corr']:.4f}、模擬測試題 {m['beta_score']:.4f} | "
                  f"cls：單盤 {m['cls_score_bayes']:.4f}、模擬測試題 {m['score_question']:.4f}（{m['n_questions']} 題）", flush=True)
            log.writerow([step, "", "", "", "", m["beta_corr"], m["beta_score"], m["cls_score_bayes"], m["score_question"]])
            log_fh.flush()
            run_registry.upsert(a.ckpt, reg_cfg, status="running", step=step, best=max(best, sel),
                                seconds=elapsed_before + (time.time() - t0), last_eval=m)
            if sel > best:
                best = sel
                save(best_path)
                print(f"  [best] {best:.4f} -> {best_path}")

        if step % a.save_every == 0:
            save(last_path)

        if a.max_hours and (time.time() - t0) / 3600 >= a.max_hours:
            print(f"[stop] 到達 --max-hours {a.max_hours}，存檔收工")
            break

    save(last_path)
    log_fh.close()
    run_registry.upsert(a.ckpt, reg_cfg, status="done" if step >= a.steps else "paused", step=step, best=best,
                        seconds=elapsed_before + (time.time() - t0))
    print(f"結束於 step {step}，最佳 = {best:.4f}")


if __name__ == "__main__":
    main()

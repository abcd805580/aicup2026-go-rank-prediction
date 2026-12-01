"""KataGo 標準網路的「每一手損失幾目」（v2026-11-10）：下得準不準，而不是像不像某個棋力的人。

為什麼：第 10 節試過的 KataGo 人類棋風模型量的是「像不像 rank_xk 的人」，和我們的 CNN 是同一種訊號，所以沒幫助。
這裡改用 KataGo 的標準網路（強度遠超職業）評估**每一個局面**的目差（scoreLead），
某一手的損失 = 下這一手之前的目差 − 下完之後的目差（從下這一手的人的角度）。
棋力越高，大失誤越少；而且最後局面的目差可以近似「這盤誰贏」，配上對手的強度就知道目標玩家比對手強還弱。

外部資源（報告要揭露）
  * KataGo（https://github.com/lightvector/KataGo）
  * 網路 kata1-b28c512nbt-s13255194368-d5935380940（katagotraining.org，2026-06，KataGo Neural Network License，
    https://katagotraining.org/network_license/）。只用網路的原始輸出（maxVisits=1，不搜尋）。

做法：每盤一個查詢（analyzeTurns = 0..手數，每個局面一次網路評估），存每個局面的 scoreLead 與 winrate（黑方角度）。
要算哪幾盤照 --games-from 那份特徵檔（move_features 的 npz）的 games，所以和 CNN 特徵逐盤對得上。
讓子棋（HD≥2）的讓子石不在 packed 的手順裡，跳過（官方測試題沒有讓子棋）。結果分塊存檔、斷線續跑。

  python -m src.katago_loss --data /content/data/train --games-from .../feats_val__r06.npz --out .../katago_loss/val \\
      --katago /content/katago/katago.sh --model .../kata1-b28c512nbt-....bin.gz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from src.go_board import STRIDE
from src.katago_features import Engine, game_moves, katago_moves, komi_for, load_packed, write_config

LOSS_VERSION = 1
LOSS_CLIP = (-5.0, 30.0)            # 單手損失的截斷（網路的雜訊、已經輸贏確定的局面）
PHASES = ((0, 60), (60, 160), (160, 10 ** 6))
FEATURE_NAMES = (["t_loss", "t_big3", "t_big10", "o_loss", "o_big3", "o_big10"]
                 + [f"t_loss_ph{i}" for i in range(3)] + [f"o_loss_ph{i}" for i in range(3)]
                 + ["t_final", "t_finalwin"])


def make_query(qid: str, mv: np.ndarray, komi: float, rules: str = "chinese") -> dict:
    T = len(mv)
    return {"id": qid, "moves": katago_moves(mv), "rules": rules, "komi": float(komi),
            "boardXSize": 19, "boardYSize": 19, "analyzeTurns": list(range(T + 1)),
            "maxVisits": 1, "includePolicy": False,
            "overrideSettings": {"rootNumSymmetriesToSample": 1}}


def move_losses(score: np.ndarray, mv: np.ndarray) -> np.ndarray:
    """score[t] = 第 t 個局面（下完前 t 手）的目差，黑方角度；回傳每一手的損失（下的那一方角度，正 = 虧）。"""
    color = (np.asarray(mv, np.int64) // STRIDE + 1)
    delta = score[1:len(mv) + 1] - score[:len(mv)]
    return np.where(color == 1, -delta, delta)


def game_features(score: np.ndarray, winrate: np.ndarray, mv: np.ndarray, tcolor: int) -> np.ndarray:
    """一盤的特徵（FEATURE_NAMES 的順序）。沒有結果的盤回傳全 NaN。"""
    out = np.full(len(FEATURE_NAMES), np.nan)
    if score is None or len(score) != len(mv) + 1 or not np.isfinite(score).all():
        return out
    loss = np.clip(move_losses(score, mv), *LOSS_CLIP)
    color = np.asarray(mv, np.int64) // STRIDE + 1
    t = np.arange(len(mv))
    vals = []
    for side in (color == tcolor, color != tcolor):
        x = loss[side]
        vals += [x.mean() if x.size else np.nan, (x > 3).mean() if x.size else np.nan,
                 (x > 10).mean() if x.size else np.nan]
    ph = []
    for side in (color == tcolor, color != tcolor):
        for lo, hi in PHASES:
            x = loss[side & (t >= lo) & (t < hi)]
            ph.append(x.mean() if x.size else np.nan)
    sgn = 1.0 if tcolor == 1 else -1.0
    final = float(np.clip(sgn * score[-1], -30, 30) / 30)
    fw = float(winrate[-1] if tcolor == 1 else 1 - winrate[-1])
    out[:] = vals[:3] + vals[3:] + ph + [final, fw]
    return out


def compute_chunk(engine: Engine, d: dict, games: np.ndarray, rules: str, max_inflight: int):
    G = len(games)
    moves = [game_moves(d, int(g)) for g in games]
    skip = np.array([int(d["hd"][g]) >= 2 or len(m) == 0 for g, m in zip(games, moves)])
    lens = np.array([len(m) + 1 for m in moves])
    off = np.concatenate([[0], np.cumsum(lens)])
    score = np.full(off[-1], np.nan, np.float32)
    win = np.full(off[-1], np.nan, np.float32)

    def jobs():
        for i, g in enumerate(games):
            if not skip[i]:
                yield make_query(str(i), moves[i], komi_for(d["hd"][g]), rules), lens[i]

    def on_result(qid, turn, obj):
        i = int(qid)
        ri = obj.get("rootInfo") or {}
        if 0 <= turn < lens[i] and "scoreLead" in ri:
            score[off[i] + turn] = ri["scoreLead"]
            win[off[i] + turn] = ri.get("winrate", np.nan)

    st = engine.run(jobs(), on_result, max_inflight=max_inflight)
    st["evals"] = int(lens[~skip].sum())
    return {"games": games.astype(np.int64), "offsets": off.astype(np.int64), "score": score, "winrate": win,
            "skipped": skip}, st


def load_loss(out_dir: Path) -> dict:
    """所有分塊接起來：每盤的 scoreLead / winrate 序列（照 games 原本的順序）。"""
    parts = sorted(Path(out_dir).glob("chunk_*.npz"))
    if not parts:
        raise SystemExit(f"{out_dir} 裡沒有 chunk_*.npz")
    games, score, win = [], [], []
    for p in parts:
        z = np.load(p)
        o = z["offsets"]
        for i in range(len(z["games"])):
            games.append(int(z["games"][i]))
            score.append(z["score"][o[i]:o[i + 1]].astype(np.float64))
            win.append(z["winrate"][o[i]:o[i + 1]].astype(np.float64))
    return {"games": np.array(games), "score": score, "winrate": win}


def features_for(data: Path | dict, loss_dir: Path, games: np.ndarray) -> np.ndarray:
    """games（例如特徵檔的 games）每盤一列 FEATURE_NAMES；找不到或跳過的盤是 NaN。"""
    d = load_packed(data) if not isinstance(data, dict) else data
    L = load_loss(loss_dir)
    pos = {g: i for i, g in enumerate(L["games"].tolist())}
    X = np.full((len(games), len(FEATURE_NAMES)), np.nan)
    for r, g in enumerate(np.asarray(games).tolist()):
        i = pos.get(int(g))
        if i is not None:
            X[r] = game_features(L["score"][i], L["winrate"][i], game_moves(d, int(g)), int(d["tcolor"][g]))
    return X


def main(argv=None):
    ap = argparse.ArgumentParser(description="KataGo 標準網路：每個局面的目差 → 每一手損失幾目")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--games-from", type=Path, default=None, help="move_features 的特徵檔：照它的 games 算")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--katago", required=True)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--rules", default="chinese")
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-inflight", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/katago_loss_work"))
    a = ap.parse_args(argv)
    d = load_packed(a.data)
    if a.games_from is not None:
        games = np.asarray(np.load(a.games_from)["games"], np.int64)
    else:
        games = np.arange(len(d["labels"]), dtype=np.int64)
    if a.limit > 0:
        games = games[:a.limit]
    meta = {"loss_version": LOSS_VERSION, "model": a.model.name, "rules": a.rules, "n_games": int(len(games)),
            "chunk": a.chunk, "games_from": str(a.games_from), "data": str(a.data)}
    a.out.mkdir(parents=True, exist_ok=True)
    mp = a.out / "meta.json"
    if mp.exists():
        old = json.loads(mp.read_text(encoding="utf-8"))
        diff = [k for k in ("loss_version", "model", "rules", "n_games", "chunk") if old.get(k) != meta.get(k)]
        if diff:
            raise SystemExit(f"{a.out} 裡已有不同設定的結果（{diff}）：換一個 --out")
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    chunks = [games[i:i + a.chunk] for i in range(0, len(games), a.chunk)]
    todo = [ci for ci in range(len(chunks)) if not (a.out / f"chunk_{ci:05d}.npz").exists()]
    print(f"{len(games)} 盤 | {len(chunks)} 塊、還要算 {len(todo)} 塊 | 網路 {a.model.name}", flush=True)
    if not todo:
        print("全部算過了")
        return
    cfg = write_config(a.work_dir / "analysis.cfg", a.threads, a.batch, a.work_dir / "logs")
    eng = Engine(a.katago, cfg, a.model, None, a.work_dir / "katago_stderr.log")
    t0, n_eval = time.time(), 0
    try:
        for c_i, ci in enumerate(todo):
            res, st = compute_chunk(eng, d, chunks[ci], a.rules, a.max_inflight)
            miss = int(np.isnan(res["score"]).sum() - (res["offsets"][1:] - res["offsets"][:-1])[res["skipped"]].sum())
            tmp = a.out / f"chunk_{ci:05d}.tmp.npz"
            np.savez(tmp, **res)
            os.replace(tmp, a.out / f"chunk_{ci:05d}.npz")
            n_eval += st["evals"]
            el = time.time() - t0
            print(f"  塊 {ci + 1}/{len(chunks)}：{st['evals'] / max(st['seconds'], 1e-9):.0f} 局面/秒、查詢錯誤 "
                  f"{st['query_errors']}、缺值 {miss}、跳過（讓子棋）{int(res['skipped'].sum())} 盤 | 已 {el / 60:.1f} 分、"
                  f"預估還要 {(len(todo) - c_i - 1) * el / (c_i + 1) / 60:.1f} 分", flush=True)
            if st["query_errors"]:
                print("    第一個錯誤：", st["first_error"])
    finally:
        eng.close()
    print(f"完成：{n_eval} 個局面、{(time.time() - t0) / 60:.1f} 分鐘 -> {a.out}")


if __name__ == "__main__":
    main()

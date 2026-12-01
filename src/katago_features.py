"""KataGo 人類棋風模型的特徵：目標玩家實際下的那一手，在各棋力 profile 下的機率。

外部資源（報告要揭露）
  * KataGo（https://github.com/lightvector/KataGo），程式碼授權見 repo 的 LICENSE
  * 人類棋風模型 b18c384nbt-humanv0（KataGo v1.15.0 釋出，2024-07），
    KataGo Neural Network License（MIT 類：可使用、修改、散布，要附版權與授權聲明）
    https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz
  * 用法：KataGo analysis engine，每個查詢用 overrideSettings.humanSLProfile 指定棋力（rank_20k～rank_9d），
    maxVisits=1、includePolicy=true，只取網路的原始落子機率（不搜尋）。

做法
  每盤取目標玩家的 k 手（取法和 CNN 推論一樣：第 min_ply 手以後、目標玩家的顏色、每盤固定 seed），
  對每個 profile 各送一個查詢（analyzeTurns 一次列出這盤要看的所有手數），
  記下「實際那一手」的 log 機率、它是不是第一選擇、以及那個局面的落子分布熵。
  結果分塊存成 npz（每塊 --chunk 盤），斷線後重跑會從沒做完的那一塊接著做。

  python -m src.katago_features --data /content/data/train --split val \\
      --ckpt .../checkpoints/r06_.../last.pt --out .../katago/val_k24 \\
      --katago /content/katago/katago.sh --model .../b18c384nbt-humanv0.bin.gz

  python -m src.katago_features --check --data /content/data/test_public --katago ... --model ...
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from src.go_board import N, PASS, STRIDE

try:  # orjson 快很多（每個回應有 362 個浮點數）；沒有就用標準庫
    import orjson as _fastjson

    def _loads(s):
        return _fastjson.loads(s)
except Exception:  # pragma: no cover
    def _loads(s):
        return json.loads(s)

FEATURE_VERSION = 1
GTP_COLS = "ABCDEFGHJKLMNOPQRST"          # GTP 座標沒有 I
LOGP_FLOOR = float(np.log(1e-6))           # 機率 0（或非法）時的下限
PROFILE_SETS = {
    # 試跑：範圍寬一點，看哪些 profile 有用
    "pilot16": ["rank_20k", "rank_15k", "rank_12k", "rank_10k", "rank_8k", "rank_6k", "rank_4k", "rank_2k",
                "rank_1k", "rank_1d", "rank_2d", "rank_3d", "rank_4d", "rank_5d", "rank_7d", "rank_9d"],
    "check2": ["rank_20k", "rank_9d"],
}
HUMAN_MODEL_URL = "https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz"


# ---------------------------------------------------------------------------
# 座標與查詢
# ---------------------------------------------------------------------------

def idx_to_gtp(idx: int) -> str:
    """盤上座標（r*19+c，r=0 是最上面一列，和 SGF 一樣）-> GTP（"Q16"）；361 -> "pass"。

    KataGo 的 policy 陣列由左上（A19）往右下排、最後一格是 pass，所以 policy[idx] 就是這一手的機率。
    """
    idx = int(idx)
    if idx == PASS:
        return "pass"
    r, c = divmod(idx, N)
    return f"{GTP_COLS[c]}{N - r}"


def gtp_to_idx(s: str) -> int:
    s = s.strip().upper()
    if s == "PASS":
        return PASS
    c = GTP_COLS.index(s[0])
    r = N - int(s[1:])
    return r * N + c


def katago_moves(mv: np.ndarray) -> list:
    """packed 的手數序列 -> [["B","Q16"],["W","D4"],…]（顏色照棋譜上記的，不假設交替）。"""
    out = []
    for v in np.asarray(mv, dtype=np.int64):
        idx, color = int(v % STRIDE), int(v // STRIDE) + 1
        out.append(["B" if color == 1 else "W", idx_to_gtp(idx)])
    return out


def pick_plies(mv: np.ndarray, tcolor: int, k: int, min_ply: int, rng: np.random.Generator) -> np.ndarray:
    """要看的手數（0 起算；第 t 手 = 下完前 t 手之後、輪到 mv[t]）。取法和 PackedGoGames._pick_plies 一樣，
    但手數不夠時不重複取（重複的查詢對 KataGo 只是浪費時間）。"""
    T = len(mv)
    if T == 0:
        return np.zeros(0, np.int64)
    lo = min(min_ply, max(T - 1, 0))
    elig = np.arange(lo, T)
    if tcolor > 0 and elig.size:
        colors = (np.asarray(mv)[elig] // STRIDE + 1).astype(np.int64)
        sel = elig[colors == tcolor]
        if sel.size:
            elig = sel
    if k <= 0 or elig.size <= k:
        return elig.astype(np.int64)
    return np.sort(rng.choice(elig, size=k, replace=False)).astype(np.int64)


def komi_for(hd: int) -> float:
    """互先 7.5；讓先（HD1）不貼目。"""
    return 0.0 if int(hd) == 1 else 7.5


def make_query(qid: str, mv: np.ndarray, plies: np.ndarray, profile: str, komi: float,
               rules: str = "chinese", symmetries: int = 1) -> dict:
    last = int(plies.max())
    return {"id": qid, "moves": katago_moves(np.asarray(mv)[:last]), "rules": rules, "komi": float(komi),
            "boardXSize": N, "boardYSize": N, "analyzeTurns": [int(p) for p in plies],
            "maxVisits": 1, "includePolicy": True,
            "overrideSettings": {"humanSLProfile": profile, "ignorePreRootHistory": False,
                                 "rootNumSymmetriesToSample": int(symmetries)}}


def policy_stats(policy, move_idx: int) -> tuple[float, bool, float]:
    """(實際那一手的 log 機率, 是不是第一選擇, 這個局面的落子分布熵)。非法的格子是 -1。"""
    p = np.asarray(policy, dtype=np.float64)
    q = np.where(p > 0, p, 0.0)
    s = q.sum()
    if s <= 0:
        return LOGP_FLOOR, False, 0.0
    q = q / s
    pm = q[move_idx] if 0 <= move_idx < q.size else 0.0
    logp = float(np.log(pm)) if pm > 0 else LOGP_FLOOR
    nz = q[q > 0]
    ent = float(-(nz * np.log(nz)).sum())
    return max(logp, LOGP_FLOOR), bool(q.argmax() == move_idx), ent


# ---------------------------------------------------------------------------
# 資料
# ---------------------------------------------------------------------------

def load_packed(root: Path) -> dict:
    """只讀需要的陣列（不 import torch，沒有 GPU 的機器也能跑）。"""
    root = Path(root)
    d = {"moves": np.load(root / "moves.npy", mmap_mode="r"), "offsets": np.load(root / "offsets.npy"),
         "tcolor": np.load(root / "target_color.npy"), "labels": np.load(root / "labels.npy").astype(np.int64)}
    n = len(d["labels"])
    d["hd"] = np.load(root / "hd.npy") if (root / "hd.npy").exists() else np.zeros(n, np.int8)
    d["set_id"] = np.load(root / "set_id.npy") if (root / "set_id.npy").exists() else np.full(n, -1, np.int32)
    return d


def game_moves(d: dict, g: int) -> np.ndarray:
    return np.asarray(d["moves"][d["offsets"][g]: d["offsets"][g + 1]], dtype=np.int64)


def select_games(d: dict, split: str, ckpt: Path | None, n_sample: int, seed: int,
                 keep_handicap: bool, limit: int) -> tuple[np.ndarray, dict]:
    """要算的盤（遞增排序）。val = 和訓練時同一批驗證玩家；train-sample = 驗證玩家以外隨機抽；all = 全部。
    官方測試題沒有讓子棋（HD≥2），預設拿掉。"""
    n = len(d["labels"])
    info = {"split": split}
    if split == "all":
        games = np.arange(n)
    else:
        tr = {}
        if ckpt is not None:
            import torch  # 只有要讀 checkpoint 的驗證集切法時才需要

            tr = torch.load(ckpt, map_location="cpu", weights_only=False).get("args", {})
        from src.packed_dataset import split_by_player_stratified

        vseed = int(tr.get("seed", 0))
        _, val_idx = split_by_player_stratified(d["set_id"], d["labels"], int(tr.get("val_players_per_rank", 20)),
                                                int(tr.get("val_games_per_player", 30)), seed=vseed)
        info.update(val_seed=vseed, n_val_all=int(len(val_idx)))
        if split == "val":
            games = np.sort(val_idx)
        elif split == "train-sample":
            val_players = np.unique(d["set_id"][val_idx])
            pool = np.nonzero(~np.isin(d["set_id"], val_players) & (d["labels"] >= 0))[0]
            if not keep_handicap:
                pool = pool[d["hd"][pool] < 2]
            rng = np.random.default_rng(seed)
            games = np.sort(rng.choice(pool, size=min(n_sample, pool.size), replace=False))
        else:
            raise SystemExit(f"--split 只能是 val、train-sample、all，收到 {split!r}")
    if not keep_handicap:
        n0 = games.size
        games = games[d["hd"][games] < 2]
        info["dropped_handicap"] = int(n0 - games.size)
    if limit > 0:
        games = games[:limit]
    return games.astype(np.int64), info


# ---------------------------------------------------------------------------
# KataGo analysis engine
# ---------------------------------------------------------------------------

def write_config(path: Path, threads: int, batch: int, log_dir: Path) -> Path:
    """最小的 analysis 設定。maxVisits=1：只要網路的原始輸出，不搜尋。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([
        f"logDir = {log_dir}",
        "logToStderr = false",
        "maxVisits = 1",
        f"numAnalysisThreads = {threads}",
        "numSearchThreadsPerAnalysisThread = 1",
        f"nnMaxBatchSize = {batch}",
        "nnCacheSizePowerOfTwo = 18",
        "nnMutexPoolSizePowerOfTwo = 14",
        "reportAnalysisWinratesAs = BLACK",
        "",
    ]), encoding="utf-8")
    return path


class Engine:
    """用 subprocess 開 `katago analysis`，一邊送查詢、一邊收回應。"""

    def __init__(self, katago: str, config: Path, model: Path, human_model: Path | None, stderr_log: Path,
                 startup_timeout: float = 600.0):
        cmd = [katago, "analysis", "-config", str(config), "-model", str(model)]
        if human_model is not None:
            cmd += ["-human-model", str(human_model)]
        self.cmd = cmd
        self.stderr_log = stderr_log
        stderr_log.parent.mkdir(parents=True, exist_ok=True)
        self._err = open(stderr_log, "w", encoding="utf-8")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err,
                                  text=True, bufsize=1 << 20)
        self.startup_timeout = startup_timeout

    def stderr_tail(self, n: int = 30) -> str:
        try:
            self._err.flush()
            return "\n".join(self.stderr_log.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
        except Exception:
            return ""

    def run(self, jobs, on_result, max_inflight: int = 512) -> dict:
        """jobs：可疊代的 (query, n_turns)。on_result(qid, turn, obj)。回傳統計。

        送查詢在另一條執行緒；最多 max_inflight 個查詢還沒收完，避免把整份資料一次塞進管線。
        """
        sem = threading.Semaphore(max_inflight)
        remaining: dict[str, int] = {}
        lock = threading.Lock()
        sent = {"n": 0, "done": False, "error": None}

        self._runs = getattr(self, "_runs", 0) + 1
        barrier = f"__barrier_{self._runs}__"

        def writer():
            try:
                for q, n_turns in jobs:
                    sem.acquire()
                    with lock:
                        remaining[q["id"]] = n_turns
                    self.p.stdin.write(json.dumps(q, separators=(",", ":")) + "\n")
                    self.p.stdin.flush()          # 不 flush 的話查詢會卡在緩衝區，KataGo 收不到
                    sent["n"] += 1
                # 最後送一個馬上會回應的查詢當結束記號：收到它、而且沒有未完成的查詢，就代表這一輪做完了
                self.p.stdin.write(json.dumps({"id": barrier, "action": "query_version"}) + "\n")
                self.p.stdin.flush()
            except Exception as e:  # pragma: no cover
                sent["error"] = e
            finally:
                sent["done"] = True

        th = threading.Thread(target=writer, daemon=True)
        th.start()
        stats = {"responses": 0, "query_errors": 0, "warnings": {}, "first_error": None}
        finished = 0
        barrier_seen = False
        t0 = time.time()
        while True:
            with lock:
                pending = len(remaining)
            if barrier_seen and pending == 0:
                break
            if sent["error"] is not None:
                break
            line = self.p.stdout.readline()
            if not line:
                if self.p.poll() is not None:
                    raise RuntimeError(f"KataGo 結束了（exit {self.p.returncode}）。stderr 最後幾行：\n"
                                       + self.stderr_tail())
                if time.time() - t0 > self.startup_timeout and stats["responses"] == 0:
                    raise RuntimeError("KataGo 很久沒有回應。stderr 最後幾行：\n" + self.stderr_tail())
                continue
            line = line.strip()
            if not line:
                continue
            obj = _loads(line)
            qid = obj.get("id")
            if qid == barrier:
                barrier_seen = True
                continue
            if "error" in obj:
                stats["query_errors"] += 1
                stats["first_error"] = stats["first_error"] or f"{qid}: {obj.get('error')}"
                with lock:
                    if qid in remaining:
                        del remaining[qid]
                        finished += 1
                        sem.release()
                if qid is None:
                    raise RuntimeError(f"KataGo 回報錯誤：{obj}")
                continue
            if "warning" in obj:
                w = str(obj.get("warning"))[:120]
                stats["warnings"][w] = stats["warnings"].get(w, 0) + 1
                continue
            if obj.get("isDuringSearch"):
                continue
            on_result(qid, int(obj.get("turnNumber", -1)), obj)
            stats["responses"] += 1
            with lock:
                if qid in remaining:
                    remaining[qid] -= 1
                    if remaining[qid] <= 0:
                        del remaining[qid]
                        finished += 1
                        sem.release()
        th.join()
        if sent["error"] is not None:
            raise RuntimeError(f"送查詢失敗：{sent['error']}。stderr：\n{self.stderr_tail()}")
        stats["seconds"] = time.time() - t0
        return stats

    def close(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        try:
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()
        self._err.close()


def pick_policy(obj: dict, field: str):
    if field == "human" or (field == "auto" and "humanPolicy" in obj):
        return obj.get("humanPolicy")
    return obj.get("policy")


def compute_chunk(engine: Engine, d: dict, games: np.ndarray, profiles: list, k: int, min_ply: int,
                  seed: int, rules: str, symmetries: int, field: str, max_inflight: int) -> tuple[dict, dict]:
    """一塊盤的特徵。回傳 (陣列, 統計)。"""
    G, P = len(games), len(profiles)
    plies_list, moves_list = [], []
    for g in games:
        mv = game_moves(d, int(g))
        rng = np.random.default_rng(seed * 1_000_003 + int(g))
        plies_list.append(pick_plies(mv, int(d["tcolor"][g]), k, min_ply, rng))
        moves_list.append(mv)
    K = max([len(p) for p in plies_list] + [1])
    plies = np.full((G, K), -1, np.int32)
    for i, pl in enumerate(plies_list):
        plies[i, :len(pl)] = pl
    logp = np.full((G, K, P), np.nan, np.float32)
    top1 = np.zeros((G, K, P), np.bool_)
    ent = np.full((G, K, P), np.nan, np.float32)
    pos_of = [{int(t): j for j, t in enumerate(pl)} for pl in plies_list]
    missing_policy = {"n": 0}

    def jobs():
        for i, g in enumerate(games):
            if len(plies_list[i]) == 0:
                continue
            for pi, prof in enumerate(profiles):
                q = make_query(f"{i}|{pi}", moves_list[i], plies_list[i], prof, komi_for(d["hd"][g]),
                               rules, symmetries)
                yield q, len(plies_list[i])

    def on_result(qid, turn, obj):
        i, pi = (int(x) for x in qid.split("|"))
        j = pos_of[i].get(turn)
        if j is None:
            return
        pol = pick_policy(obj, field)
        if pol is None:
            missing_policy["n"] += 1
            return
        move_idx = int(moves_list[i][turn] % STRIDE)
        lp, t1, e = policy_stats(pol, move_idx)
        logp[i, j, pi], top1[i, j, pi], ent[i, j, pi] = lp, t1, e

    st = engine.run(jobs(), on_result, max_inflight=max_inflight)
    st["missing_policy"] = missing_policy["n"]
    st["evals"] = int(sum(len(p) for p in plies_list) * P)
    return {"games": games.astype(np.int64), "plies": plies, "logp": logp, "top1": top1, "ent": ent}, st


def load_features(out_dir: Path) -> dict:
    """把所有分塊接起來。"""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    parts = sorted(out_dir.glob("chunk_*.npz"))
    if not parts:
        raise SystemExit(f"{out_dir} 裡沒有任何 chunk_*.npz")
    zs = [dict(np.load(p)) for p in parts]
    K = max(z["plies"].shape[1] for z in zs)

    def pad(a, fill):
        if a.shape[1] == K:
            return a
        w = [(0, 0), (0, K - a.shape[1])] + [(0, 0)] * (a.ndim - 2)
        return np.pad(a, w, constant_values=fill)

    out = {"games": np.concatenate([z["games"] for z in zs]),
           "plies": np.concatenate([pad(z["plies"], -1) for z in zs]),
           "logp": np.concatenate([pad(z["logp"], np.nan) for z in zs]),
           "top1": np.concatenate([pad(z["top1"], False) for z in zs]),
           "ent": np.concatenate([pad(z["ent"], np.nan) for z in zs]),
           "profiles": meta["profiles"], "meta": meta}
    order = np.argsort(out["games"], kind="stable")
    for key in ("games", "plies", "logp", "top1", "ent"):
        out[key] = out[key][order]
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="KataGo 人類棋風模型的特徵（實際那一手在各棋力下的機率）")
    ap.add_argument("--data", required=True, type=Path, help="packed 資料夾")
    ap.add_argument("--katago", required=True, help="katago 執行檔（或 katago_setup 產生的 katago.sh）")
    ap.add_argument("--model", required=True, type=Path, help="b18c384nbt-humanv0.bin.gz")
    ap.add_argument("--human-model", type=Path, default=None,
                    help="另外指定 -human-model（預設不指定：人類模型直接當主模型，省一半運算）")
    ap.add_argument("--policy-field", choices=["auto", "human", "policy"], default="auto",
                    help="讀哪個欄位：auto = 有 humanPolicy 用它，否則用 policy")
    ap.add_argument("--out", type=Path, default=None, help="特徵輸出資料夾（--check 時可不給）")
    ap.add_argument("--split", default="all", help="val、train-sample、all")
    ap.add_argument("--ckpt", type=Path, default=None, help="（val / train-sample）照這個 checkpoint 的驗證集切法")
    ap.add_argument("--n-sample", type=int, default=20000, help="train-sample 抽幾盤")
    ap.add_argument("--keep-handicap-games", action="store_true", help="也算讓子棋（HD≥2）；預設拿掉")
    ap.add_argument("--limit", type=int, default=0, help="只算前幾盤（試跑用）")
    ap.add_argument("--profiles", default="pilot16",
                    help=f"profile 組合名稱（{', '.join(PROFILE_SETS)}）或逗號分隔的清單")
    ap.add_argument("--k", type=int, default=24, help="每盤取幾手；0 = 目標玩家的每一手")
    ap.add_argument("--min-ply", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rules", default="chinese")
    ap.add_argument("--symmetries", type=int, default=1, help="rootNumSymmetriesToSample（1、2 或 8）")
    ap.add_argument("--threads", type=int, default=64, help="numAnalysisThreads")
    ap.add_argument("--batch", type=int, default=64, help="nnMaxBatchSize")
    ap.add_argument("--max-inflight", type=int, default=512, help="同時送出、還沒收完的查詢數上限")
    ap.add_argument("--chunk", type=int, default=500, help="每幾盤存一次")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/katago_work"),
                    help="設定檔與 KataGo log 放這裡")
    ap.add_argument("--check", action="store_true",
                    help="自我檢查：幾盤棋、rank_20k 與 rank_9d，確認座標、profile 有作用、速度")
    return ap.parse_args(argv)


def resolve_profiles(spec: str) -> list:
    if spec in PROFILE_SETS:
        return list(PROFILE_SETS[spec])
    profs = [s.strip() for s in spec.split(",") if s.strip()]
    if not profs:
        raise SystemExit("--profiles 是空的")
    return profs


def run_check(a, d) -> int:
    """座標對不對、profile 有沒有作用、一秒幾個局面。印出結論。"""
    games = np.arange(min(a.limit or 4, len(d["labels"])))
    games = games[d["hd"][games] < 2]
    profiles = PROFILE_SETS["check2"]
    cfg = write_config(a.work_dir / "analysis.cfg", a.threads, a.batch, a.work_dir / "logs")
    eng = Engine(a.katago, cfg, a.model, a.human_model, a.work_dir / "katago_stderr.log")
    try:
        feats, st = compute_chunk(eng, d, games, profiles, a.k, a.min_ply, a.seed, a.rules,
                                  a.symmetries, a.policy_field, a.max_inflight)
    finally:
        eng.close()
    lp, t1 = feats["logp"], feats["top1"]
    ok = ~np.isnan(lp[..., 0])
    p_mean = np.exp(np.nanmean(lp, axis=(0, 1)))
    print(f"盤數 {len(games)}、每盤最多 {lp.shape[1]} 手、{st['evals']} 次查詢、{st['seconds']:.1f} 秒"
          f"（{st['evals'] / max(st['seconds'], 1e-9):.0f} 個局面/秒）")
    print(f"回應 {st['responses']}、查詢錯誤 {st['query_errors']}（{st['first_error']}）、"
          f"沒有 policy 欄位 {st['missing_policy']}")
    if st["warnings"]:
        print("KataGo 的警告：", st["warnings"])
    for pi, prof in enumerate(profiles):
        print(f"  {prof:<9} 實際那一手：平均 log 機率 {np.nanmean(lp[..., pi]):+.3f}（幾何平均機率 {p_mean[pi]:.3f}）、"
              f"是第一選擇 {t1[..., pi][ok].mean():.1%}")
    diff = np.nanmean(np.abs(lp[..., 0] - lp[..., 1]))
    good_coord = np.nanmean(lp) > np.log(0.05)
    print(f"兩個 profile 的 log 機率平均差 {diff:.3f}")
    print("判斷：" + ("座標正確（實際那一手的機率遠高於亂猜的 1/361）" if good_coord else
                    "✗ 實際那一手的機率太低，座標或手數可能對錯了") + "；"
          + ("profile 有作用" if diff > 0.02 else
             "✗ 兩個 profile 幾乎一樣：profile 可能沒套用（試試 --human-model 指定同一個模型）"))
    return 0 if (good_coord and diff > 0.02 and st["query_errors"] == 0) else 1


def main(argv=None):
    a = parse_args(argv)
    d = load_packed(a.data)
    if a.check:
        sys.exit(run_check(a, d))
    if a.out is None:
        raise SystemExit("要給 --out")
    profiles = resolve_profiles(a.profiles)
    games, info = select_games(d, a.split, a.ckpt, a.n_sample, a.seed, a.keep_handicap_games, a.limit)
    meta = {"feature_version": FEATURE_VERSION, "profiles": profiles, "k": a.k, "min_ply": a.min_ply,
            "seed": a.seed, "rules": a.rules, "symmetries": a.symmetries, "data": str(a.data),
            "model": a.model.name, "human_model": a.human_model.name if a.human_model else None,
            "policy_field": a.policy_field, "n_games": int(len(games)), "chunk": a.chunk, **info}
    a.out.mkdir(parents=True, exist_ok=True)
    mp = a.out / "meta.json"
    if mp.exists():
        old = json.loads(mp.read_text(encoding="utf-8"))
        keys = ["feature_version", "profiles", "k", "min_ply", "seed", "rules", "symmetries", "n_games", "chunk",
                "split", "model"]
        diff = [x for x in keys if old.get(x) != meta.get(x)]
        if diff:
            raise SystemExit(f"{a.out} 裡已有不同設定的特徵（{diff}）：換一個 --out，或把舊資料夾改名")
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    chunks = [games[i: i + a.chunk] for i in range(0, len(games), a.chunk)]
    todo = [ci for ci in range(len(chunks)) if not (a.out / f"chunk_{ci:05d}.npz").exists()]
    print(f"{len(games)} 盤（{info}）| profile {len(profiles)} 個 | k={a.k or '全部'} | "
          f"{len(chunks)} 塊、還要算 {len(todo)} 塊")
    if not todo:
        print("全部算過了")
        return
    cfg = write_config(a.work_dir / "analysis.cfg", a.threads, a.batch, a.work_dir / "logs")
    eng = Engine(a.katago, cfg, a.model, a.human_model, a.work_dir / "katago_stderr.log")
    t_all, n_eval = time.time(), 0
    try:
        for c_i, ci in enumerate(todo):
            feats, st = compute_chunk(eng, d, chunks[ci], profiles, a.k, a.min_ply, a.seed, a.rules,
                                      a.symmetries, a.policy_field, a.max_inflight)
            if st["missing_policy"]:
                raise SystemExit(f"KataGo 的回應裡沒有 policy（{st['missing_policy']} 個）：檢查 --policy-field")
            bad = int(np.isnan(feats["logp"][..., 0]).all(1).sum())
            tmp = a.out / f"chunk_{ci:05d}.tmp.npz"
            np.savez(tmp, **feats)
            os.replace(tmp, a.out / f"chunk_{ci:05d}.npz")
            n_eval += st["evals"]
            el = time.time() - t_all
            left = (len(todo) - c_i - 1) * el / (c_i + 1)
            print(f"  塊 {ci + 1}/{len(chunks)}：{len(chunks[ci])} 盤、{st['evals'] / max(st['seconds'], 1e-9):.0f} 局面/秒"
                  f"、查詢錯誤 {st['query_errors']}、整盤沒結果 {bad} | 已 {el / 60:.1f} 分、預估還要 {left / 60:.1f} 分",
                  flush=True)
            if st["query_errors"]:
                print(f"    第一個錯誤：{st['first_error']}")
    finally:
        eng.close()
    print(f"完成：{n_eval} 次查詢、{(time.time() - t_all) / 60:.1f} 分鐘 -> {a.out}")


if __name__ == "__main__":
    main()

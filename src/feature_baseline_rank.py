"""競賽二的保底方案：手工特徵 + 梯度提升樹。只用 CPU，約 10 分鐘。

為什麼需要它
------------
在真實資料上實測，每一手棋的棋力訊號非常微弱（單一特徵和等級的相關係數只有 0.1~0.2）。
CNN 在小規模訓練下會卡在均勻分布學不起來，要到 A100 規模才看得出能不能學。
這個方案不依賴 GPU，確定能產出一份 submission，也給 CNN 一條必須贏過的參考線。

實測（同一套驗證方式）：單盤 0.230、模擬測試題 0.332，亂猜 0.166。

特徵（每盤 37 維，只看目標玩家的手）
------------------------------------
* 手數
* 開局（前 50 手）/ 中盤（50~150）/ 後盤（150 之後）三個階段各自的：
  - 落點離邊線距離的分布（第 1~5 線、第 6 線以內）
  - 與前一手的曼哈頓距離分布（1、2、3、4~5、6~9、10 以上）
  距離分布捕捉「跟著對手下」vs「脫先」，實測是和等級相關最強的訊號。

用法
----
  # 訓練 + 驗證（可重入：資料與參數沒變就直接讀存好的模型）
  python -m src.feature_baseline_rank --data packed/train --out models/gbdt_r01

  # 產生 submission（測試題先用 sgf_to_packed 打包）
  python -m src.feature_baseline_rank --data packed/train --out models/gbdt_r01 \\
      --predict packed/test_public packed/test_private \\
      --submission predictions/submission_task2_rank__gbdt_r01.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import time
from pathlib import Path

import numpy as np

from src.go_board import STRIDE
from src.packed_dataset import split_by_player_stratified
from src.rank_metric import (LEVEL_ORDER, bayes_decision, random_baseline,
                             simulate_question_score, strength_score)
from src.step_cache import fingerprint, read_stamp

FEATURE_VERSION = 1

_R, _C = np.divmod(np.arange(361), 19)
EDGE = np.minimum(np.minimum(_R, 18 - _R), np.minimum(_C, 18 - _C))
PHASES = ((0, 50), (50, 150), (150, 10_000))
DIST_BINS = [2, 3, 4, 6, 10]


def game_features(moves: np.ndarray, target_color: int) -> list[float]:
    m = moves.astype(np.int32)
    col = m // STRIDE + 1
    xy = m % STRIDE
    mine = np.nonzero(col == target_color)[0] if target_color > 0 else np.arange(len(m))
    mine = mine[mine > 0]
    ok = (xy[mine] < 361) & (xy[mine - 1] < 361)   # 略過 pass（官方資料沒有，但保險）
    mine = mine[ok]
    e = np.minimum(EDGE[xy[mine]], 5)
    r1, c1 = np.divmod(xy[mine], 19)
    r0, c0 = np.divmod(xy[mine - 1], 19)
    db = np.digitize(np.abs(r1 - r0) + np.abs(c1 - c0), DIST_BINS)
    out = [float(len(m))]
    for lo, hi in PHASES:
        s = (mine >= lo) & (mine < hi)
        n = max(int(s.sum()), 1)
        out += (np.bincount(e[s], minlength=6) / n).tolist()
        out += (np.bincount(db[s], minlength=6) / n).tolist()
    return out


class Packed:
    """只讀特徵需要的欄位，比 PackedGoGames 輕。"""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.moves = np.load(self.root / "moves.npy", mmap_mode="r")
        self.offsets = np.load(self.root / "offsets.npy")
        self.labels = np.load(self.root / "labels.npy").astype(np.int64)
        self.tcolor = np.load(self.root / "target_color.npy")
        self.set_id = np.load(self.root / "set_id.npy")
        sk = self.root / "set_keys.json"
        self.set_keys = json.loads(sk.read_text(encoding="utf-8")) if sk.exists() else []

    def features(self, idx) -> np.ndarray:
        return np.array([game_features(np.asarray(self.moves[self.offsets[g]:self.offsets[g + 1]]),
                                       int(self.tcolor[g])) for g in idx], dtype=np.float32)


def train(a) -> tuple:
    from sklearn.ensemble import HistGradientBoostingClassifier

    data = Packed(a.data)
    stamp = read_stamp(a.data) or {}
    fp = fingerprint(version=FEATURE_VERSION, data=stamp.get("fingerprint"),
                     n=a.train_games, iters=a.iters, lr=a.lr, seed=a.seed,
                     vppr=a.val_players_per_rank, vgpp=a.val_games_per_player)
    model_path = a.out / "model.pkl"
    report_path = a.out / "report.json"
    if model_path.exists() and report_path.exists() and not a.force:
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        if rep.get("fingerprint") == fp:
            print(f"用已訓練好的模型 {model_path}（要重訓請加 --force）")
            print(f"  驗證：單盤 {rep['score_game_bayes']:.4f}  模擬測試題 {rep['score_question']:.4f}")
            with model_path.open("rb") as fh:
                return pickle.load(fh), rep

    rng = np.random.default_rng(a.seed)
    tr, va = split_by_player_stratified(data.set_id, data.labels,
                                        a.val_players_per_rank, a.val_games_per_player, seed=a.seed)
    tr_s = rng.choice(tr, min(a.train_games, len(tr)), replace=False)
    t0 = time.time()
    Xtr, ytr = data.features(tr_s), data.labels[tr_s]
    Xva, yva = data.features(va), data.labels[va]
    print(f"特徵 {Xtr.shape[1]} 維 | 訓練 {len(tr_s):,} 盤 / 驗證 {len(va):,} 盤（{time.time() - t0:.0f}s）")

    t0 = time.time()
    clf = HistGradientBoostingClassifier(max_iter=a.iters, learning_rate=a.lr,
                                         early_stopping=True, random_state=a.seed)
    clf.fit(Xtr, ytr)
    print(f"訓練完成（{time.time() - t0:.0f}s，{clf.n_iter_} 輪）")

    P = np.clip(clf.predict_proba(Xva), 1e-9, 1.0)
    sq, nq = simulate_question_score(np.log(P), data.set_id[va], yva, per_player=20)
    rep = {
        "fingerprint": fp,
        "score_game_argmax": strength_score(yva, P.argmax(1)),
        "score_game_bayes": strength_score(yva, bayes_decision(P)),
        "score_question": sq, "n_questions": nq,
        "random_baseline": random_baseline(),
        "train_games": int(len(tr_s)), "val_games": int(len(va)),
    }
    print(f"驗證：亂猜 {rep['random_baseline']:.4f} | 單盤 {rep['score_game_bayes']:.4f} "
          f"| 模擬測試題 {sq:.4f}（{nq} 題）")
    a.out.mkdir(parents=True, exist_ok=True)
    tmp = model_path.with_name(model_path.name + ".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(clf, fh)
    tmp.replace(model_path)
    report_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return clf, rep


def predict(clf, test_dirs: list[Path], submission: Path) -> None:
    rows = []
    for d in test_dirs:
        data = Packed(d)
        if not (data.set_id >= 0).any():
            raise SystemExit(f"{d} 沒有題號（set_id），請確認是用 sgf_to_packed 打包的測試題目檔")
        P = np.clip(clf.predict_proba(data.features(range(len(data.labels)))), 1e-9, 1.0)
        lp = np.log(P)
        for sid in np.unique(data.set_id):
            g = np.nonzero(data.set_id == sid)[0]
            m = lp[g].mean(axis=0)
            p = np.exp(m - m.max())
            p /= p.sum()
            qid = data.set_keys[sid] if sid < len(data.set_keys) else str(sid)
            rows.append((qid, LEVEL_ORDER[int(bayes_decision(p[None])[0])]))
        print(f"{d.name}: {len(np.unique(data.set_id))} 題")
    submission.parent.mkdir(parents=True, exist_ok=True)
    with submission.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["question_id", "pred_rank"])
        w.writerows(rows)
    print(f"submission -> {submission}（{len(rows)} 列）")
    if len(rows) != 800:
        print("  注意：官方要求 public + private 合併共 800 列，目前不是 800")


def main(argv=None):
    ap = argparse.ArgumentParser(description="競賽二保底方案：手工特徵 + 梯度提升樹（CPU）")
    ap.add_argument("--data", required=True, type=Path, help="packed 訓練資料")
    ap.add_argument("--out", required=True, type=Path, help="模型與報告的輸出目錄")
    ap.add_argument("--train-games", type=int, default=150_000)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--val-players-per-rank", type=int, default=20)
    ap.add_argument("--val-games-per-player", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--predict", nargs="*", type=Path, default=[], help="packed 測試題目錄（可多個）")
    ap.add_argument("--submission", type=Path, default=None)
    a = ap.parse_args(argv)

    clf, _ = train(a)
    if a.predict:
        if a.submission is None:
            raise SystemExit("--predict 需要搭配 --submission")
        predict(clf, a.predict, a.submission)


if __name__ == "__main__":
    main()

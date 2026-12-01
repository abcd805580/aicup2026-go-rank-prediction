"""棋譜重疊檢查（v2026-11-09，只用 CPU、不訓練）：測試題的棋譜，有沒有同一盤棋出現在訓練集裡？

為什麼要查：競賽一的說明特別寫了「查詢棋譜與候選棋譜……兩者互斥（不會同一盤棋兩邊都出現）」，
表示官方的原始資料裡**同一盤棋可能分別記在對局雙方名下**；競賽二的說明沒有提到這件事。
如果測試題的某一盤也以「對手的名義」出現在訓練集，那盤在訓練集裡就帶著對手的等級標籤；
以「同一方」出現，就是同一位玩家的同一盤。兩種情況都和目前模型「只看落子」的假設不同，
要先知道有多少，再決定怎麼處理（以及要不要先問主辦單位）。

已在本機查過（2026-11-09）：競賽二 Public＋Private 1 萬盤、競賽一題目與候選 9 萬盤，
彼此之間**沒有任何一盤**手順相同。這支只剩「測試題 vs 訓練集」要在 Colab 查（訓練集只在 Drive）。

做法：每一盤用整串手順（packed 的 moves，絕對顏色編碼，從哪一方記錄都一樣）加讓子數算 8 位元組雜湊；
手數少於 --min-len 的盤不比（開局就結束的短棋，不同對局也可能一模一樣）。
  1. 訓練集內部：同一盤出現幾次、是不是雙方各記一次（執色不同）、兩邊的等級差多少
  2. 驗證玩家（和 train_rank 同一套切法）：他們的棋有多少也以別人的名義留在其他玩家那邊
  3. 每份測試題：每盤有沒有在訓練集找到、是同一方還是對手那一方、對到的等級

  python -m src.game_overlap --train /content/data/train \\
      --tests /content/data/test_public /content/data/test_private --out .../overlap
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.rank_metric import LEVEL_ORDER


def game_hashes(moves: np.ndarray, offsets: np.ndarray, hd: np.ndarray | None = None) -> np.ndarray:
    """每一盤整串手順（加讓子數）的 64 位元雜湊（uint64）。"""
    buf = np.ascontiguousarray(moves.astype(np.int16))
    out = np.empty(len(offsets) - 1, dtype=np.uint64)
    for i in range(len(out)):
        a, b = int(offsets[i]), int(offsets[i + 1])
        h = hashlib.blake2b(buf[a:b].tobytes(), digest_size=8)
        if hd is not None:
            h.update(int(hd[i]).to_bytes(1, "little", signed=True))
        out[i] = int.from_bytes(h.digest(), "little")
    return out


def load_packed(d: Path) -> dict:
    z = {k: np.load(d / f"{k}.npy") for k in ("moves", "offsets", "labels", "target_color")}
    n = len(z["labels"])
    z["set_id"] = np.load(d / "set_id.npy") if (d / "set_id.npy").exists() else np.full(n, -1)
    hd = np.load(d / "hd.npy") if (d / "hd.npy").exists() else None
    z["hash"] = game_hashes(z["moves"], z["offsets"], hd)
    z["length"] = np.diff(z["offsets"]).astype(np.int64)
    sk = d / "set_keys.json"
    z["set_keys"] = json.loads(sk.read_text(encoding="utf-8")) if sk.exists() else []
    return z


def index_by_hash(h: np.ndarray, length: np.ndarray, min_len: int) -> dict:
    idx: dict = {}
    for i, (v, n) in enumerate(zip(h.tolist(), length.tolist())):
        if n >= min_len:
            idx.setdefault(v, []).append(i)
    return idx


def within_train(tr: dict, tr_idx: dict) -> dict:
    groups = [g for g in tr_idx.values() if len(g) > 1]
    sizes = Counter(len(g) for g in groups)
    mirror = same = same_player = 0
    ldiff = Counter()
    for g in groups:
        a, b = g[0], g[1]
        if tr["target_color"][a] != tr["target_color"][b]:
            mirror += 1
            ldiff[int(abs(int(tr["labels"][a]) - int(tr["labels"][b])))] += 1
        else:
            same += 1
            same_player += int(tr["set_id"][a] == tr["set_id"][b])
    return {"games": int(len(tr["hash"])), "compared": int(sum(len(g) for g in tr_idx.values())),
            "dup_groups": len(groups), "games_in_dup_groups": int(sum(len(g) for g in groups)),
            "group_sizes": {str(k): v for k, v in sorted(sizes.items())},
            "mirror_pairs": mirror, "same_side_pairs": same, "same_side_same_player": same_player,
            "mirror_label_absdiff": {str(k): v for k, v in sorted(ldiff.items())}}


def match_games(tr_idx: dict, tr: dict, h: np.ndarray, tcolor: np.ndarray, length: np.ndarray,
                min_len: int, exclude: np.ndarray | None = None) -> list:
    """每一盤：在訓練集找到的 (訓練盤索引, 是不是對手那一方, 訓練標籤)；找不到（或太短不比）是 None。"""
    out = []
    for v, c, n in zip(h.tolist(), tcolor.tolist(), length.tolist()):
        hits = [] if n < min_len else [i for i in tr_idx.get(v, []) if exclude is None or not exclude[i]]
        if not hits:
            out.append(None)
            continue
        # 同一盤可能對到不只一筆：優先回報對手那一方（標籤是別人），再回報同一方
        hits.sort(key=lambda i: int(tr["target_color"][i]) == int(c))
        i = hits[0]
        out.append((i, int(tr["target_color"][i]) != int(c), int(tr["labels"][i])))
    return out


def summarize(matches: list, length: np.ndarray, min_len: int) -> dict:
    n = len(matches)
    hit = [m for m in matches if m is not None]
    mir = [m for m in hit if m[1]]
    return {"games": n, "compared": int((length >= min_len).sum()),
            "found": len(hit), "found_frac": round(len(hit) / max(1, n), 4),
            "as_opponent": len(mir), "same_side": len(hit) - len(mir),
            "labels_as_opponent": {LEVEL_ORDER[k]: v for k, v in sorted(Counter(m[2] for m in mir).items()) if k >= 0},
            "labels_same_side": {LEVEL_ORDER[k]: v for k, v in sorted(Counter(m[2] for m in hit if not m[1]).items())
                                 if k >= 0}}


def _arrays(matches: list) -> dict:
    return {"train_idx": np.array([m[0] if m else -1 for m in matches], dtype=np.int64),
            "as_opponent": np.array([bool(m and m[1]) for m in matches]),
            "label": np.array([m[2] if m else -1 for m in matches], dtype=np.int8)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="測試題的棋譜有沒有出現在訓練集（同一盤棋）")
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--tests", type=Path, nargs="*", default=[])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-len", type=int, default=20, help="手數少於這個的盤不比（短棋可能巧合相同）")
    ap.add_argument("--val-players-per-rank", type=int, default=20)
    ap.add_argument("--val-games-per-player", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    tr = load_packed(a.train)
    tr_idx = index_by_hash(tr["hash"], tr["length"], a.min_len)
    rep = {"min_len": a.min_len, "train": within_train(tr, tr_idx)}
    t = rep["train"]
    print(f"訓練集 {t['games']} 盤（{t['compared']} 盤 ≥ {a.min_len} 手拿來比）：同一盤出現不只一次的有 "
          f"{t['dup_groups']} 組（{t['games_in_dup_groups']} 盤）；雙方各記一次 {t['mirror_pairs']} 組、"
          f"同一方重複 {t['same_side_pairs']} 組（其中同一位玩家 {t['same_side_same_player']}）")
    if t["mirror_pairs"]:
        print(f"  雙方各記一次時，兩人的等級差：{t['mirror_label_absdiff']}")

    # 驗證玩家的棋，有沒有以別人的名義留在其他玩家那邊（拿來在本機評估這個訊號值多少）
    from src.packed_dataset import split_by_player_stratified
    _, va = split_by_player_stratified(tr["set_id"], tr["labels"], a.val_players_per_rank, a.val_games_per_player,
                                       seed=a.seed)
    vplayers = np.unique(tr["set_id"][va])
    in_val = np.isin(tr["set_id"], vplayers)
    mv = match_games(tr_idx, tr, tr["hash"][va], tr["target_color"][va], tr["length"][va], a.min_len, exclude=in_val)
    rep["val"] = summarize(mv, tr["length"][va], a.min_len)
    rep["val"]["players"] = int(len(vplayers))
    s = rep["val"]
    print(f"驗證玩家 {s['players']} 位 / {s['games']} 盤：在其他玩家那邊找到 {s['found']} 盤（{s['found_frac']:.1%}；"
          f"對手名義 {s['as_opponent']}、同一方 {s['same_side']}）")
    if s["as_opponent"]:
        diffs = Counter(int(m[2]) - int(tr["labels"][g]) for m, g in zip(mv, va) if m is not None and m[1])
        rep["val"]["opponent_minus_player"] = {str(k): v for k, v in sorted(diffs.items())}
        print(f"  對到對手名義時，對手等級減驗證玩家等級：{rep['val']['opponent_minus_player']}")
    np.savez_compressed(a.out / "val_matches.npz", games=va, **_arrays(mv))

    for d in a.tests:
        te = load_packed(d)
        mt = match_games(tr_idx, tr, te["hash"], te["target_color"], te["length"], a.min_len)
        s = summarize(mt, te["length"], a.min_len)
        sid = te["set_id"]
        qhit = Counter(int(sid[i]) for i, m in enumerate(mt) if m is not None)
        s["questions"] = int(len(np.unique(sid)))
        s["questions_with_any"] = len(qhit)
        s["questions_hit_counts"] = {str(k): v for k, v in sorted(Counter(qhit.values()).items())}
        rep[d.name] = s
        print(f"{d.name}：{s['games']} 盤裡在訓練集找到 {s['found']} 盤（{s['found_frac']:.1%}；對手名義 "
              f"{s['as_opponent']}、同一方 {s['same_side']}）；{s['questions']} 題裡有 {s['questions_with_any']} 題至少一盤")
        np.savez_compressed(a.out / f"{d.name}_matches.npz", set_id=sid, set_keys=np.array(te["set_keys"]),
                            **_arrays(mt))
    (a.out / "overlap_summary.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已寫入 {a.out / 'overlap_summary.json'}")
    return rep


if __name__ == "__main__":
    main()

"""兩個（或更多）meta_tied 設定的機率合併（v2026-11-09 正式化；11/09 12:47 上傳的就是這一份）。

每個成員 = 一份 meta_tied_choice.json（權重、β、標準化用的 std）＋ 它要套的那個模型的特徵檔。
每題先各自算出 10 個等級的 log 機率（log-softmax），再照 --weights 加權平均，最後貝氏決策。

11/09 交的「各半合併版」：
  成員 1 = B'（v2026-11-06b，r06 特徵，meta/r06 的 meta_tied_choice.json）
  成員 2 = r10+H（v2026-11-08，第 14 節保留玩家學的權重套到 r10 特徵，meta/r10 的 meta_tied_choice.json）
  驗證玩家 198 位 / 15,760 題：B' 0.6800、r10+H 0.6856、各半 0.6856（比 B' +0.0056 ± 0.0044）

  python -m src.meta_blend \\
      --member .../meta/r06/meta_tied_choice.json r06_val r06_pub r06_priv \\
      --member .../meta/r10/meta_tied_choice.json r10_val r10_pub r10_priv \\
      --weights 0.5 0.5 --submission .../predictions/xxx.csv

每個 --member 依序是：choice json、驗證特徵（只用來印分數，可以給 - 跳過）、public 測試特徵、private 測試特徵。

v2026-11-10c：--baseline-members N = 和「前 N 個成員的合併」（目前交的那一份）配對比較；
進步沒超過 --min-gain（預設 0.005）就不寫 submission（--write-anyway 例外）。第 19 節加 r11 時用。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.meta_tied import channels, per_player_se, predict, question_tensor, same_games, score
from src.rank_metric import LEVEL_ORDER, bayes_decision, make_questions


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def member_logits(choice: dict, z, qs) -> np.ndarray:
    """一個成員在一批題目上的 log 機率（題, 10）。"""
    F, cn = channels(z)
    if list(cn) != list(choice["channels"]):
        raise SystemExit("choice json 的證據種類和現在的程式不同")
    F = F / np.asarray(choice["std"])
    b = choice["best"]
    use = [cn.index(k) for k in b["weights"]]
    w = np.array(list(b["weights"].values()))
    n = np.array([len(q) for q in qs], float)
    return log_softmax(predict(question_tensor(F, qs), n, use, w, b["beta"]))


def blend(logits: list, weights) -> np.ndarray:
    w = np.asarray(weights, float)
    return sum(wi * L for wi, L in zip(w / w.sum(), logits))


def test_questions(z):
    sid = z["player"]
    keys = [str(k) for k in z["set_keys"]]
    uq = np.unique(sid)
    return [np.nonzero(sid == q)[0] for q in uq], [keys[int(q)] for q in uq]


def main(argv=None):
    ap = argparse.ArgumentParser(description="多個 meta_tied 設定的 log 機率加權合併")
    ap.add_argument("--member", nargs=4, action="append", required=True,
                    metavar=("CHOICE_JSON", "VAL_FEATS", "PUB_FEATS", "PRIV_FEATS"))
    ap.add_argument("--weights", type=float, nargs="*", default=None, help="預設各成員一樣")
    ap.add_argument("--submission", type=Path, default=None)
    ap.add_argument("--baseline-members", type=int, default=0,
                    help="和前 N 個成員的合併比（N ≥ 1）；沒超過 --min-gain 就不寫 submission")
    ap.add_argument("--min-gain", type=float, default=0.005)
    ap.add_argument("--write-anyway", action="store_true")
    a = ap.parse_args(argv)
    m = len(a.member)
    wts = a.weights or [1.0] * m
    if len(wts) != m:
        raise SystemExit(f"--weights 要有 {m} 個")
    choices = [json.loads(Path(c).read_text(encoding="utf-8")) for c, *_ in a.member]
    if a.baseline_members and not 1 <= a.baseline_members < m:
        raise SystemExit(f"--baseline-members 要在 1～{m - 1} 之間")
    worth = True

    # 驗證玩家上的分數（每個成員、合併）：題目和 meta_tied 的 --eval 一樣
    vals = [v for _, v, _, _ in a.member]
    if all(v != "-" for v in vals):
        zv = [np.load(v) for v in vals]
        for z in zv[1:]:
            same_games(zv[0], z, "--member 的驗證特徵")
        ye, pe = zv[0]["y"].astype(int), zv[0]["player"]
        qe, labe, pqe = make_questions(pe, ye, 80, "test", seed=int(zv[0]["seed"]) + 1009)
        Ls = [member_logits(c, z, qe) for c, z in zip(choices, zv)]
        s0 = score(Ls[0], labe)
        for i, L in enumerate(Ls):
            print(f"成員 {i + 1}（{Path(a.member[i][0]).parent.name}）：{score(L, labe).mean():.4f}")
        sb = score(blend(Ls, wts), labe)
        print(f"合併（權重 {wts}）：{sb.mean():.4f}，比成員 1 {sb.mean() - s0.mean():+.4f} ± {per_player_se(sb - s0, pqe):.4f}"
              f"（{len(np.unique(pe))} 位驗證玩家 / {len(qe)} 題）")
        if a.baseline_members:
            nb = a.baseline_members
            sbase = score(blend(Ls[:nb], wts[:nb]), labe)
            gain = sb.mean() - sbase.mean()
            worth = gain > a.min_gain
            print(f"比前 {nb} 個成員的合併（{sbase.mean():.4f}，目前交的）{gain:+.4f} ± {per_player_se(sb - sbase, pqe):.4f} → "
                  + ("值得換" if worth else f"沒超過 {a.min_gain}，不建議換"))
    elif a.baseline_members:
        raise SystemExit("--baseline-members 要給驗證特徵（不能是 -）")

    if a.submission is None:
        return
    if not worth and not a.write_anyway:
        print("沒有產生 submission；目前交的維持不變")
        return
    rows = []
    for col, split in ((2, "public"), (3, "private")):
        zs = [np.load(mem[col]) for mem in a.member]
        for z in zs[1:]:
            if not (np.array_equal(zs[0]["player"], z["player"]) and np.array_equal(zs[0]["set_keys"], z["set_keys"])):
                raise SystemExit(f"{split}：各成員的測試特徵不是同一批題目")
        qs, keys = test_questions(zs[0])
        L = blend([member_logits(c, z, qs) for c, z in zip(choices, zs)], wts)
        p = np.exp(L - L.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        rows += [(k, LEVEL_ORDER[int(d)]) for k, d in zip(keys, bayes_decision(p))]
        print(f"{split}：{len(qs)} 題")
    a.submission.parent.mkdir(parents=True, exist_ok=True)
    with a.submission.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["question_id", "pred_rank"])
        wr.writerows(rows)
    print(f"寫入 {a.submission}（{len(rows)} 題）")


if __name__ == "__main__":
    main()

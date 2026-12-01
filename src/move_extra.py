"""v2026-11-18：從每一手的原始檔（move_features 存的 moves_<tag>_<side>__<模型>.npz）多算幾種每盤證據，只用 CPU、不用重算 GPU。

為什麼：現在每盤的證據是各手平均（likc、lp），每一手權重一樣。實驗 2 想知道「哪一種手比較能分辨棋力」值不值得分開加權：
  * likc_we0/1/2、lp_we0/1/2：依這一手的難度（各等級 policy 熵的平均，三等分；門檻在 --ref-tag 的雙方所有手上決定）分三組，
    每組是「這組的手的總和 ÷ 這盤總手數」——三組加起來剛好等於原本的 likc／lp 平均，所以權重都一樣時和原本相同。
  * likc_clip1、likc_clip2：每一手的 likc 先截在 ±1／±2 級再平均（少數怪手不要主導整盤）。
  * vote：每一手「哪個等級的 policy 最能解釋這一手」的機率 softmax(lik) 的平均（每一手最多貢獻 1 票）。
每一方 9 種 × 10 個等級 = 90 維，雙方 180 維；盤的順序和同一個 tag 的 feats_<tag>__<模型>.npz 相同。

  python -m src.move_extra --meta .../meta/k02_kata_b18_ft_ho80 --tags holdout val test_public test_private --ref-tag holdout
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.move_features import SIDES

K = 10
EXTRA = ("likc_we0", "likc_we1", "likc_we2", "lp_we0", "lp_we1", "lp_we2", "likc_clip1", "likc_clip2", "vote")


def extra_names() -> list[str]:
    return [f"{s[0]}_{c}_{k}" for s in SIDES for c in EXTRA for k in range(K)]


def move_difficulty(mv: dict) -> np.ndarray:
    """每一手的難度 = 各等級 policy 熵的平均。"""
    return mv["ent"].astype(np.float32).mean(1)


def thresholds(mvs: list) -> list[float]:
    d = np.concatenate([move_difficulty(mv) for mv in mvs])
    return [float(x) for x in np.quantile(d, [1 / 3, 2 / 3])]


def game_sums(V: np.ndarray, starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """每一手的值 (手, ...) → 每盤的總和 (盤, ...)；沒有手的盤是 0。"""
    out = np.zeros((len(starts),) + V.shape[1:], np.float64)
    nz = lengths > 0
    if nz.any():
        out[nz] = np.add.reduceat(V.astype(np.float64), starts[nz].astype(np.int64), axis=0)
    return out


def side_extra(mv: dict, thr: list[float]) -> np.ndarray:
    """一方 → (盤, 90)。"""
    starts, lengths = np.asarray(mv["starts"]), np.asarray(mv["lengths"])
    n = np.maximum(lengths, 1).astype(np.float64)[:, None]
    lik = mv["lik"].astype(np.float32)
    likc = lik - lik.mean(1, keepdims=True)
    lp = mv["lp"].astype(np.float32)
    grp = np.digitize(move_difficulty(mv), thr)                        # 0 簡單、1 中、2 難
    blocks = []
    for V in (likc, lp):
        for e in range(3):
            blocks.append(game_sums(V * (grp == e)[:, None], starts, lengths) / n)
    for c in (1.0, 2.0):
        blocks.append(game_sums(np.clip(likc, -c, c), starts, lengths) / n)
    p = np.exp(lik - lik.max(1, keepdims=True))
    blocks.append(game_sums(p / p.sum(1, keepdims=True), starts, lengths) / n)
    return np.concatenate(blocks, 1).astype(np.float32)


def load(path: Path) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def main(argv=None):
    ap = argparse.ArgumentParser(description="每一手原始檔 → 依難度分組、截斷、投票的每盤證據（只用 CPU）")
    ap.add_argument("--meta", required=True, type=Path, help="一個模型的 meta 資料夾（裡面有 moves_<tag>_<side>__<模型>.npz）")
    ap.add_argument("--name", default=None, help="模型名稱（預設 = 資料夾名稱）")
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--ref-tag", default=None, help="難度三等分的門檻在這個 tag 上決定（預設 = 第一個 tag）；各份要用同一組門檻")
    ap.add_argument("--out", type=Path, default=None, help="輸出資料夾（預設 = --meta）")
    a = ap.parse_args(argv)
    name = a.name or a.meta.name
    out = a.out or a.meta
    out.mkdir(parents=True, exist_ok=True)
    thr_path = out / f"extra_thresholds__{name}.json"
    if thr_path.exists():                       # 已經決定過門檻：沿用（各份要同一組）
        rec = json.loads(thr_path.read_text(encoding="utf-8"))
        ref = rec["ref_tag"]
        if a.ref_tag is not None and a.ref_tag != ref:
            raise SystemExit(f"{thr_path.name} 的門檻是在 {ref} 上決定的，這次要 {a.ref_tag}：同一個模型的各份要用同一組門檻")
        thr = rec["thresholds"]
    else:
        ref = a.ref_tag or a.tags[0]
        thr = thresholds([load(a.meta / f"moves_{ref}_{s}__{name}.npz") for s in SIDES])
        thr_path.write_text(json.dumps({"ref_tag": ref, "thresholds": thr}, ensure_ascii=False), encoding="utf-8")
    print(f"{name}：難度門檻（{ref} 雙方所有手的熵平均三等分）{thr[0]:.3f} / {thr[1]:.3f}")
    for tag in a.tags:
        mvs = {s: load(a.meta / f"moves_{tag}_{s}__{name}.npz") for s in SIDES}
        if not np.array_equal(mvs["target"]["games"], mvs["opponent"]["games"]):
            raise SystemExit(f"{tag}：雙方的盤不一樣")
        X = np.column_stack([side_extra(mvs[s], thr) for s in SIDES])
        f = out / f"extra_{tag}__{name}.npz"
        np.savez_compressed(f, X=X.astype(np.float16), names=np.array(extra_names()), games=mvs["target"]["games"],
                            thresholds=np.asarray(thr), ref_tag=ref)
        print(f"  {tag}：{X.shape[0]} 盤 × {X.shape[1]} 維 → {f.name}（{f.stat().st_size / 1e6:.1f} MB）")


if __name__ == "__main__":
    main()

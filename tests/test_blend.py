"""src.meta_blend 的測試：假的特徵檔 + 兩份 choice json。

  python3 tests/test_blend.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.meta_blend import blend, log_softmax, main as blend_main, member_logits, test_questions  # noqa: E402
from src.meta_tied import BASES, channels  # noqa: E402

ok = 0
fail: list[str] = []


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(f"{name} {extra}")
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra and not cond else ""))


NAMES = [f"{s}_{b}_{k}" for s in "to" for b in BASES for k in range(10)]


def fake_feats(path: Path, n_players: int, games: int, rng, keys=None):
    y = np.repeat(np.arange(n_players) % 10, games)
    X = rng.normal(size=(len(y), len(NAMES))).astype(np.float32)
    # 讓 t_lp 帶一點真實訊號：自己等級那一欄高一點
    for i, lab in enumerate(y):
        X[i, NAMES.index(f"t_lp_{lab}")] += 1.5
    player = np.repeat(np.arange(n_players), games)
    np.savez(path, X=X, names=np.array(NAMES), y=y, player=player, games=np.arange(len(y)), seed=np.int64(0),
             set_keys=np.array(keys if keys is not None else [f"q{i}" for i in range(n_players)]))


def choice(path: Path, weights: dict, beta=0.0):
    cn = [f"{s}_{b}" for s in "to" for b in BASES]
    path.write_text(json.dumps({"best": {"weights": weights, "beta": beta}, "std": [1.0] * len(cn), "channels": cn}),
                    encoding="utf-8")


rng = np.random.default_rng(0)
print("== log_softmax / blend ==")
x = rng.normal(size=(5, 10))
check("log_softmax 每列機率和為 1", np.allclose(np.exp(log_softmax(x)).sum(1), 1))
A, B = log_softmax(x), log_softmax(rng.normal(size=(5, 10)))
check("權重 [1, 0] = 成員 1", np.allclose(blend([A, B], [1, 0]), A))
check("權重會正規化（[2, 2] = [0.5, 0.5]）", np.allclose(blend([A, B], [2, 2]), 0.5 * A + 0.5 * B))

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    for nm in ("val_a", "val_b"):
        fake_feats(td / f"{nm}.npz", 40, 12, np.random.default_rng(1 if nm == "val_a" else 2))
    for nm, seed in (("pub_a", 3), ("pub_b", 4), ("priv_a", 5), ("priv_b", 6)):
        pre = "pub_" if nm.startswith("pub") else "priv_"
        fake_feats(td / f"{nm}.npz", 20, 7, np.random.default_rng(seed), keys=[f"{pre}{i:03d}" for i in range(20)])
    choice(td / "ca.json", {"t_lp": 1.0})
    choice(td / "cb.json", {"t_lp": 0.7, "o_lp": 0.2}, beta=0.25)

    print("== member_logits ==")
    z = np.load(td / "pub_a.npz")
    qs, keys = test_questions(z)
    L = member_logits(json.loads((td / "ca.json").read_text()), z, qs)
    check("每題一列、10 個等級", L.shape == (20, 10))
    F, _ = channels(z)
    exp = log_softmax(np.stack([F[q].mean(0) for q in qs])[:, :, 0] * 1.0)
    check("和手算一致（t_lp 權重 1、β=0）", np.allclose(L, exp))

    print("== CLI ==")
    blend_main(["--member", str(td / "ca.json"), str(td / "val_a.npz"), str(td / "pub_a.npz"), str(td / "priv_a.npz"),
                "--member", str(td / "ca.json"), str(td / "val_a.npz"), str(td / "pub_a.npz"), str(td / "priv_a.npz"),
                "--submission", str(td / "same.csv")])
    blend_main(["--member", str(td / "ca.json"), "-", str(td / "pub_a.npz"), str(td / "priv_a.npz"),
                "--member", str(td / "cb.json"), "-", str(td / "pub_b.npz"), str(td / "priv_b.npz"),
                "--weights", "1", "0", "--submission", str(td / "w10.csv")])
    a1 = (td / "same.csv").read_text().splitlines()
    a2 = (td / "w10.csv").read_text().splitlines()
    check("同一個成員兩次 = 權重 [1,0] 的成員 1", a1 == a2)
    check("表頭與列數（800 題的格式：public 在前）", a1[0] == "question_id,pred_rank" and len(a1) == 41
          and a1[1].startswith("pub_") and a1[-1].startswith("priv_"), str(a1[:2]))
    fake_feats(td / "pub_bad.npz", 20, 7, np.random.default_rng(9), keys=[f"pub_x{i:03d}" for i in range(20)])
    try:
        blend_main(["--member", str(td / "ca.json"), "-", str(td / "pub_a.npz"), str(td / "priv_a.npz"),
                    "--member", str(td / "cb.json"), "-", str(td / "pub_bad.npz"), str(td / "priv_b.npz"),
                    "--submission", str(td / "bad.csv")])
        check("題目不同要擋下來", False)
    except SystemExit as e:
        check("題目不同要擋下來", "不是同一批題目" in str(e), str(e))
    try:
        blend_main(["--member", str(td / "ca.json"), "-", str(td / "pub_a.npz"), str(td / "priv_a.npz"),
                    "--weights", "1", "1"])
        check("權重個數不對要擋下來", False)
    except SystemExit as e:
        check("權重個數不對要擋下來", "--weights" in str(e), str(e))

    print("== --baseline-members（第 19 節：加一個成員，和目前交的比）==")
    three = ["--member", str(td / "ca.json"), str(td / "val_a.npz"), str(td / "pub_a.npz"), str(td / "priv_a.npz"),
             "--member", str(td / "cb.json"), str(td / "val_b.npz"), str(td / "pub_b.npz"), str(td / "priv_b.npz"),
             "--member", str(td / "cb.json"), str(td / "val_b.npz"), str(td / "pub_b.npz"), str(td / "priv_b.npz")]
    blend_main(three + ["--baseline-members", "2", "--min-gain", "0.5", "--submission", str(td / "gate.csv")])
    check("進步沒超過門檻：不寫 submission", not (td / "gate.csv").exists())
    blend_main(three + ["--baseline-members", "2", "--min-gain", "0.5", "--write-anyway", "--submission", str(td / "gate.csv")])
    check("--write-anyway：照寫", (td / "gate.csv").exists())
    blend_main(three + ["--baseline-members", "2", "--min-gain", "-1", "--submission", str(td / "gate2.csv")])
    check("門檻 −1（一定過）：寫 submission", (td / "gate2.csv").exists())
    for bad in (["--baseline-members", "3"], ["--baseline-members", "2"]):
        args = three + bad if bad[1] == "3" else [x if x != str(td / "val_b.npz") else "-" for x in three] + bad
        try:
            blend_main(args)
            check(f"不合理的 {bad} 要擋下來", False)
        except SystemExit as e:
            check(f"不合理的 {bad} 要擋下來", "--baseline-members" in str(e), str(e))

print(f"\n{ok} passed, {len(fail)} failed")
for f in fail:
    print("  -", f)
sys.exit(1 if fail else 0)

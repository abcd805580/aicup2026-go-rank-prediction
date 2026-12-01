"""src.final_value（v2026-11-23，每盤最後局面的 KataGo 勝率）的測試。

不需要 KataGo 的部分：最後局面的輸入（盤面 = 重播到終局、輪到最後一手的對方）、讓子棋與空棋譜的處理。
需要 KataGo 的 python 程式（環境變數 KATAGO_PY）的部分：用很小的隨機 KataGo 網路走完 run／main，
勝率和直接呼叫 KataGo 官方 forward 的價值頭一致。

  python3 tests/test_final_value.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.final_value import final_inputs, run  # noqa: E402
from src.go_board import NEIGH, STRIDE, final_board  # noqa: E402
from src.kata_board import KATA_BIN  # noqa: E402

ok = 0
fail: list[str] = []


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
        print(f"  PASS  {name}")
    else:
        fail.append(name)
        print(f"  FAIL  {name}  {extra}")


def main():
    td = Path(tempfile.mkdtemp())
    fake = td / "fake"
    r = subprocess.run([sys.executable, "-m", "src.make_fake_games", "--out", str(fake), "--games", "60", "--players", "6",
                        "--moves", "50", "--handicap-frac", "0.2"], cwd=ROOT, capture_output=True, text=True)
    check("假資料產生成功", r.returncode == 0, r.stderr[-300:])
    moves = np.load(fake / "moves.npy")
    off = np.load(fake / "offsets.npy")
    hd = np.load(fake / "hd.npy")

    print("== 最後局面的輸入 ==")
    g = int(np.nonzero(hd < 2)[0][0])
    m = moves[off[g]:off[g + 1]]
    x, stm, last = final_inputs(m, int(hd[g]))
    fb = final_board(np.asarray(m, np.int16), NEIGH)
    own = x[1].reshape(-1) > 0.5
    opp = x[2].reshape(-1) > 0.5
    check("輪到的是最後一手的對方", last == int(m[-1]) // STRIDE + 1 and stm == 3 - last)
    check("盤面平面 = 重播到終局（輪到的一方的子在平面 1、對方在平面 2）",
          np.array_equal(own, fb == stm) and np.array_equal(opp, fb == 3 - stm), f"{own.sum()} {opp.sum()}")
    check("輸入形狀 41 × 19 × 19", x.shape == (41, 19, 19))
    gh = np.nonzero(hd >= 2)[0]
    check("讓子棋、空棋譜不算（回傳 None）", final_inputs(moves[off[gh[0]]:off[gh[0] + 1]], int(hd[gh[0]]))[0] is None
          and final_inputs(np.zeros(0, np.int16), 0)[0] is None, str(len(gh)))
    x2, _, _ = final_inputs(m[:-1], int(hd[g]))
    check("少下一手，局面和輪到的人都跟著變", not np.array_equal(x2[:KATA_BIN], x[:KATA_BIN]))

    from src.kata_model import katago_python_dir
    if not (katago_python_dir() / "model_pytorch.py").exists():
        print(f"\n（找不到 KataGo 的 python 程式 {katago_python_dir()}，模型的部分略過；設 KATAGO_PY 之後再跑）")
        return
    print("\n== 很小的隨機 KataGo 網路 ==")
    import torch

    from src.final_value import evaluate, load_full_katago
    from src.kata_model import build_katago, import_katago, meta_row
    _, mc = import_katago()
    cfg = dict(mc.config_of_name["b2c16-fson-mish-rvglr-bnh-meta"])
    torch.manual_seed(0)
    small = build_katago(cfg)
    ck = td / "tiny.ckpt"
    torch.save({"config": cfg, "model": {"module." + k: v for k, v in small.state_dict().items()}}, ck)
    net = load_full_katago(ck)
    games = np.arange(len(off) - 1)
    res = run(fake, games, ck, torch.device("cpu"), batch=7, net=net)
    okm = hd[games] < 2
    check("每盤都有結果；讓子棋是 NaN", bool(np.isfinite(res["p_stm"][okm]).all()) and bool(np.isnan(res["p_stm"][~okm]).all()))
    check("勝率在 0～1、黑勝率和輪到的一方一致",
          bool(((res["p_stm"][okm] >= 0) & (res["p_stm"][okm] <= 1)).all())
          and bool(np.allclose(res["p_black"][okm], np.where(res["stm"][okm] == 1, res["p_stm"][okm], 1 - res["p_stm"][okm]))))
    xs = torch.from_numpy(np.stack([final_inputs(moves[off[i]:off[i + 1]], int(hd[i]))[0] for i in games[okm][:5]]))
    with torch.no_grad():
        rowt = torch.from_numpy(meta_row(11)).view(1, -1).repeat(len(xs), 1)
        v = torch.softmax(small.eval()(xs[:, :22], xs[:, 22:41, 0, 0], input_meta=rowt)[0][1], -1)
    ref = (v[:, 0] + 0.5 * v[:, 2]).numpy()
    check("勝率 = KataGo 官方 forward 的價值頭（勝 + 和局的一半）", bool(np.allclose(res["p_stm"][okm][:5], ref, atol=1e-5)))
    pw, sc = evaluate(net, xs.numpy(), torch.device("cpu"), batch=2)
    check("分批算和一次算一樣", bool(np.allclose(pw, ref, atol=1e-5)) and bool(np.isfinite(sc).all()))
    check("盤號、手數、目標玩家的顏色原樣帶出", np.array_equal(res["games"], games) and np.array_equal(res["n_moves"], np.diff(off))
          and np.array_equal(res["target_color"], np.load(fake / "target_color.npy")[games]))
    feats = td / "feats_val__tiny.npz"
    np.savez(feats, games=games[:10])
    out = td / "fv" / "fv_val.npz"
    r = subprocess.run([sys.executable, "-m", "src.final_value", "--data", str(fake), "--games", str(feats), "--kata-ckpt", str(ck),
                        "--out", str(out), "--batch", "4"], cwd=ROOT, capture_output=True, text=True)
    z = np.load(out) if out.exists() else None
    check("命令列：寫出 npz、盤號和特徵檔一樣", r.returncode == 0 and z is not None and np.array_equal(z["games"], games[:10])
          and {"p_stm", "p_black", "score_stm", "stm", "last_color"} <= set(z.files), (r.stdout + r.stderr)[-400:])


if __name__ == "__main__":
    main()
    print(f"\n{ok} passed, {len(fail)} failed")
    for f in fail:
        print("  -", f)
    sys.exit(1 if fail else 0)

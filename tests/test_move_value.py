"""src.move_value（v2026-11-23c，每一手損失幾目）的測試。

不需要 KataGo 的部分：每盤的局面序列（= 逐手取樣 + 最後局面）、損失的公式、目標／對手的分法、邊界情況。
需要 KataGo 的 python 程式（KATAGO_PY）的部分：用很小的隨機 KataGo 網路走完 run（單程序與多個 worker 結果相同）、命令列。

  python3 tests/test_move_value.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.final_value import final_inputs  # noqa: E402
from src.go_board import STRIDE  # noqa: E402
from src.kata_board import komi_for, replay_and_sample_kata  # noqa: E402
from src.move_value import FEATURES, game_features, game_positions, move_losses, side_features  # noqa: E402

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
    r = subprocess.run([sys.executable, "-m", "src.make_fake_games", "--out", str(fake), "--games", "40", "--players", "5",
                        "--moves", "40", "--handicap-frac", "0.2"], cwd=ROOT, capture_output=True, text=True)
    check("假資料產生成功", r.returncode == 0, r.stderr[-300:])
    moves = np.load(fake / "moves.npy")
    off = np.load(fake / "offsets.npy")
    hd = np.load(fake / "hd.npy")
    tcol = np.load(fake / "target_color.npy")

    print("== 局面序列與損失 ==")
    g = int(np.nonzero(hd < 2)[0][0])
    m = moves[off[g]:off[g + 1]]
    X = game_positions(m, int(hd[g]))
    ref = replay_and_sample_kata(np.asarray(m, np.int16), np.arange(len(m), dtype=np.int32), komi_for(int(hd[g])), with_ours=False)
    check("局面數 = 手數 + 1", X.shape == (len(m) + 1, 41, 19, 19))
    check("前 n 個 = 每一手之前的局面（和逐手取樣完全一樣）", np.array_equal(X[:-1], ref))
    check("最後一個 = final_value 的最後局面", np.array_equal(X[-1], final_inputs(m, int(hd[g]))[0]))
    gh = int(np.nonzero(hd >= 2)[0][0])
    check("讓子棋、空棋譜不算（None）", game_positions(moves[off[gh]:off[gh + 1]], int(hd[gh])) is None
          and game_positions(np.zeros(0, np.int16), 0) is None)
    s = np.array([3.0, -1.0, 4.0, -6.0])
    p = np.array([0.6, 0.3, 0.8, 0.1])
    lo, wl = move_losses(s, p)
    check("目數損失 = S_t + S_{t+1}（換對方下之後的領先取負號）", np.allclose(lo, [2.0, 3.0, -2.0]))
    check("勝率損失 = P_t − (1 − P_{t+1})", np.allclose(wl, [-0.1, 0.1, -0.1]))
    n = len(m)
    sc = np.linspace(-3, 3, n + 1)
    pw = np.full(n + 1, 0.5)
    f = game_features(m, sc, pw, int(tcol[g]))
    color = np.asarray(m) // STRIDE + 1
    nt, no = int((color == tcol[g]).sum()), int((color != tcol[g]).sum())
    check("目標／對手照實際落子的顏色分", f.shape == (2, len(FEATURES)) and np.isclose(f[0, 0], np.log(nt)) and np.isclose(f[1, 0], np.log(no)))
    check("不知道目標玩家的顏色 → 全 NaN", np.isnan(game_features(m, sc, pw, 0)).all())
    sf = side_features(np.array([0.2, 6.0, 30.0, -1.0]), np.array([0.0, 0.2, 0.5, -0.1]), np.array([0.0, 2.0, 40.0, 1.0]),
                       np.array([10, 60, 160, 200]))
    check("損失截在 [0, 20]、爭勝局面才算比例", np.isclose(sf[1], (0.2 + 6.0 + 20.0 + 0.0) / 4) and np.isclose(sf[3], 1 / 3)
          and np.isclose(sf[4], 2 / 3) and np.isclose(sf[2], (0.2 + 6.0 + 0.0) / 3))
    check("開局／中盤／收官分段", np.isclose(sf[6], 0.2) and np.isclose(sf[7], 6.0) and np.isclose(sf[8], 10.0))
    check("沒有手 → 全 NaN", np.isnan(side_features(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, int))).all())

    from src.kata_model import katago_python_dir
    if not (katago_python_dir() / "model_pytorch.py").exists():
        print(f"\n（找不到 KataGo 的 python 程式 {katago_python_dir()}，模型的部分略過；設 KATAGO_PY 之後再跑）")
        return
    print("\n== 很小的隨機 KataGo 網路 ==")
    import torch

    from src.final_value import load_full_katago
    from src.kata_model import build_katago, import_katago, meta_row
    from src.move_value import META_RANK, evaluate, run
    _, mc = import_katago()
    cfg = dict(mc.config_of_name["b2c16-fson-mish-rvglr-bnh-meta"])
    torch.manual_seed(0)
    small = build_katago(cfg)
    ck = td / "tiny.ckpt"
    torch.save({"config": cfg, "model": {"module." + k: v for k, v in small.state_dict().items()}}, ck)
    net = load_full_katago(ck)
    with torch.no_grad():
        xs = torch.from_numpy(X[:6])
        rowt = torch.from_numpy(meta_row(META_RANK)).view(1, -1).repeat(len(xs), 1)
        out = small.eval()(xs[:, :22], xs[:, 22:41, 0, 0], input_meta=rowt)[0]
    s_ref = (out[2][:, 0] * 20.0).numpy()
    v = torch.softmax(out[1], -1)
    p_ref = (v[:, 0] + 0.5 * v[:, 2]).numpy()
    s1, p1 = evaluate(net, X[:6], torch.device("cpu"), batch=4)
    check("目數期望、勝率 = KataGo 官方 forward（對局資訊 = 雙方 9 段）", np.allclose(s1, s_ref, atol=1e-4) and np.allclose(p1, p_ref, atol=1e-5))
    games = np.arange(len(off) - 1)
    r0 = run(fake, games, ck, torch.device("cpu"), batch=64, workers=0, net=net, log_every=0)
    r2 = run(fake, games, ck, torch.device("cpu"), batch=64, workers=2, net=net, log_every=0)
    okm = hd[games] < 2
    check("一般棋每盤都有特徵、讓子棋是 NaN", bool(np.isfinite(r0["F"][okm][:, :, :2]).all()) and bool(np.isnan(r0["F"][~okm]).all()))
    check("多個 worker 和單程序結果相同", np.allclose(r0["F"], r2["F"], equal_nan=True))
    sc_g, pw_g = evaluate(net, game_positions(m, int(hd[g])), torch.device("cpu"))
    check("run 的每盤特徵 = 單盤手算", np.allclose(r0["F"][g], game_features(m, sc_g, pw_g, int(tcol[g])), equal_nan=True, atol=1e-6))
    feats = td / "feats_val__tiny.npz"
    np.savez(feats, games=games[:8])
    outp = td / "mv" / "mv_val.npz"
    r = subprocess.run([sys.executable, "-m", "src.move_value", "--data", str(fake), "--games", str(feats), "--kata-ckpt", str(ck),
                        "--out", str(outp), "--workers", "0"], cwd=ROOT, capture_output=True, text=True)
    z = np.load(outp) if outp.exists() else None
    check("命令列：寫出 npz（盤號、F、特徵名稱）", r.returncode == 0 and z is not None and np.array_equal(z["games"], games[:8])
          and z["F"].shape == (8, 2, len(FEATURES)) and list(z["names"]) == list(FEATURES), (r.stdout + r.stderr)[-400:])


if __name__ == "__main__":
    main()
    print(f"\n{ok} passed, {len(fail)} failed")
    for f in fail:
        print("  -", f)
    sys.exit(1 if fail else 0)

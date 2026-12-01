"""src.rank_pool（整盤池化的等級頭，v2026-11-19b）的測試。假資料＋很小的主幹，只用 CPU。

  python3 tests/test_rank_pool.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ok = 0
fail: list[str] = []


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
        print(f"  PASS  {name}")
    else:
        fail.append(name)
        print(f"  FAIL  {name} {extra}")


def run(args):
    return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True)


def main():
    import torch
    import torch.nn.functional as F

    td = Path(tempfile.mkdtemp())
    fake = td / "fake"
    r = run(["src.make_fake_games", "--out", str(fake), "--games", "700", "--players", "70", "--moves", "40"])
    check("假資料產生成功", r.returncode == 0, r.stderr[-300:])
    ck = td / "ckpt" / "p1"
    r = run(["src.train_rank", "--data", str(fake), "--ckpt", str(ck), "--model", "policy", "--ch", "16", "--blocks", "1",
             "--k", "2", "--batch-games", "8", "--steps", "6", "--eval-every", "6", "--save-every", "6", "--log-every", "6",
             "--workers", "0", "--warmup", "1", "--holdout-per-rank", "1", "--holdout-games-per-player", "10"])
    check("很小的主幹（有保留玩家）練得起來", r.returncode == 0 and "保留玩家" in r.stdout, (r.stdout + r.stderr)[-500:])
    init = ck / "last.pt"

    print("\n== 切法和主幹訓練時一樣 ==")
    from src.packed_dataset import split_by_player_stratified
    from src.rank_pool import build_ranknet, game_logp, replace_lp, splits
    from src.train_rank import load_ckpt
    tr = load_ckpt(init, "cpu")["args"]
    trn, va, hp = splits(fake, tr)
    set_id = np.load(fake / "set_id.npy")
    labels = np.load(fake / "labels.npy")
    t0, v0 = split_by_player_stratified(set_id, labels, int(tr["val_players_per_rank"]), int(tr["val_games_per_player"]),
                                        seed=int(tr["seed"]))
    check("保留玩家數 = 主幹存檔記的", hp.size == int(tr["holdout_players"]) and hp.size > 0, f"{hp.size} vs {tr.get('holdout_players')}")
    check("訓練盤數 = 主幹的訓練集（拿掉保留玩家的所有盤）", trn.size == t0.size - int(tr["holdout_games"]), f"{trn.size}")
    check("訓練盤裡沒有驗證玩家、沒有保留玩家", not np.isin(set_id[trn], np.unique(set_id[va])).any() and not np.isin(set_id[trn], hp).any())
    check("驗證盤和主幹一樣", np.array_equal(va, v0))

    print("\n== 模型 ==")
    from src.infer_utils import load_model
    bb, _ = load_model(init, torch.device("cpu"))
    net = build_ranknet(bb, hid=32)
    from src.packed_dataset import PackedGoGames
    ds = PackedGoGames(fake, k=5, train=False).subset(trn[:4], train=False)
    x = torch.stack([ds[i][0] for i in range(4)]).view(20, *ds[0][0].shape[1:]).float()
    lengths = torch.full((4,), 5)
    net.eval()
    with torch.no_grad():
        lg = net(x, lengths)
        m = net.per_move(x)
        man = net.out(m.view(4, 5, -1).mean(1))
    check("輸出 (盤數, 10)，一開始 10 級一樣（logits = 0）", tuple(lg.shape) == (4, 10) and float(lg.abs().max()) == 0.0)
    torch.nn.init.normal_(net.out.weight, std=0.1)
    with torch.no_grad():
        lg = net(x, lengths)
        man = net.out(net.per_move(x).view(4, 5, -1).mean(1))
        lg2 = net(x[[0, 1, 2, 3, 4, 5, 6]], torch.tensor([3, 4]))
        man2 = torch.stack([net.out(net.per_move(x[:3]).mean(0)), net.out(net.per_move(x[3:7]).mean(0))])
    check("整盤 = 每一手的 MLP 輸出平均再線性", bool(torch.allclose(lg, man, atol=1e-5)))
    check("每盤手數可以不同（推論時取全部）", bool(torch.allclose(lg2, man2, atol=1e-5)))
    x2 = x.clone()
    x2[:, 10] = 0
    with torch.no_grad():
        h1 = net.backbone.trunk(net.backbone.stem(x2))
        xin = x.clone()
        xin[:, 10] = 0
        h2 = net.backbone.trunk(net.backbone.stem(xin))
    check("主幹看不到「這一手」那一層（和 r09 一樣）", bool(torch.allclose(h1, h2)))
    net.train()
    net.zero_grad()
    F.cross_entropy(net(x, lengths), torch.tensor([0, 1, 2, 3])).backward()
    check("一起練：主幹與頭都有梯度", net.backbone.stem[0].weight.grad is not None and net.mlp[0].weight.grad is not None)
    bb2, _ = load_model(init, torch.device("cpu"))
    netf = build_ranknet(bb2, hid=32, freeze_backbone=True)
    netf.train()
    torch.nn.init.normal_(netf.out.weight, std=0.1)
    F.cross_entropy(netf(x, lengths), torch.tensor([0, 1, 2, 3])).backward()
    check("--freeze-backbone：主幹沒有梯度、正規化層維持 eval，頭有梯度",
          all(p.grad is None for p in netf.backbone.parameters()) and not netf.backbone.training and netf.mlp[0].weight.grad is not None)

    print("\n== 訓練流程 ==")
    out = td / "pool1"
    base = ["src.rank_pool", "train", "--data", str(fake), "--init", str(init), "--out", str(out), "--k", "4", "--batch", "8",
            "--hid", "32", "--workers", "0", "--log-every", "3", "--save-every", "3", "--eval-every", "3", "--train-eval-games", "40",
            "--warmup", "1"]
    t1 = run(base + ["--steps", "6"])
    check("訓練成功，印出驗證玩家與訓練玩家抽樣的評估（池化頭 vs 主幹逐手）",
          t1.returncode == 0 and "驗證玩家" in t1.stdout and "訓練玩家抽樣" in t1.stdout and "主幹逐手" in t1.stdout
          and "排除驗證玩家" in t1.stdout, (t1.stdout + t1.stderr)[-800:])
    logl = (out / "log.csv").read_text().strip().splitlines() if (out / "log.csv").exists() else []
    check("log.csv：step 0／3／6 各兩列（驗證、訓練抽樣）", len(logl) == 1 + 6 and logl[1].startswith("0,val"), str(logl[:3]))
    t2 = run(base + ["--steps", "9"])
    check("續訓", t2.returncode == 0 and "[resume] 從 step 6" in t2.stdout, (t2.stdout + t2.stderr)[-400:])
    t3 = run([a if a != "32" else "64" for a in base] + ["--steps", "12"])
    check("同一個 --out 換設定會擋下來", t3.returncode != 0 and "換一個 --out" in (t3.stdout + t3.stderr))

    print("\n== feats：把主幹特徵檔的 lp 換成池化頭的 ==")
    meta = td / "meta"
    r = run(["src.move_features", "--data", str(fake), "--ckpt", str(init), "--out", str(meta), "--split", "val", "--syms", "1",
             "--workers", "0"])
    check("主幹的驗證玩家特徵", r.returncode == 0, (r.stdout + r.stderr)[-400:])
    fb = meta / "feats_val__p1.npz"
    fo = td / "feats_val__pool1.npz"
    r = run(["src.rank_pool", "feats", "--ckpt", str(out / "last.pt"), "--data", str(fake), "--base", str(fb), "--out", str(fo),
             "--workers", "0", "--syms", "2"])
    check("feats 成功", r.returncode == 0 and fo.exists(), (r.stdout + r.stderr)[-500:])
    if fo.exists():
        zb, zn = np.load(fb), np.load(fo)
        names = [str(n) for n in zb["names"]]
        lpc = [i for i, n in enumerate(names) if n.startswith(("t_lp_", "o_lp_"))]
        other = [i for i in range(len(names)) if i not in lpc]
        check("欄位、盤、標籤、玩家都和主幹的檔一樣", set(zb.files) <= set(zn.files) and all(
            np.array_equal(zb[k], zn[k]) for k in ("names", "games", "y", "player", "set_keys")))
        check("lp 以外的欄位原樣保留", np.array_equal(zb["X"][:, other], zn["X"][:, other]))
        tl = zn["X"][:, [names.index(f"t_lp_{k}") for k in range(10)]]
        check("新的 t_lp 是 log 機率（每盤 exp 加起來 = 1）、和 lp_target 一致、而且和主幹的不同",
              bool(np.allclose(np.exp(tl).sum(1), 1, atol=1e-4)) and np.allclose(tl, zn["lp_target"])
              and not np.allclose(tl, zb["X"][:, [names.index(f"t_lp_{k}") for k in range(10)]]))
        from src.rank_pool import load_ranknet
        model, c, trc, dev = load_ranknet(out / "last.pt")
        g = zb["games"][:3]
        one = game_logp(model, dev, fake, trc, g, "target", 1, batch_games=2, workers=0)
        dsa = PackedGoGames(fake, k=0, train=False).subset(g, train=False)
        dsa.k = 0
        with torch.no_grad():
            man = torch.stack([F.log_softmax(model(dsa[i][0].float(), torch.tensor([dsa[i][0].shape[0]]))[0], -1)
                               for i in range(3)]).numpy()
        check("推論取這一方的全部手，和逐盤手算的一樣", bool(np.allclose(one, man, atol=1e-4)))
        from src.meta_tied import channels
        Fz, cn = channels(zn)
        check("meta_tied 讀得懂新的特徵檔", Fz.shape == (len(zn["y"]), 10, 18) and "t_lp" in cn)
        d = replace_lp(zb, np.zeros((len(zb["y"]), 10)), np.zeros((len(zb["y"]), 10)))
        check("replace_lp 不改原本的陣列", not np.array_equal(d["X"], zb["X"]) and np.array_equal(np.load(fb)["X"], zb["X"]))
    bad = td / "bad.npz"
    if fo.exists():
        z = dict(np.load(fb))
        z["y"] = (z["y"] + 1) % 10
        np.savez(bad, **z)
        r = run(["src.rank_pool", "feats", "--ckpt", str(out / "last.pt"), "--data", str(fake), "--base", str(bad),
                 "--out", str(td / "x.npz"), "--workers", "0"])
        check("主幹特徵檔和 --data 對不上會擋下來", r.returncode != 0 and "對不上" in (r.stdout + r.stderr))

    # ------------------------------------------------------------------ KataGo 主幹（有 KataGo 的 python 程式才跑）
    from src.kata_model import katago_python_dir
    if not (katago_python_dir() / "model_pytorch.py").exists():
        print("\n（找不到 KataGo 的 python 程式，KataGo 主幹的部分略過；設 KATAGO_PY 之後再跑）")
        return
    print("\n== KataGo 主幹（很小的網路）==")
    from src.kata_board import replay_and_sample_kata
    from src.kata_model import KataRankPolicyNet, build_katago, encode_meta, import_katago, meta_row
    _, mc = import_katago()
    cfg = dict(mc.config_of_name["b2c16-fson-mish-rvglr-bnh-meta"])
    torch.manual_seed(0)
    small = build_katago(cfg)
    kb = KataRankPolicyNet(small, encode_meta(small, meta_row(11)), unfreeze=-1)
    mv = np.load(fake / "moves.npy")[:60]
    xk = torch.from_numpy(replay_and_sample_kata(mv, np.arange(10, 30), 6.5)).float()
    netk = build_ranknet(kb, hid=32, freeze_backbone=True)
    netk.train()
    torch.nn.init.normal_(netk.out.weight, std=0.1)
    lk = netk(xk, torch.tensor([8, 12]))
    F.cross_entropy(lk, torch.tensor([1, 2])).backward()
    check("KataGo 主幹：輸出 (盤數, 10)、凍結時主幹沒有梯度、頭有", tuple(lk.shape) == (2, 10)
          and all(p.grad is None for p in netk.backbone.parameters()) and netk.mlp[0].weight.grad is not None)
    check("KataGo 主幹的特徵寬度 = 主幹通道數", netk.ch == int(small.c_trunk) and netk.mlp[0].in_features == 2 * netk.ch + 10)


if __name__ == "__main__":
    main()
    print(f"\n{ok} passed, {len(fail)} failed")
    for f in fail:
        print("  -", f)
    sys.exit(1 if fail else 0)

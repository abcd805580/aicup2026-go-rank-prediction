"""KataGo 主幹（--model kata）的測試。

第一部分（一定跑）：src.kata_board 的輸入特徵，和 KataGo 官方 Python（v1.15.3）算出來的答案逐格比。
  答案存在 tests/data/kata_ref.npz，是對「故意打得很亂」的假棋算的（有打劫、征子、pass、同色連下）。
第二部分（找得到 KataGo 的 python 程式才跑；環境變數 KATAGO_PY）：用一個很小的 KataGo 網路走完
  建模型 → 訓練幾步 → 續訓 → 換成練整個主幹 → 算每一手的細節。

  python3 tests/test_kata.py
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

from src.go_board import NEIGH, NN, PASS, STRIDE, final_board, replay_and_sample  # noqa: E402
from src.kata_board import (KATA_BIN, KATA_GLOBAL, KATA_PLANES, _legal, komi_for, kplay, new_scratch,  # noqa: E402
                            replay_and_sample_kata)

ok = 0
fail: list[str] = []

# (seed, 手數, 貼目)：tests/data/kata_ref.npz 就是照這份清單產生的，改了要重新產生
FIXTURE_GAMES = [(1, 160, 6.5), (2, 160, 0.0), (3, 220, 6.5), (4, 120, 6.5), (5, 240, 0.0), (6, 200, 6.5)]


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(f"{name} {extra}")
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra and not cond else ""))


def ko_fight(n_captures: int = 12) -> list[tuple[int, int]]:
    """手排的劫爭：先擺出劫的形狀，之後雙方輪流「提劫 → 兩邊各在遠處下一手 → 對方提回來」。回傳 (座標, 顏色)。"""
    def at(r, c):
        return r * 19 + c
    seq = [(at(2, 3), 1), (at(2, 4), 2), (at(3, 2), 1), (at(4, 4), 2), (at(4, 3), 1), (at(3, 5), 2),
           (at(15, 15), 1), (at(3, 3), 2)]                 # 白下進叫吃，黑下一手提劫
    far = [at(r, c) for r in range(12, 19) for c in range(0, 12)]
    k = 0
    color = 1
    spot = at(3, 4)
    for _ in range(n_captures):
        seq.append((spot, color))                           # 提劫：下一個局面有禁著點
        seq.append((far[k], 3 - color))
        seq.append((far[k + 1], color))
        k += 2
        spot = at(3, 3) if spot == at(3, 4) else at(3, 4)
        color = 3 - color
    return seq


def fighting_game(seed: int, n_moves: int) -> np.ndarray:
    """黏著上一手下的假棋：容易出現叫吃、提子、打劫、征子。偶爾 pass、偶爾同一色連下兩手。只下合法手。
    seed 是 4 的那一盤，開頭先放一段手排的劫爭（隨機下很難剛好下出打劫）。"""
    rng = np.random.default_rng(seed)
    W, gen = new_scratch()[:2]
    board = np.zeros(NN, np.int8)
    ko = -1
    color = 1
    recent: list[int] = []
    out = []
    if seed == 4:
        for idx, c in ko_fight():
            assert _legal(board, NEIGH, c, idx, ko, W, gen), (idx, c)
            out.append(idx + STRIDE * (c - 1))
            ko = int(kplay(board, NEIGH, idx, c, W, gen))
            color = 3 - c
    for _ in range(n_moves - len(out)):
        idx = PASS
        if rng.random() > 0.02:
            for _try in range(40):
                if recent and rng.random() < 0.8:
                    c = recent[int(rng.integers(len(recent)))]
                    r, q = divmod(c, 19)
                    r += int(rng.integers(-2, 3))
                    q += int(rng.integers(-2, 3))
                    if not (0 <= r < 19 and 0 <= q < 19):
                        continue
                    cand = r * 19 + q
                else:
                    cand = int(rng.integers(NN))
                if _legal(board, NEIGH, color, cand, ko, W, gen):
                    idx = cand
                    break
        out.append(idx + STRIDE * (color - 1))
        ko = int(kplay(board, NEIGH, idx, color, W, gen)) if idx < PASS else -1
        if idx < PASS:
            recent = (recent + [idx])[-6:]
        if rng.random() > 0.01:
            color = 3 - color
    return np.asarray(out, np.int16)


def run(args, env=None):
    return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True, env=env)


def main():
    print("== 輸入特徵：和 KataGo 官方 Python 的答案比 ==")
    ref = np.load(ROOT / "tests" / "data" / "kata_ref.npz")
    bins = np.unpackbits(ref["bins"], axis=1)[:, :KATA_BIN * NN].reshape(-1, KATA_BIN, NN)
    glob = ref["glob"]
    check("答案檔的局面數和清單一致", int(ref["lens"].sum()) == len(bins) == sum(n for _, n, _ in FIXTURE_GAMES))
    a = 0
    seen = {"ko": 0, "ladder": 0, "work": 0, "pass": 0}
    all_bin = all_glob = True
    games = []
    for (seed, n, komi), ln in zip(FIXTURE_GAMES, ref["lens"]):
        m = fighting_game(seed, n)
        games.append((m, komi))
        x = replay_and_sample_kata(m, np.arange(len(m)), komi, with_ours=False).reshape(len(m), KATA_BIN + KATA_GLOBAL, NN)
        b, g = bins[a:a + ln], glob[a:a + ln]
        a += int(ln)
        eb = np.array_equal(x[:, :KATA_BIN] > 0.5, b > 0) and np.array_equal(x[:, :KATA_BIN], (x[:, :KATA_BIN] > 0.5).astype(np.float32))
        eg = bool(np.allclose(x[:, KATA_BIN:, 0], g, atol=1e-6)) and bool((x[:, KATA_BIN:] == x[:, KATA_BIN:, :1]).all())
        if not eb:
            d = (x[:, :KATA_BIN] > 0.5) != (b > 0)
            t = int(np.nonzero(d.any((1, 2)))[0][0])
            print(f"     seed {seed}：第 {t} 手開始不一致，平面 {np.nonzero(d[t].any(1))[0].tolist()}")
        all_bin &= eb
        all_glob &= eg
        seen["ko"] += int(b[:, 6].any(1).sum())
        seen["ladder"] += int(b[:, 14].any(1).sum())
        seen["work"] += int(b[:, 17].any(1).sum())
        seen["pass"] += int((g[:, :5] > 0).any(1).sum())
    check("22 個盤面平面每一格都和官方一樣", all_bin)
    check("19 個全域數值都和官方一樣（而且鋪成整張平面）", all_glob)
    check("答案檔真的有考到打劫、征子、征子下法、pass", min(seen.values()) >= 10, str(seen))
    check("日本規則對局中恆為 0 的平面確實是 0", not bins[:, [7, 8, 18, 19, 20, 21]].any())
    check("貼目：互先 6.5、讓先與讓子 0", komi_for(0) == 6.5 and komi_for(1) == 0.0 and komi_for(4) == 0.0)

    print("\n== 和原本的 18 個平面、原本的落子規則一致 ==")
    rng = np.random.default_rng(0)
    same18 = same_pick = same_board = True
    for m, komi in games:
        full = replay_and_sample_kata(m, np.arange(len(m)), komi)
        same18 &= np.array_equal(full[:, :18], replay_and_sample(m, NEIGH, np.arange(len(m), dtype=np.int32)))
        pl = np.sort(rng.choice(np.arange(len(m)), 8, replace=False))
        same_pick &= np.array_equal(replay_and_sample_kata(m, pl, komi), full[pl])
        W, gen = new_scratch()[:2]
        bd = np.zeros(NN, np.int8)
        for v in m:
            kplay(bd, NEIGH, int(v) % STRIDE, int(v) // STRIDE + 1, W, gen)
        same_board &= np.array_equal(bd, final_board(m, NEIGH))
    check("輸出是 59 個平面", full.shape[1:] == (KATA_PLANES, 19, 19) and KATA_PLANES == 59, str(full.shape))
    check("前 18 個平面和 go_board.replay_and_sample 完全一樣", same18)
    check("只取幾手 = 全部都取再挑出來（征子的快取沒有錯位）", same_pick)
    check("kplay 的盤面結果和 go_board.play_move 一樣", same_board)

    print("\n== 資料集 ==")
    from src.packed_dataset import PackedGoGames
    td = Path(tempfile.mkdtemp())
    fake = td / "fake"
    r = run(["src.make_fake_games", "--out", str(fake), "--games", "240", "--players", "24", "--moves", "40"])
    check("假資料產生成功", r.returncode == 0, r.stderr[-300:])
    ds = PackedGoGames(fake, k=3, train=False)
    x0, y0, g0 = ds[5]
    xk, yk, gk = ds.with_inputs("kata")[5]
    check("with_inputs('kata') 給 59 個平面，其他模型維持 18 個", tuple(xk.shape) == (3, 59, 19, 19) and tuple(x0.shape) == (3, 18, 19, 19)
          and tuple(ds.with_inputs("policy")[5][0].shape) == (3, 18, 19, 19))
    check("kata 輸入的前 18 個平面和原本的一樣、標籤一樣", bool((xk[:, :18] == x0).all()) and yk == y0 and gk == g0)
    check("subset / with_side 之後仍然是 kata 輸入", tuple(ds.with_inputs("kata").subset(np.arange(10), train=False).with_side("opponent")[2][0].shape)
          == (3, 59, 19, 19))

    print("\n== 對局資訊向量 ==")
    from src.kata_model import KATAGO_COMMIT, META_CHANNELS, meta_row
    row = meta_row(11)
    check("192 維；雙方人類、段位 11（溫度計編碼）、KGS、讀秒制", row.shape == (META_CHANNELS,) and row[0] == row[1] == 1 and row[6:17].sum() == 11
          and row[17] == 0 and row[40:51].sum() == 11 and row[51] == 0 and row[79] == 1 and row[153] == 1 and row[74] == 0.5)
    check("日期的 64 個數都在 [-1, 1]、不是全 0", bool(np.abs(row[87:151]).max() <= 1.0 + 1e-6) and float(np.abs(row[87:151]).sum()) > 10)
    check("固定用 KataGo v1.15.3 的程式", KATAGO_COMMIT.startswith("cd0ed6c0"))

    # ---------------------------------------------------------------- 需要 KataGo 的 python 程式
    from src.kata_model import katago_python_dir
    if not (katago_python_dir() / "model_pytorch.py").exists():
        print(f"\n（找不到 KataGo 的 python 程式 {katago_python_dir()}，模型的部分略過；設 KATAGO_PY 之後再跑）")
        return
    print("\n== 模型：很小的 KataGo 網路（隨機權重）==")
    import torch

    from src.kata_model import KataRankPolicyNet, build_kata, build_katago, encode_meta, import_katago, load_humansl_state
    _, mc = import_katago()
    cfg = dict(mc.config_of_name["b2c16-fson-mish-rvglr-bnh-meta"])
    torch.manual_seed(0)
    small = build_katago(cfg)
    ck_path = td / "tiny-human.ckpt"
    torch.save({"config": cfg, "model": {"module." + k: v for k, v in small.state_dict().items()}}, ck_path)
    config, sd = load_humansl_state(ck_path)
    check("讀得回設定與權重（會拿掉 module. 前綴）", config["trunk_num_channels"] == 16 and set(sd) == set(small.state_dict()))
    m, komi = games[0]
    x = torch.from_numpy(replay_and_sample_kata(m, np.arange(30, 70, 5), komi))
    small.eval()
    with torch.no_grad():
        rowt = torch.from_numpy(row).view(1, -1).repeat(len(x), 1)
        pol_ref = small(x[:, 18:40], x[:, 40:59, 0, 0], input_meta=rowt)[0][0][:, 0, :361]
    net = KataRankPolicyNet(small, encode_meta(small, row), unfreeze=0).eval()
    with torch.no_grad():
        h, base = net._trunk(x)
        lg, lik = net(x, return_lik=True)
        d = net.details(x)
    check("自己接的主幹與落子頭 = KataGo 官方 forward 的落子分數", float((base.flatten(1) - pol_ref).abs().max()) < 1e-5)
    check("一開始 10 個等級的落子機率完全一樣（似然項 = 0）", bool(torch.allclose(lik, lik[:, :1].expand_as(lik))))
    check("details 的欄位與形狀和 GoRankPolicyNet 一樣", set(d) == {"logits", "lik", "top1", "ent"} and all(tuple(v.shape) == (len(x), 10) for v in d.values()))
    net.train()
    check("train() 之後 KataGo 主幹仍是 eval（正規化層的統計量不更新）", net.training and not small.training)
    for u, want in ((0, (False, False)), (1, (False, True)), (-1, (True, True))):
        net.set_unfreeze(u)
        net.zero_grad()
        lg, lik = net(x, return_lik=True)
        (lg.logsumexp(1).mean() - lik[:, 3].mean()).backward()
        g = [any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in blk.parameters()) for blk in small.blocks]
        check(f"unfreeze={u}：第一個區塊{'有' if want[0] else '沒有'}梯度、最後一個{'有' if want[1] else '沒有'}",
              (g[0], g[-1]) == want and net.rank_delta.weight.grad is not None, str(g))
    from types import SimpleNamespace
    net.eval()
    net2 = build_kata(SimpleNamespace(num_classes=10, dropout=0.0, kata_config=cfg, kata_unfreeze=0, kata_meta_rank=11))
    net2.load_state_dict(net.state_dict())
    net2.eval()
    with torch.no_grad():
        check("只靠存檔裡的設定就能重建模型（不需要 KataGo 的 .ckpt）", bool(torch.allclose(net2(x), net(x), atol=1e-5)))

    print("\n== k09：更大的等級頭（rank_tower，v2026-11-20）==")
    check("k02～k08 沒有殘差塊（rank_tower = None）", net.rank_tower is None and net2.rank_tower is None)
    with torch.no_grad():                          # 讓 rank_delta 不是 0，才看得出「加上殘差塊之後答案不變」
        net.rank_delta.weight.normal_(0, 0.05)
    net9 = build_kata(SimpleNamespace(num_classes=10, dropout=0.0, kata_config=cfg, kata_unfreeze=0, kata_meta_rank=11,
                                      kata_rank_tower=2, kata_tower_ch=8))
    miss9, unexp9 = net9.load_state_dict(net.state_dict(), strict=False)
    check("載入沒有殘差塊的存檔：只缺 rank_tower 的參數、沒有多的", not unexp9 and bool(miss9) and all(k.startswith("rank_tower.") for k in miss9),
          str(miss9[:4]))
    net9.eval()
    with torch.no_grad():
        d0, d9 = net.details(x), net9.details(x)
    check("剛加上殘差塊時答案和起點完全一樣（新加的部分從 0 開始）",
          all(bool(torch.allclose(d0[k], d9[k], atol=1e-6)) for k in d0) and not bool(torch.allclose(d0["lik"], d0["lik"][:, :1].expand_as(d0["lik"]))))
    hp = net9.head_parameters()
    check("殘差塊的參數算在「頭」（用 --lr，不是主幹的倍數）", all(any(p is q for q in hp) for p in net9.rank_tower.parameters())
          and not any(any(p is q for q in net9.backbone_parameters()) for p in net9.rank_tower.parameters()))
    net9.train()
    net9.zero_grad()
    lg9, lik9 = net9(x, return_lik=True)
    (lg9.logsumexp(1).mean() - lik9[:, 3].mean()).backward()
    check("殘差塊最後一層有梯度（從 0 開始也練得動）", net9.rank_tower.out.weight.grad is not None
          and float(net9.rank_tower.out.weight.grad.abs().sum()) > 0)
    with torch.no_grad():
        for p_ in net9.rank_tower.parameters():
            if p_.grad is not None:
                p_ -= 0.5 * p_.grad
    net9.eval()
    with torch.no_grad():
        d9b = net9.details(x)
    check("練一步之後殘差塊會改變各等級的落子機率", not bool(torch.allclose(d9b["lik"], d0["lik"], atol=1e-5)))
    try:
        build_kata(SimpleNamespace(num_classes=10, dropout=0.0, kata_config=cfg, kata_unfreeze=0, kata_rank_input="meta",
                                   kata_level_ranks=None, kata_rank_tower=2))
        tower_meta_blocked = False
    except SystemExit:
        tower_meta_blocked = True
    check("殘差塊不能和 k07（meta）一起用", tower_meta_blocked)

    print("\n== k07：等級從 KataGo 對局資訊入口進去（--kata-rank-input meta）==")
    from src.kata_model import LEVEL_META_RANKS, KataMetaRankNet, parse_level_ranks
    check("預設起始段位：D=11 級 … A=2 級、1D～6D = 1～6 段", parse_level_ranks(None) == LEVEL_META_RANKS == (20, 17, 14, 11, 9, 8, 7, 6, 5, 4)
          and parse_level_ranks("1,2,3,4,5,6,7,8,9,10") == tuple(range(1, 11)))
    bad_rank = []
    for v in ("1,2,3", "0,2,3,4,5,6,7,8,9,10"):
        try:
            parse_level_ranks(v)
        except SystemExit:
            bad_rank.append(v)
    check("段位設定個數不對、超出範圍會擋下", len(bad_rank) == 2)
    torch.manual_seed(1)
    small_m = build_katago(cfg)
    miss_m, _ = small_m.load_state_dict(sd, strict=False)       # small 已經被拿掉頭，從存檔的權重重建一個完整的
    check("k07 測試用的網路：完整載入（含對局資訊編碼器）", not [k for k in miss_m if k.startswith(("metadata_encoder", "blocks", "policy_head"))], str(miss_m[:5]))
    small_m.eval()
    vecs = torch.stack([encode_meta(small_m, meta_row(r)) for r in LEVEL_META_RANKS])
    refs = []
    with torch.no_grad():
        for r in LEVEL_META_RANKS:
            rt = torch.from_numpy(meta_row(r)).view(1, -1).repeat(len(x), 1)
            refs.append(small_m(x[:, 18:40], x[:, 40:59, 0, 0], input_meta=rt)[0][0][:, 0, :361])
    km = KataMetaRankNet(small_m, vecs, unfreeze=0).eval()
    from src.rank_model import EMPTY_PLANE, MOVE_PLANE
    empty_t = x[:, EMPTY_PLANE].flatten(1) > 0.5
    with torch.no_grad():
        same = all(float((km._logp(x, km.level_meta[c]) - torch.log_softmax(refs[c].masked_fill(~empty_t, -1e9), -1)).abs().max()) < 1e-4
                   for c in range(10))
        dm = km.details(x)
        lg_m, lik_m = km(x, return_lik=True)
        lv = torch.arange(len(x)) % 10
        cl = km.cond_lik(x, lv)
    check("每個等級的落點分布 = KataGo 官方 forward 在那個段位設定下的人類落子（沒有微調時完全相同）", same)
    check("一開始 10 個等級就不一樣（段位設定有作用）", not bool(torch.allclose(lik_m, lik_m[:, :1].expand_as(lik_m), atol=1e-6)))
    check("details 的欄位與形狀和 k02 一樣；logits = 似然 − 平均",
          set(dm) == {"logits", "lik", "top1", "ent"} and all(tuple(v.shape) == (len(x), 10) for v in dm.values())
          and bool(torch.allclose(dm["logits"], dm["lik"] - dm["lik"].mean(1, keepdim=True))) and bool(torch.allclose(lg_m, dm["logits"])))
    check("cond_lik（訓練用，一個局面一次）= 全部等級算完再挑真實等級", bool(torch.allclose(cl, lik_m.gather(1, lv[:, None]).squeeze(1), atol=1e-5)))
    mv_t = x[:, MOVE_PLANE].flatten(1)
    check("top1 / ent 合理（0～1、熵 > 0）", bool(((dm["top1"] == 0) | (dm["top1"] == 1)).all()) and bool((dm["ent"] > 0).all())
          and bool((mv_t.sum(1) > 0).all()))
    km.train()
    check("k07 train() 之後 KataGo 主幹仍是 eval", km.training and not small_m.training)
    for u, want in ((0, (False, False)), (-1, (True, True))):
        km.set_unfreeze(u)
        km.zero_grad()
        (-km.cond_lik(x, lv).mean()).backward()
        g = [any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in blk.parameters()) for blk in small_m.blocks]
        gm = km.level_meta.grad
        used = sorted(set(lv.tolist()))
        check(f"k07 unfreeze={u}：等級向量有梯度（主幹凍結時也穿得過去）、區塊梯度 {want}",
              tuple(g[i] for i in (0, -1)) == want and gm is not None and bool((gm[used].abs().sum(1) > 0).all()), str(g))
    check("k07 的參數分組：頭 = 等級向量、主幹 = KataGo 的參數", km.head_parameters() == [km.level_meta]
          and all(p is not km.level_meta for p in km.backbone_parameters()) and not hasattr(km, "fc") and not hasattr(km, "rank_delta"))
    km.eval()
    km2 = build_kata(SimpleNamespace(num_classes=10, dropout=0.0, kata_config=cfg, kata_unfreeze=0, kata_rank_input="meta",
                                     kata_level_ranks=None))
    check("build_kata(kata_rank_input='meta') 建出 KataMetaRankNet", isinstance(km2, KataMetaRankNet))
    km2.load_state_dict(km.state_dict())
    km2.eval()
    with torch.no_grad():
        check("k07 只靠存檔裡的設定就能重建（等級向量從存檔載入）", bool(torch.allclose(km2(x), km(x), atol=1e-5)))
    nometa = dict(cfg)
    nometa.pop("metadata_encoder", None)
    try:
        build_kata(SimpleNamespace(num_classes=10, dropout=0.0, kata_config=nometa, kata_unfreeze=0, kata_rank_input="meta"))
        blocked = "metadata_encoder" not in cfg
    except SystemExit:
        blocked = True
    check("沒有對局資訊編碼器的網路不能用 meta", blocked)

    print("\n== 訓練流程（假資料、很小的網路）==")
    ck = td / "ckpt" / "k1"
    base = ["src.train_rank", "--data", str(fake), "--ckpt", str(ck), "--model", "kata", "--kata-ckpt", str(ck_path),
            "--k", "2", "--batch-games", "8", "--eval-every", "10", "--save-every", "10", "--log-every", "10",
            "--workers", "0", "--val-frac", "0.2", "--val-games", "40", "--warmup", "2"]
    t1 = run(base + ["--steps", "10"])
    check("主幹凍結、只練新的頭：訓練成功", t1.returncode == 0 and "模型 kata" in t1.stdout and "一起練的區塊 0/2" in t1.stdout, (t1.stdout + t1.stderr)[-500:])
    t2 = run(base + ["--steps", "20"])
    check("續訓（不用再給 KataGo 的 .ckpt 也行）", "[resume] 從 step 10" in t2.stdout, (t2.stdout + t2.stderr)[-400:])
    t2b = run([a for a in base if a not in ("--kata-ckpt", str(ck_path))] + ["--steps", "30"])
    check("續訓時不給 --kata-ckpt：用存檔裡的設定", "[resume] 從 step 20" in t2b.stdout, (t2b.stdout + t2b.stderr)[-400:])
    t3 = run(base + ["--steps", "40", "--kata-unfreeze", "-1"])
    check("續訓時改 --kata-unfreeze 會擋下來", t3.returncode != 0 and "kata-unfreeze" in (t3.stdout + t3.stderr))
    ck2 = td / "ckpt" / "k2"
    b2 = [str(ck2) if a == str(ck) else a for a in base if a not in ("--kata-ckpt", str(ck_path))]
    t4 = run(b2 + ["--steps", "10", "--kata-unfreeze", "-1", "--init-from", str(ck / "last.pt"), "--kata-lr-mult", "0.2"])
    check("換新目錄、--init-from 接上一階段、整個主幹一起練", t4.returncode == 0 and "一起練的區塊 2/2" in t4.stdout and "[init] 權重來自" in t4.stdout,
          (t4.stdout + t4.stderr)[-500:])
    from src.infer_utils import load_model
    from src.move_features import run_side
    print("\n== k09 的訓練流程（--kata-rank-tower）==")
    ck9 = td / "ckpt" / "k9"
    b9 = [str(ck9) if a == str(ck) else a for a in base if a not in ("--kata-ckpt", str(ck_path))]
    tw = ["--kata-unfreeze", "-1", "--kata-lr-mult", "0.2", "--kata-rank-tower", "2", "--kata-tower-ch", "8"]
    t9 = run(b9 + ["--steps", "10", "--init-from", str(ck2 / "last.pt")] + tw)
    out9 = t9.stdout + t9.stderr
    check("k09：--init-from 沒有殘差塊的存檔、加 2 個殘差塊，訓練成功",
          t9.returncode == 0 and "是新加的、從 0 開始" in out9 and "等級頭加 2 個殘差塊" in out9 and "[init] 權重來自" in out9, out9[-600:])
    t9b = run(b9 + ["--steps", "20"] + tw)
    check("k09 續訓", t9b.returncode == 0 and "[resume] 從 step 10" in t9b.stdout, (t9b.stdout + t9b.stderr)[-400:])
    t9c = run(b9 + ["--steps", "30", "--kata-unfreeze", "-1", "--kata-lr-mult", "0.2"])
    check("k09 的目錄不加殘差塊續訓會擋下（模型架構不同）", t9c.returncode != 0 and "kata_rank_tower" in (t9c.stdout + t9c.stderr),
          (t9c.stdout + t9c.stderr)[-300:])
    t9d = run([str(td / "ckpt" / "k9x") if a == str(ck9) else a for a in b9]
              + ["--steps", "10", "--init-from", str(ck9 / "last.pt"), "--kata-unfreeze", "-1"])
    check("有殘差塊的存檔不能 --init-from 到沒有殘差塊的模型", t9d.returncode != 0 and "kata_rank_tower" in (t9d.stdout + t9d.stderr),
          (t9d.stdout + t9d.stderr)[-300:])
    t9e = run([str(td / "ckpt" / "k9y") if a == str(ck9) else a for a in b9]
              + ["--steps", "10", "--init-from", str(ck9 / "last.pt"), "--kata-unfreeze", "-1", "--kata-rank-tower", "2", "--kata-tower-ch", "16"])
    check("殘差塊的通道數不同也會擋下（只有「從沒有到有」可以）", t9e.returncode != 0 and "kata_tower_ch" in (t9e.stdout + t9e.stderr),
          (t9e.stdout + t9e.stderr)[-300:])
    t9f = run(["src.train_rank", "--data", str(fake), "--ckpt", str(td / "ckpt" / "p9"), "--model", "policy", "--kata-rank-tower", "2",
               "--k", "2", "--batch-games", "8", "--steps", "2", "--workers", "0", "--val-frac", "0.2", "--val-games", "40"])
    check("--kata-rank-tower 只能和 --model kata 一起用", t9f.returncode != 0 and "kata-rank-tower" in (t9f.stdout + t9f.stderr))
    model9, ck9d = load_model(ck9 / "last.pt", torch.device("cpu"))
    check("load_model 依存檔建出有殘差塊的模型", model9.rank_tower is not None and int(ck9d["args"].get("kata_rank_tower")) == 2
          and len(model9.rank_tower.convs) == 2 and model9.rank_tower.out.in_channels == 8)
    model2, _ = load_model(ck2 / "last.pt", torch.device("cpu"))
    check("舊的存檔（沒有 kata_rank_tower）照常載入、沒有殘差塊", model2.rank_tower is None)
    dsk9 = PackedGoGames(fake, k=0, train=False).with_inputs("kata")
    mv9 = run_side(model9, dsk9, np.arange(6), torch.device("cpu"), 4, 0, syms=2, chunk=64)
    check("k09 每一手的細節算得出來", all(mv9[k].shape == (int(mv9["lengths"].sum()), 10) for k in ("lp", "lik", "top1", "ent"))
          and bool(np.isfinite(mv9["lik"]).all()))
    model, ckd = load_model(ck2 / "last.pt", torch.device("cpu"))
    tr = ckd["args"]
    check("存檔記了 kata 的設定、輸入是 59 個平面", tr.get("model") == "kata" and int(tr.get("in_ch")) == 59 and isinstance(tr.get("kata_config"), dict))
    dsk = PackedGoGames(fake, k=0, train=False).with_inputs(tr.get("model"))
    mv = run_side(model, dsk, np.arange(6), torch.device("cpu"), 4, 0, syms=2, chunk=64)
    check("每一手的細節算得出來（lp / lik / top1 / ent）", all(mv[k].shape == (int(mv["lengths"].sum()), 10) for k in ("lp", "lik", "top1", "ent"))
          and bool(np.isfinite(mv["lp"]).all()))
    print("\n== k07 的訓練流程 ==")
    ck7 = td / "ckpt" / "k7"
    b7 = [str(ck7) if a == str(ck) else a for a in base] + ["--kata-rank-input", "meta", "--kata-unfreeze", "-1", "--kata-lr-mult", "0.2"]
    t7 = run(b7 + ["--steps", "10"])
    check("k07：從 KataGo 的 .ckpt 開始、整個主幹一起練，訓練成功",
          t7.returncode == 0 and "等級從 KataGo 對局資訊入口進去" in t7.stdout and "一起練的區塊 2/2" in t7.stdout, (t7.stdout + t7.stderr)[-600:])
    t7b = run(b7 + ["--steps", "20"])
    check("k07 續訓", t7b.returncode == 0 and "[resume] 從 step 10" in t7b.stdout, (t7b.stdout + t7b.stderr)[-400:])
    t7c = run([a if a != "meta" else "head" for a in b7] + ["--steps", "30"])
    check("k07 的目錄改成 head 續訓會擋下來（模型架構不同）", t7c.returncode != 0 and "kata_rank_input" in (t7c.stdout + t7c.stderr),
          (t7c.stdout + t7c.stderr)[-300:])
    ck7b = td / "ckpt" / "k7b"
    t7d = run([str(ck7b) if a == str(ck7) else a for a in b7 if a not in ("--kata-ckpt", str(ck_path))]
              + ["--steps", "10", "--init-from", str(ck7 / "last.pt")])
    check("k07 第二段：新目錄 --init-from 接第一段", t7d.returncode == 0 and "[init] 權重來自" in t7d.stdout, (t7d.stdout + t7d.stderr)[-400:])
    t7e = run([str(td / "ckpt" / "k7x") if a == str(ck7) else a for a in b7 if a not in ("--kata-ckpt", str(ck_path))]
              + ["--steps", "10", "--init-from", str(ck2 / "last.pt")])
    check("k07 不能 --init-from k02 那種（head）的存檔", t7e.returncode != 0 and "kata_rank_input" in (t7e.stdout + t7e.stderr),
          (t7e.stdout + t7e.stderr)[-300:])
    t7f = run(["src.train_rank", "--data", str(fake), "--ckpt", str(td / "ckpt" / "p7"), "--model", "policy", "--kata-rank-input", "meta",
               "--k", "2", "--batch-games", "8", "--steps", "2", "--workers", "0", "--val-frac", "0.2", "--val-games", "40"])
    check("--kata-rank-input meta 只能和 --model kata 一起用", t7f.returncode != 0 and "kata-rank-input" in (t7f.stdout + t7f.stderr))
    model7, ck7d = load_model(ck7 / "last.pt", torch.device("cpu"))
    check("load_model 依存檔建出 k07", isinstance(model7, KataMetaRankNet) and ck7d["args"].get("kata_rank_input") == "meta")
    mv7 = run_side(model7, dsk, np.arange(6), torch.device("cpu"), 4, 0, syms=1, chunk=64)
    check("k07 每一手的細節算得出來、lp = log softmax(似然 − 平均)",
          all(mv7[k].shape == (int(mv7["lengths"].sum()), 10) for k in ("lp", "lik", "top1", "ent"))
          and bool(np.allclose(mv7["lp"], mv7["lik"] - np.log(np.exp(mv7["lik"]).sum(1, keepdims=True)), atol=1e-4)))
    old = run(["src.train_rank", "--data", str(fake), "--ckpt", str(td / "ckpt" / "p1"), "--model", "policy", "--k", "2", "--batch-games", "8",
               "--ch", "16", "--blocks", "1", "--steps", "10", "--eval-every", "10", "--save-every", "10", "--log-every", "10", "--workers", "0",
               "--val-frac", "0.2", "--val-games", "40", "--warmup", "2"])
    check("原本的 policy 模型照常訓練（沒被這次的修改影響）", old.returncode == 0 and "模型 policy" in old.stdout, (old.stdout + old.stderr)[-400:])


if __name__ == "__main__":
    main()
    print(f"\n{ok} passed, {len(fail)} failed")
    for f in fail:
        print("  -", f)
    sys.exit(1 if fail else 0)

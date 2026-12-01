"""對局配對的階層模型（v2026-11-15b，notebook 第 23 節，只用 CPU）：「對手是尺」。
v2026-11-16：--evidence 可以給好幾個主幹（每盤證據平均）。v2026-11-16b：--robust（對手的證據是重尾的，notebook 第 24 節）。

為什麼（docs/breakthrough/README.md）：同一位玩家的幾盤棋裡，
  * 目標玩家自己的落子帶著「整個人共用」的偏差（k02 保留玩家：共用 1.02 級、每盤獨立 1.07 級），盤數再多也平均不掉；
  * 對手每盤換一個人，對手的落子誤差大多每盤獨立（共用 0.81、每盤 1.40 級），盤數越多越準；
  * 只看自己的落子（文獻的做法）0.601、10 盤以後不再進步；只看對手的落子 0.704、20 盤還在往上。
線上對局通常和段位相近的人下，所以把「對手的等級」當成隱變數、用配對規則連到目標玩家：

  log P(r) = Σ_g log Σ_o K(o − r; δ_g) exp(τ_o · O_g(o))           對手：每盤一位、各自積分
           + log Σ_b p(b) exp(Σ_g τ_t · T_g(r + b))                  自己：整個人共用一個偏移 b，對 b 積分
           + c_r
  K = 寬 σ_m 的高斯配對核；讓先的棋（HD1）中心挪 δ_g（目標執黑 = 弱的一方 → +δ、執白 → −δ；級位、段位各一個 δ）。
  p(b) ∝ exp(−b² / 2σ_b²)，b ∈ {−3, …, +3}。參數只有 τ_t、τ_o、σ_b、σ_m、δ_級位、δ_段位 + 10 個截距。
T_g、O_g = 一個成員（k02）每盤的證據，用它 meta_tied_choice.json 裡目標／對手那幾個通道的權重組合。

參數在保留玩家上學（題目層級的對數似然，L-BFGS，float64）；平移（meta_shift 的 7 個純量）也在保留玩家上學。
驗證玩家完全沒參與，和「目前交的」（--baseline-member × N + --baseline-shift 還原）配對比較，
進步超過 --min-gain（預設 0.005）才寫 submission（--write-anyway 例外）。

  python -m src.meta_matchmaking --fit-feats meta/k02/feats_holdout__k02.npz --fit-choice meta/k02/meta_tied_choice.json \\
      --feats meta/k02/feats_val__k02.npz meta/k02/feats_test_public__k02.npz meta/k02/feats_test_private__k02.npz \\
      --baseline-member r06_choice r06_val r06_pub r06_priv ...（目前交的那幾個成員，順序和權重照那一次）\\
      --baseline-shift meta/shift_r06_r10_r11_k02/meta_shift_choice.json \\
      --out meta/mm_k02 --submission predictions/xxx.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np
import torch

from src.meta_blend import blend, log_softmax, member_logits, test_questions
from src.meta_shift import SCALARS, question_scalars, shift_bases
from src.meta_strength import apply, fit_theta, nll_of
from src.meta_tied import channels, fit_weights, per_player_se, predict, question_tensor, same_games, score
from src.rank_metric import LEVEL_ORDER, bayes_decision, make_questions

warnings.filterwarnings("ignore", message="Sparse invariant checks")
K = 10
SHIFTS = np.arange(-3, 4)          # 自己共用偏移 b 的範圍（級）
KYU_LEVELS = 4                     # D/C/B/A 每級 3 個級位；1D 起每級 1 段


def per_game(z, choice: dict):
    """每盤的證據：T（目標）、O（對手），各是 (盤, 10)；hd = +1 讓先且目標執黑、−1 讓先且目標執白、0 互先。"""
    F, cn = channels(z)
    if list(cn) != list(choice["channels"]):
        raise SystemExit("choice json 的證據種類和現在的程式不同")
    F = F / np.asarray(choice["std"])
    w = choice["best"]["weights"]
    T = sum(v * F[:, :, cn.index(c)] for c, v in w.items() if c.startswith("t_"))
    O = sum(v * F[:, :, cn.index(c)] for c, v in w.items() if c.startswith("o_"))
    if isinstance(T, int) or isinstance(O, int):
        raise SystemExit("choice json 的權重要同時有目標（t_）和對手（o_）的通道")
    names = [str(n) for n in z["names"]]
    X = np.asarray(z["X"])
    hd = (X[:, names.index("hd1")] > 0.5) * np.where(X[:, names.index("black")] > 0.5, 1.0, -1.0)
    return np.asarray(T, np.float64), np.asarray(O, np.float64), hd.astype(np.float64)


def pack(T, O, hd, qs):
    """盤層級的張量 + 題目×盤的稀疏矩陣（同一盤出現在好幾題裡只算一次）。"""
    rows = np.concatenate([np.full(len(q), i) for i, q in enumerate(qs)])
    cols = np.concatenate([np.asarray(q) for q in qs])
    A = torch.sparse_coo_tensor(np.vstack([rows, cols]), np.ones(len(rows)), (len(qs), len(T)), dtype=torch.float64).coalesce()
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64)  # noqa: E731
    return [f(T), f(O), f(hd), A]


class MatchmakingModel(torch.nn.Module):
    """robust=True（v2026-11-16b）：每盤對手的證據有 ε 的機率「沒有資訊」——
    opp_g(r) = log[(1 − ε) Σ_o K(o − r) softmax(τ_o O_g)(o)·10 + ε]。ε → 0 時和原本的模型給出一樣的後驗。
    k02 保留玩家上學到 ε ≈ 0.47、τ_o 變成約 2.3 倍：對手的證據是重尾的（一半的盤幾乎沒用、另一半比原本以為的準）。"""

    def __init__(self, hier: bool = True, mm: bool = True, hd: bool = True, robust: bool = False):
        super().__init__()
        self.hier, self.mm, self.hd, self.robust = hier, mm, hd, robust
        z = lambda v: torch.nn.Parameter(torch.tensor(float(v), dtype=torch.float64))  # noqa: E731
        if robust:                          # 起點取在 11/16 本機探索找到的解附近（從 0 開始 L-BFGS 也會到，只是慢）
            self.log_tau_t, self.log_tau_o = z(-0.9), z(-0.6)
            self.log_sigma_b, self.log_sigma_m = z(0.3), z(-0.4)
            self.delta_kyu, self.delta_dan = z(0.35), z(0.9)
            self.logit_eps_o = z(-1.0)
        else:
            self.log_tau_t, self.log_tau_o = z(0.0), z(0.0)
            self.log_sigma_b, self.log_sigma_m = z(0.0), z(0.0)
            self.delta_kyu, self.delta_dan = z(0.3), z(0.7)
        self.bias = torch.nn.Parameter(torch.zeros(K, dtype=torch.float64))

    def params(self) -> dict:
        with torch.no_grad():
            out = {"tau_t": float(torch.exp(self.log_tau_t)), "tau_o": float(torch.exp(self.log_tau_o)),
                   "sigma_b": float(torch.exp(self.log_sigma_b)), "sigma_m": float(torch.exp(self.log_sigma_m)),
                   "delta_kyu": float(self.delta_kyu), "delta_dan": float(self.delta_dan),
                   "bias": [float(x) for x in self.bias]}
            if self.robust:
                out["logit_eps_o"] = float(self.logit_eps_o)
                out["eps_o"] = float(torch.sigmoid(self.logit_eps_o))
            return out

    def forward(self, T, O, H, A):
        lv = torch.arange(K, dtype=torch.float64)
        tau_t, tau_o = torch.exp(self.log_tau_t), torch.exp(self.log_tau_o)
        if self.mm:
            delta = torch.where(lv < KYU_LEVELS, self.delta_kyu, self.delta_dan) if self.hd else torch.zeros(K, dtype=torch.float64)
            d = lv[None, :] - lv[:, None]                                    # [r, o] = o − r
            cen = H[:, None, None] * delta[None, :, None]                    # (盤, r, 1)
            logk = -0.5 * ((d[None] - cen) / torch.exp(self.log_sigma_m)) ** 2
            logk = logk - torch.logsumexp(logk, -1, keepdim=True)
            if self.robust:
                lo = torch.log_softmax(tau_o * O, -1) + float(np.log(K))      # 對 o 平均 = 1（「沒資訊」= 1）
                opp = torch.logsumexp(logk + lo[:, None, :], -1)
                e = torch.sigmoid(self.logit_eps_o)
                opp = torch.logaddexp(torch.log1p(-e) + opp, torch.log(e).expand_as(opp))
            else:
                opp = torch.logsumexp(logk + tau_o * O[:, None, :], -1)      # (盤, r)
        else:
            opp = tau_o * O
        own = tau_t * torch.sparse.mm(A, T)                                   # (題, 10)
        if self.hier:
            b = torch.tensor(SHIFTS, dtype=torch.float64)
            lp = -0.5 * (b / torch.exp(self.log_sigma_b)) ** 2
            lp = lp - torch.logsumexp(lp, 0)
            idx = (lv[:, None] + b[None, :]).clamp(0, K - 1).long()            # 超出邊界用邊上的等級
            own = torch.logsumexp(own[:, idx] + lp[None, None, :], -1)
        return torch.log_softmax(own + torch.sparse.mm(A, opp) + self.bias, -1)


def fit_model(data, lab, iters: int | None = None, **kw) -> MatchmakingModel:
    if iters is None:
        iters = 300 if kw.get("robust") else 200          # robust 多一個參數，收斂慢一點
    torch.manual_seed(0)
    m = MatchmakingModel(**kw)
    opt = torch.optim.LBFGS(m.parameters(), max_iter=iters, tolerance_grad=1e-9, tolerance_change=1e-12,
                            line_search_fn="strong_wolfe")
    y = torch.tensor(np.asarray(lab))

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.nll_loss(m(*data), y) + 1e-3 * (m.bias ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return m


def logits(m: MatchmakingModel, data) -> np.ndarray:
    with torch.no_grad():
        return m(*data).numpy()


def sub(data, rows):
    T, O, H, A = data
    return [T, O, H, torch.index_select(A, 0, torch.tensor(np.asarray(rows))).coalesce()]


def player_folds(players, folds: int, seed: int = 0) -> np.ndarray:
    up = np.unique(players)
    f = {p: i % folds for i, p in enumerate(np.random.default_rng(seed).permutation(up))}
    return np.array([f[p] for p in players])


def decide(L: np.ndarray) -> np.ndarray:
    p = np.exp(L - L.max(1, keepdims=True))
    return bayes_decision(p / p.sum(1, keepdims=True))


def model_from_params(pr: dict) -> MatchmakingModel:
    """mm_choice.json 存的參數 → 一模一樣的模型（重現上一次交的那一份用）。"""
    m = MatchmakingModel(robust="logit_eps_o" in pr)
    with torch.no_grad():
        if m.robust:
            m.logit_eps_o.fill_(float(pr["logit_eps_o"]))
        m.log_tau_t.fill_(float(np.log(pr["tau_t"])))
        m.log_tau_o.fill_(float(np.log(pr["tau_o"])))
        m.log_sigma_b.fill_(float(np.log(pr["sigma_b"])))
        m.log_sigma_m.fill_(float(np.log(pr["sigma_m"])))
        m.delta_kyu.fill_(float(pr["delta_kyu"]))
        m.delta_dan.fill_(float(pr["delta_dan"]))
        m.bias.copy_(torch.tensor(pr["bias"], dtype=torch.float64))
    return m


SPLITS = ("fit", "val", "pub", "priv")


def load_evidence(ev) -> list:
    """[(FIT, CHOICE, VAL, PUB, PRIV), ...] → [(choice dict, {split: path}), ...]。"""
    out = []
    for f, c, v, pu, pr in ev:
        out.append((json.loads(Path(c).read_text(encoding="utf-8")), dict(zip(SPLITS, map(Path, (f, v, pu, pr))))))
    return out


def evidence(ev, split: str):
    """幾個成員每盤證據的平均：T、O、hd，以及各成員的特徵檔（算平移的純量用）。各成員必須是同一批盤。"""
    zs = [np.load(paths[split]) for _, paths in ev]
    for z in zs[1:]:
        if split in ("fit", "val"):
            same_games(zs[0], z, f"--evidence 的 {split} 特徵")
        elif not (np.array_equal(zs[0]["player"], z["player"]) and np.array_equal(zs[0]["set_keys"], z["set_keys"])):
            raise SystemExit(f"--evidence 的 {split} 特徵不是同一批題目")
    parts = [per_game(z, c) for (c, _), z in zip(ev, zs)]
    for p in parts[1:]:
        if not np.array_equal(p[2], parts[0][2]):
            raise SystemExit(f"--evidence 的 {split} 特徵：各成員的讓先／執色不一致")
    T = np.mean([p[0] for p in parts], 0)
    O = np.mean([p[1] for p in parts], 0)
    return T, O, parts[0][2], zs


def mm_apply(m, ev, split, qs, use, w):
    T, O, hd, zs = evidence(ev, split)
    n = np.array([len(q) for q in qs], float)
    return apply(logits(m, pack(T, O, hd, qs)), shift_bases(question_scalars(zs, qs), use), n, 0.0, w)


def prev_evidence(rec: dict) -> list:
    if "evidence" in rec:
        return [tuple(e) for e in rec["evidence"]]
    return [(rec["fit_feats"], rec["fit_choice"], *rec["feats"])]       # v2026-11-15b 的格式（只有一個成員）


def main(argv=None):
    ap = argparse.ArgumentParser(description="對局配對的階層模型（對手是尺）")
    ap.add_argument("--evidence", nargs=5, action="append", default=[], metavar=("FIT", "CHOICE_JSON", "VAL", "PUB", "PRIV"),
                    help="一個成員的每盤證據：保留玩家特徵、meta_tied_choice.json、驗證／兩份測試特徵；給好幾個就平均（v2026-11-16）")
    ap.add_argument("--fit-feats", type=Path, default=None, help="（舊寫法，等於只有一個 --evidence）保留玩家的特徵檔")
    ap.add_argument("--fit-choice", type=Path, default=None, help="（舊寫法）這個成員的 meta_tied_choice.json")
    ap.add_argument("--feats", nargs=3, type=Path, default=None, metavar=("VAL", "PUB", "PRIV"), help="（舊寫法）驗證／測試特徵")
    ap.add_argument("--baseline-member", nargs=4, action="append", default=[], metavar=("CHOICE_JSON", "VAL", "PUB", "PRIV"),
                    help="目前交的那一份的成員（順序照那一次）")
    ap.add_argument("--baseline-shift", type=Path, default=None, help="目前交的那一份的 meta_shift_choice.json（合併權重 + 平移）")
    ap.add_argument("--baseline-mm", type=Path, default=None,
                    help="目前交的那一份是上一次的階層模型：它的 mm_choice.json（照存下來的參數原樣重現）")
    ap.add_argument("--robust", action="store_true",
                    help="（v2026-11-16b）每盤對手的證據有 ε 的機率沒有資訊（ε 在保留玩家上學）")
    ap.add_argument("--shift-l2", type=float, default=0.01)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-gain", type=float, default=0.005)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--submission", type=Path, default=None)
    ap.add_argument("--write-anyway", action="store_true")
    a = ap.parse_args(argv)
    ev_paths = [tuple(e) for e in a.evidence]
    if a.fit_feats is not None or a.fit_choice is not None or a.feats is not None:
        if a.fit_feats is None or a.fit_choice is None or a.feats is None:
            raise SystemExit("舊寫法要 --fit-feats、--fit-choice、--feats 三個一起給")
        ev_paths = [(str(a.fit_feats), str(a.fit_choice), *map(str, a.feats))] + ev_paths
    if not ev_paths:
        raise SystemExit("要給至少一個 --evidence（或舊寫法的 --fit-feats/--fit-choice/--feats）")
    if bool(a.baseline_member) == (a.baseline_mm is not None):
        raise SystemExit("「目前交的」要用 --baseline-member（合併版）或 --baseline-mm（上一次的階層模型）其中一種，才能配對比較")
    bs = json.loads(a.baseline_shift.read_text(encoding="utf-8")) if a.baseline_shift else None
    if bs is not None:
        if a.baseline_mm is not None:
            raise SystemExit("--baseline-shift 只能和 --baseline-member 一起用")
        if len(bs["members"]) != len(a.baseline_member):
            raise SystemExit(f"--baseline-shift 那一次有 {len(bs['members'])} 個成員，--baseline-member 給了 {len(a.baseline_member)} 個")
        if not bs.get("worth_it"):
            raise SystemExit("--baseline-shift 那一次判斷不值得換（沒有採用平移）：不要給 --baseline-shift")
        bwts = [float(x) for x in bs["weights"]]
        buse = [SCALARS.index(x) for x in bs["pick"]["scalars"]]
        bw = np.asarray(bs["pick"]["w"], float)
    else:
        bwts, buse, bw = [1.0] * len(a.baseline_member), None, None
    use = list(range(len(SCALARS)))           # 新模型的平移：7 個純量全用（和目前交的同一種）
    ev = load_evidence(ev_paths)
    cf = ev[0][0]

    # ---- 保留玩家：學參數（按玩家 5 折看誠實分數，再用全部學一次）----
    Tf, Of, hdf, zfs = evidence(ev, "fit")
    zf = zfs[0]
    qf, labf, pqf = make_questions(zf["player"], zf["y"].astype(int), 40, "test", seed=1)
    nf = np.array([len(q) for q in qf], float)
    df = pack(Tf, Of, hdf, qf)
    fold = player_folds(pqf, a.folds)
    F, cn = channels(zf)
    Fq = question_tensor(F / np.asarray(cf["std"]), qf)
    u = [cn.index(c) for c in cf["best"]["weights"]]
    beta = cf["best"]["beta"]
    Lcv, Llin = np.zeros((len(qf), K)), np.zeros((len(qf), K))
    for k in range(a.folds):
        tr, te = np.nonzero(fold != k)[0], np.nonzero(fold == k)[0]
        Lcv[te] = logits(fit_model(sub(df, tr), labf[tr], robust=a.robust), sub(df, te))
        Llin[te] = log_softmax(predict(Fq[te], nf[te], u, fit_weights(Fq[tr], labf[tr], nf[tr], u, beta, 0.001), beta))
    scv, slin = score(Lcv, labf), score(Llin, labf)
    print(f"成員 {len(ev)} 個 | 保留玩家 {len(np.unique(pqf))} 位 / {len(qf)} 題（按玩家 {a.folds} 折，都沒平移）："
          f"第一個成員的線性合併 {slin.mean():.4f}、階層模型 {scv.mean():.4f}（{scv.mean() - slin.mean():+.4f} ± {per_player_se(scv - slin, pqf):.4f}）")
    fit_cv_prev = None
    if a.baseline_mm is not None:                 # 保留玩家上也和上一次的設定比（同樣的折、重新學）
        prev = json.loads(a.baseline_mm.read_text(encoding="utf-8"))
        pev = load_evidence(prev_evidence(prev))
        prob = "logit_eps_o" in prev["params"]
        Tp, Op, hdp, zps = evidence(pev, "fit")
        same_games(zf, zps[0], "--baseline-mm 那一次的保留玩家特徵")
        dp = pack(Tp, Op, hdp, qf)
        Lp = np.zeros((len(qf), K))
        for k in range(a.folds):
            tr, te = np.nonzero(fold != k)[0], np.nonzero(fold == k)[0]
            Lp[te] = logits(fit_model(sub(dp, tr), labf[tr], robust=prob), sub(dp, te))
        sp = score(Lp, labf)
        fit_cv_prev = {"baseline_mm": float(sp.mean()), "gain": float(scv.mean() - sp.mean()), "se": per_player_se(scv - sp, pqf)}
        print(f"保留玩家：上一次的設定（同樣 {a.folds} 折重新學）{sp.mean():.4f} → 這次 {scv.mean():.4f}"
              f"（{fit_cv_prev['gain']:+.4f} ± {fit_cv_prev['se']:.4f}）")
    m = fit_model(df, labf, robust=a.robust)
    pr = m.params()
    print("參數：τ_t {tau_t:.3f}  τ_o {tau_o:.3f}  σ_b {sigma_b:.2f} 級  σ_m {sigma_m:.2f} 級  δ 級位 {delta_kyu:.2f}  δ 段位 {delta_dan:.2f}".format(**pr)
          + (f"  對手沒資訊的機率 ε {pr['eps_o']:.2f}" if a.robust else ""))
    Lh = logits(m, df)
    th = fit_theta(Lh, shift_bases(question_scalars(zfs, qf), use), nf, labf, 0.0, a.shift_l2)

    # ---- 驗證玩家：和目前交的配對比較 ----
    zv = np.load(ev[0][1]["val"])
    if np.isin(np.unique(pqf), np.unique(zv["player"])).any():
        raise SystemExit("保留玩家和驗證玩家有重疊")
    qv, labv, pqv = make_questions(zv["player"], zv["y"].astype(int), 80, "test", seed=int(zv["seed"]) + 1009)
    nv = np.array([len(q) for q in qv], float)
    if a.baseline_mm is not None:
        pm, pw = model_from_params(prev["params"]), np.asarray(prev["shift"]["w"], float)
        if not np.array_equal(np.load(pev[0][1]["val"])["games"], zv["games"]):
            raise SystemExit("--baseline-mm 那一次的驗證特徵和這次不是同一批盤")

        def baseline(split, qs):
            return mm_apply(pm, pev, split, qs, use, pw)
    else:
        bchoices = [json.loads(Path(c).read_text(encoding="utf-8")) for c, *_ in a.baseline_member]
        col = {"val": 1, "pub": 2, "priv": 3}
        for _, v, _, _ in a.baseline_member:
            same_games(zv, np.load(v), "--baseline-member 的驗證特徵")

        def baseline(split, qs):
            zb = [np.load(mem[col[split]]) for mem in a.baseline_member]
            n = np.array([len(q) for q in qs], float)
            Lb = blend([member_logits(c, z, qs) for c, z in zip(bchoices, zb)], bwts)
            if bw is not None:
                Lb = apply(Lb, shift_bases(question_scalars(zb, qs), buse), n, 0.0, bw)
            return Lb
    Lb = baseline("val", qv)
    Lnew = mm_apply(m, ev, "val", qv, use, th)
    s0, s1 = score(Lb, labv), score(Lnew, labv)
    gain, se = float(s1.mean() - s0.mean()), per_player_se(s1 - s0, pqv)
    worth = gain > a.min_gain
    print(f"驗證玩家 {len(np.unique(pqv))} 位 / {len(qv)} 題：目前交的 {s0.mean():.4f}、階層模型 + 平移 {s1.mean():.4f} → "
          f"{gain:+.4f} ± {se:.4f} → " + ("值得換" if worth else f"沒超過 {a.min_gain}，不建議換"))
    print("  每種盤數（新／目前）：" + "  ".join(f"{k} 盤 {s1[nv == k].mean():.3f}／{s0[nv == k].mean():.3f}" for k in (5, 10, 15, 20)))
    a.out.mkdir(parents=True, exist_ok=True)
    rec = {"params": pr, "shift": {"scalars": list(SCALARS), "l2": a.shift_l2, "w": th.tolist()},
           "fit_cv": {"linear": float(slin.mean()), "matchmaking": float(scv.mean()), "se": per_player_se(scv - slin, pqf),
                      "vs_baseline_mm": fit_cv_prev},
           "robust": bool(a.robust), "min_gain": a.min_gain,
           "eval": {"baseline": float(s0.mean()), "matchmaking": float(s1.mean()), "gain": gain, "gain_se": se,
                    "fit_nll": nll_of(Lh, labf)},
           "worth_it": bool(worth), "evidence": [list(e) for e in ev_paths],
           "fit_feats": ev_paths[0][0], "fit_choice": ev_paths[0][1], "feats": list(ev_paths[0][2:]),
           "baseline_members": [x[0] for x in a.baseline_member],
           "baseline_shift": None if a.baseline_shift is None else str(a.baseline_shift),
           "baseline_mm": None if a.baseline_mm is None else str(a.baseline_mm)}
    (a.out / "mm_choice.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已寫入 {a.out / 'mm_choice.json'}")

    if a.submission is None or not (worth or a.write_anyway):
        if a.submission is not None:
            print("沒有產生 submission；目前交的維持不變")
        return
    out_rows, changed = [], 0
    for split, name in (("pub", "public"), ("priv", "private")):
        zt = np.load(ev[0][1][split])
        qs, keys = test_questions(zt)
        d = decide(mm_apply(m, ev, split, qs, use, th))
        if a.baseline_mm is not None:
            zp = np.load(pev[0][1][split])
            if not (np.array_equal(zt["player"], zp["player"]) and np.array_equal(zt["set_keys"], zp["set_keys"])):
                raise SystemExit(f"{name}：--evidence 和 --baseline-mm 的測試特徵不是同一批題目")
        else:
            for mem in a.baseline_member:
                z = np.load(mem[{"pub": 2, "priv": 3}[split]])
                if not (np.array_equal(zt["player"], z["player"]) and np.array_equal(zt["set_keys"], z["set_keys"])):
                    raise SystemExit(f"{name}：--evidence 和 --baseline-member 的測試特徵不是同一批題目")
        changed += int((d != decide(baseline(split, qs))).sum())
        out_rows += [(k, LEVEL_ORDER[int(x)]) for k, x in zip(keys, d)]
        print(f"{name}：{len(qs)} 題")
    a.submission.parent.mkdir(parents=True, exist_ok=True)
    with a.submission.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["question_id", "pred_rank"])
        wr.writerows(out_rows)
    print(f"寫入 {a.submission}（{len(out_rows)} 題；和目前交的不同的有 {changed} 題）")


if __name__ == "__main__":
    main()

"""競賽評分指標，以及「對著指標做決策」的工具。

競賽二（棋力等級）計分：
    完全正確            -> 1
    差 1 級             -> 1/e ~= 0.3679
    其他                -> 0
    最終分數 = 所有樣本平均

競賽一（玩家辨識）計分：正解排在 Top-5 第 r 名 -> exp(-(r-1))，不在 Top-5 -> 0。

這個檔案有兩個實際會拉高名次的東西：
1. `bayes_decision`：softmax 機率出來後，不要直接 argmax。
   因為差 1 級也有 0.368 分，最佳決策是選「期望得分」最大的類別，
   也就是 argmax_c [ p(c) + 0.368 * (p(c-1) + p(c+1)) ]。
   這一步不需要重新訓練，通常就能白賺 1~3 個百分點。
2. `soft_targets`：訓練時把 ±1 鄰居也給一點目標機率，
   讓損失函數的形狀貼近評分函數，而不是逼模型去賭 Top-1。
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# 等級順序（由弱到強）。已對照官方資料集 README 確認：
#   D = 10~12 級, C = 7~9 級, B = 4~6 級, A = 1~3 級, 然後 1D ... 6D
# 注意級位是 **D 最弱、A 最強**（字母順序和強弱順序相反），
# 直覺很容易寫成 A/B/C/D 而排錯。「差 1 級」是定義在這個順序上的相鄰關係，
# 排錯分數就會系統性偏低。
LEVEL_ORDER = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
LEVEL_DESC = {
    "D": "10~12k", "C": "7~9k", "B": "4~6k", "A": "1~3k",
    "1D": "1段", "2D": "2段", "3D": "3段", "4D": "4段", "5D": "5段", "6D": "6段",
}
NUM_LEVELS = len(LEVEL_ORDER)
LEVEL_TO_ID = {name: i for i, name in enumerate(LEVEL_ORDER)}

NEIGHBOR_CREDIT = 1.0 / math.e  # 0.36788


def score_matrix(num_levels: int = NUM_LEVELS, credit: float = NEIGHBOR_CREDIT) -> np.ndarray:
    """S[true, pred] = 真實為 true、預測為 pred 時的得分。"""
    s = np.zeros((num_levels, num_levels), dtype=np.float64)
    for t in range(num_levels):
        s[t, t] = 1.0
        if t > 0:
            s[t, t - 1] = credit
        if t < num_levels - 1:
            s[t, t + 1] = credit
    return s


def strength_score(y_true: np.ndarray, y_pred: np.ndarray, credit: float = NEIGHBOR_CREDIT) -> float:
    """競賽二分數。"""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    diff = np.abs(y_true - y_pred)
    return float(np.mean(np.where(diff == 0, 1.0, np.where(diff == 1, credit, 0.0))))


def bayes_decision(prob: np.ndarray, credit: float = NEIGHBOR_CREDIT) -> np.ndarray:
    """在評分函數下期望得分最大的預測類別。

    prob: (..., num_levels) 機率（每列和為 1）。
    """
    prob = np.asarray(prob, dtype=np.float64)
    s = score_matrix(prob.shape[-1], credit)
    expected = prob @ s  # expected[..., pred]
    return np.argmax(expected, axis=-1)


def soft_targets(y: np.ndarray, num_levels: int = NUM_LEVELS,
                 credit: float = NEIGHBOR_CREDIT) -> np.ndarray:
    """把硬標籤轉成貼合評分函數的軟標籤（列正規化）。"""
    y = np.asarray(y).ravel()
    t = np.zeros((y.shape[0], num_levels), dtype=np.float32)
    rows = np.arange(y.shape[0])
    t[rows, y] = 1.0
    left = y - 1
    ok = left >= 0
    t[rows[ok], left[ok]] = credit
    right = y + 1
    ok = right < num_levels
    t[rows[ok], right[ok]] = credit
    t /= t.sum(axis=1, keepdims=True)
    return t


def simulate_question_score(game_logp: np.ndarray, player_of_game: np.ndarray,
                            label_of_game: np.ndarray, per_player: int = 8,
                            min_games: int = 5, max_games: int = 20, seed: int = 0):
    """用驗證集模擬官方測試題：「同一位玩家的 5~20 盤棋 -> 猜一個等級」。

    單盤分數會嚴重低估排行榜分數，因為測試題是 5~20 盤聚合。
    這裡對每位驗證玩家隨機組 per_player 題，每題抽 5~20 盤，
    log-prob 取平均 -> bayes 決策 -> 計分。固定 seed，所以不同 step
    之間的分數可以直接比較，也是挑 best.pt 的依據。

    回傳 (分數, 題數)。玩家盤數不足 min_games 的會被跳過。
    """
    game_logp = np.asarray(game_logp, dtype=np.float64)
    player_of_game = np.asarray(player_of_game)
    label_of_game = np.asarray(label_of_game)
    rng = np.random.default_rng(seed)
    order = np.argsort(player_of_game, kind="stable")
    pids, starts = np.unique(player_of_game[order], return_index=True)
    ends = np.append(starts[1:], order.size)
    preds, trues = [], []
    for pid, a, b in zip(pids, starts, ends):
        if pid < 0:
            continue
        idx = order[a:b]
        n_avail = idx.size
        if n_avail < min_games:
            continue
        hi = min(max_games, n_avail)
        for _ in range(per_player):
            n = int(rng.integers(min_games, hi + 1))
            pick = idx[rng.choice(n_avail, n, replace=False)]
            lp = game_logp[pick].mean(axis=0)
            prob = np.exp(lp - lp.max())
            prob /= prob.sum()
            preds.append(int(bayes_decision(prob[None])[0]))
            trues.append(int(label_of_game[idx[0]]))
    if not preds:
        return float("nan"), 0
    return strength_score(np.array(trues), np.array(preds)), len(preds)


def summarize_logp(lp: np.ndarray, y: np.ndarray, player_of_game: np.ndarray | None = None) -> dict:
    """每盤的 log-prob -> 訓練 eval、eval_rank 共用的那組分數。

    兩邊用同一個函數，eval_rank 用 k=8、不轉盤面時才會和訓練 log 的數字完全對得上。
    注意 simulate_question_score 的抽題和「盤的順序」有關：傳進來的順序要和訓練 eval 一樣
    （驗證集依盤號遞增）。
    """
    lp = np.asarray(lp, dtype=np.float64)
    y = np.asarray(y)
    p = np.exp(lp - lp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    pred_argmax = p.argmax(1)
    pred_bayes = bayes_decision(p)
    out = {
        "acc": float((pred_argmax == y).mean()),
        "score_argmax": strength_score(y, pred_argmax),
        "score_bayes": strength_score(y, pred_bayes),
        "mae": float(np.abs(pred_bayes - y).mean()),
        "score_question": float("nan"),
        "n_questions": 0,
    }
    if player_of_game is not None:
        sq, nq = simulate_question_score(lp, player_of_game, y)
        out["score_question"], out["n_questions"] = sq, nq
    return out


# ---------------------------------------------------------------------------
# 挑提交設定用的評估（eval_rank 的「換一組取樣」表、choose_submission 共用）
#
# 訓練時的模擬測試題（simulate_question_score）保持不變，r01 以來的分數才能直接比。
# 但它有兩個地方和真正的測試題不一樣，用來「決定要交哪一份」時要修正：
#   1. 盤數分布：訓練 eval 每題盤數在 5~20 均勻抽（平均約 12.5 盤）；
#      官方 2026-10-30 發佈的測試題（public、private 各 400 題）每題固定 5／10／15／20 盤、各 100 題。
#   2. 聚合的「信心」：每題把各盤 log 機率取平均再 softmax，5 盤和 20 盤的機率一樣尖。
#      但盤數越多、證據越多，機率應該越集中；這會影響「期望得分最大」的決策。
#      這裡用兩個參數調整：z = τ · n^β · 平均 log 機率（τ=1、β=0 就是原本的做法）。
#
# 測試題的盤數分布：官方 aicup2026_rank_prediction_tests_20261030.zip 的 num_games 欄實測
# （public、private 都是 5／10／15／20 盤各 100 題；同一題的棋全部同一執色）。
# v2026-11-04 以前用的是更早一版公開測試檔的分布（三成只有 5 盤、平均 8.1），已經不是現在的考法。
TEST_NUM_GAMES = {5: 100, 10: 100, 15: 100, 20: 100}
# 聚合溫度的候選值（v2026-10-23 起改用對數損失挑，格點可以細一點）
TAU_GRID = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
BETA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
# 交叉驗證的進步量超過這個值就採用校準（理由見 fit_aggregation 的說明）
CAL_MIN_GAIN = 0.001


def make_questions(player_of_game: np.ndarray, label_of_game: np.ndarray, per_player: int = 80,
                   n_dist: str = "test", min_games: int = 5, max_games: int = 20, seed: int = 0):
    """把驗證玩家的盤組成模擬測試題。

    回傳 (questions, labels, players)：questions 是每題的盤索引（list of arrays）。
    n_dist="test"：每題盤數照公開測試集的分布抽（玩家盤數不夠時取到他全部的盤）；
    n_dist="uniform"：5~20 均勻（和訓練時的模擬測試題一樣）。
    per_player 給大一點（預設 80 = 訓練 eval 的 10 倍），等於多次抽題取平均，分數比較穩。
    """
    if n_dist not in ("test", "uniform"):
        raise ValueError(f"n_dist 只能是 test 或 uniform，收到 {n_dist!r}")
    player_of_game = np.asarray(player_of_game)
    label_of_game = np.asarray(label_of_game)
    rng = np.random.default_rng(seed)
    ns = np.array(sorted(TEST_NUM_GAMES))
    pr = np.array([TEST_NUM_GAMES[n] for n in ns], dtype=np.float64)
    pr /= pr.sum()
    order = np.argsort(player_of_game, kind="stable")
    pids, starts = np.unique(player_of_game[order], return_index=True)
    ends = np.append(starts[1:], order.size)
    questions, labels, players = [], [], []
    for pid, a, b in zip(pids, starts, ends):
        if pid < 0:
            continue
        idx = order[a:b]
        n_avail = idx.size
        if n_avail < min_games:
            continue
        hi = min(max_games, n_avail)
        for _ in range(per_player):
            if n_dist == "test":
                n = min(int(rng.choice(ns, p=pr)), n_avail)
            else:
                n = int(rng.integers(min_games, hi + 1))
            questions.append(idx[rng.choice(n_avail, n, replace=False)])
            labels.append(int(label_of_game[idx[0]]))
            players.append(int(pid))
    return questions, np.array(labels), np.array(players)


def question_means(game_logp: np.ndarray, questions) -> tuple[np.ndarray, np.ndarray]:
    """每題的平均 log 機率 (題數, 類別數) 與盤數 (題數,)。"""
    game_logp = np.asarray(game_logp, dtype=np.float64)
    m = np.stack([game_logp[q].mean(axis=0) for q in questions])
    n = np.array([len(q) for q in questions], dtype=np.float64)
    return m, n


def aggregate_prob(mean_logp: np.ndarray, n_games, tau: float = 1.0, beta: float = 0.0) -> np.ndarray:
    """z = τ · n^β · 平均 log 機率 -> softmax。τ=1、β=0 與原本「平均後 softmax」完全相同。"""
    m = np.atleast_2d(np.asarray(mean_logp, dtype=np.float64))
    n = np.asarray(n_games, dtype=np.float64).reshape(-1, 1)
    z = tau * np.power(n, beta) * m
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def _scores(m, n, labels, tau, beta) -> np.ndarray:
    pred = bayes_decision(aggregate_prob(m, n, tau, beta))
    d = np.abs(pred - labels)
    return np.where(d == 0, 1.0, np.where(d == 1, NEIGHBOR_CREDIT, 0.0))


def _scores_and_nll(m, n, labels, tau, beta) -> tuple[np.ndarray, np.ndarray]:
    """每題的競賽分數，以及真實等級的對數損失（-log p）。"""
    p = aggregate_prob(m, n, tau, beta)
    d = np.abs(bayes_decision(p) - labels)
    score = np.where(d == 0, 1.0, np.where(d == 1, NEIGHBOR_CREDIT, 0.0))
    nll = -np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, None))
    return score, nll


def fit_aggregation(m: np.ndarray, n: np.ndarray, labels: np.ndarray, players: np.ndarray,
                    taus=TAU_GRID, betas=BETA_GRID, seed: int = 0, objective: str = "nll") -> dict:
    """在 (τ, β) 網格上挑聚合參數，並用「依玩家對半交叉驗證」估計真正的效果。

    挑參數：objective="nll"（預設）用對數損失——讓機率「校準」，期望得分決策才是最佳決策；
    對數損失是連續的，挑出來的參數比直接看競賽分數穩定得多。objective="score" 是舊做法。
    誠實的估計：A 半挑參數 -> B 半計分，B 半挑 -> A 半計分，兩半合起來是 score_cv；
    和不校準（τ=1、β=0）的 score_default 比。最後回傳的 τ、β 是用全部驗證玩家挑的。
    """
    if 1.0 not in taus or 0.0 not in betas:
        raise ValueError("網格必須包含不校準的 τ=1、β=0，才能和原本的做法比較")
    if objective not in ("nll", "score"):
        raise ValueError(f"objective 只能是 nll 或 score，收到 {objective!r}")
    labels = np.asarray(labels)
    players = np.asarray(players)
    grid = [(float(t), float(b)) for b in betas for t in taus]
    pairs = [_scores_and_nll(m, n, labels, t, b) for t, b in grid]
    table = np.stack([sc for sc, _ in pairs])                 # (參數組, 題) 競賽分數
    nll = np.stack([nl for _, nl in pairs])                   # (參數組, 題) 對數損失
    goal = -nll if objective == "nll" else table              # 越大越好
    rng = np.random.default_rng(seed)
    uniq = np.unique(players)
    half = set(rng.permutation(uniq)[: len(uniq) // 2].tolist())
    in_a = np.array([p in half for p in players])
    cv = np.zeros(labels.shape[0])
    for fit_mask, test_mask in ((in_a, ~in_a), (~in_a, in_a)):
        j = int(np.argmax(goal[:, fit_mask].mean(axis=1)))
        cv[test_mask] = table[j, test_mask]
    j = int(np.argmax(goal.mean(axis=1)))
    base = grid.index((1.0, 0.0))
    # 進步量的標準誤（同一位玩家的題目高度相關，所以以「玩家」為單位算）——只用來顯示
    diff = cv - table[base]
    per_player = np.array([diff[players == p].mean() for p in uniq])
    se = float(per_player.std(ddof=1) / np.sqrt(len(uniq))) if len(uniq) > 1 else float("inf")
    return {"tau": grid[j][0], "beta": grid[j][1],
            "score_fit": float(table[j].mean()),
            "score_cv": float(cv.mean()),
            "score_default": float(table[base].mean()),
            "nll_default": float(nll[base].mean()), "nll_fit": float(nll[j].mean()),
            "gain_se": se, "objective": objective}


def decision_metrics(game_logp: np.ndarray, y: np.ndarray, player_of_game: np.ndarray,
                     per_player: int = 80, seed: int = 0) -> dict:
    """挑提交設定用的一組分數（都用同一批題目，不同設定之間可以直接比）。

    score_bayes   單盤
    q_uniform     模擬測試題，盤數 5~20 均勻（和訓練 eval 同一種題型，但換了取樣、抽題取平均）
    q_test        模擬測試題，盤數照公開測試集分布（不校準）
    q_test_cal    同上，但用交叉驗證挑的聚合參數（誠實估計）；tau、beta 是建議值
    """
    game_logp = np.asarray(game_logp, dtype=np.float64)
    y = np.asarray(y)
    out = {"score_bayes": summarize_logp(game_logp, y)["score_bayes"]}
    qu, lu, _ = make_questions(player_of_game, y, per_player, "uniform", seed=seed)
    mu, nu = question_means(game_logp, qu)
    out["q_uniform"] = float(_scores(mu, nu, lu, 1.0, 0.0).mean())
    qt, lt, pt = make_questions(player_of_game, y, per_player, "test", seed=seed)
    mt, nt = question_means(game_logp, qt)
    fit = fit_aggregation(mt, nt, lt, pt, seed=seed)
    out["q_test"] = fit["score_default"]
    out["q_test_cal"] = fit["score_cv"]
    # 採用規則（v2026-10-23）：交叉驗證的進步量 > 0.001 就採用。
    # 交叉驗證的分數已經是「挑完參數之後」的誠實估計，二選一時選期望分數高的那個；
    # 0.001 只是擋掉幾乎沒差的情況。模擬（真的有效 / 本來就校準好）的結果：
    # 這個規則拿到 75～100% 的進步、從不明顯變差；舊的「超過 2 個標準誤」規則常放掉大半（docs/calibration_sim.py）。
    gain = fit["score_cv"] - fit["score_default"]
    out["use_cal"] = bool(gain > CAL_MIN_GAIN)
    out["cal_gain"], out["cal_gain_se"] = float(gain), fit["gain_se"]
    out["q_final"] = fit["score_cv"] if out["use_cal"] else fit["score_default"]
    out["tau"], out["beta"] = (fit["tau"], fit["beta"]) if out["use_cal"] else (1.0, 0.0)
    out["tau_fit"], out["beta_fit"] = fit["tau"], fit["beta"]
    out["nll_default"], out["nll_fit"] = fit["nll_default"], fit["nll_fit"]
    out["n_questions"] = len(qt)
    return out


def random_baseline(num_levels: int = NUM_LEVELS, credit: float = NEIGHBOR_CREDIT) -> float:
    """均勻亂猜的期望分數，用來判斷「有沒有真的學到東西」。"""
    s = score_matrix(num_levels, credit)
    return float(s.mean())


# ---------------------------------------------------------------------------
# 競賽一：Top-5 指數衰減
TOP5_DECAY = np.array([math.exp(-r) for r in range(5)])  # 1, .368, .135, .050, .018


def top5_decay_score(ranked_ids: np.ndarray, true_ids: np.ndarray) -> float:
    """ranked_ids: (n, >=5) 每列是由高到低排序的候選玩家 id。"""
    ranked_ids = np.asarray(ranked_ids)[:, :5]
    true_ids = np.asarray(true_ids).ravel()
    hit = ranked_ids == true_ids[:, None]
    per_row = (hit * TOP5_DECAY[None, :]).sum(axis=1)
    return float(per_row.mean())


if __name__ == "__main__":
    print("等級順序 :", " < ".join(f"{k}({LEVEL_DESC[k]})" for k in LEVEL_ORDER))
    print("官方 baseline 分數: 棋力 0.4631 / 玩家辨識 0.2845")
    print("亂猜基準 :", round(random_baseline(), 4))
    print("Top-5 衰減:", np.round(TOP5_DECAY, 4))
    # 示範：2 的機率最高但左右都是 0；4 機率略低但鄰居 5 很肥，期望得分反而高
    p = np.array([[0.0, 0.0, 0.34, 0.0, 0.32, 0.28, 0.0, 0.0, 0.0, 0.06]])
    print("argmax    :", int(p.argmax()), " bayes:", int(bayes_decision(p)[0]))

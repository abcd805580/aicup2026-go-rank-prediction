"""KataGo 網路的輸入特徵（v2026-11-12）：把我們的手數序列轉成 KataGo 的 22 個盤面平面 + 19 個全域數值。

為什麼自己寫：KataGo 官方的 Python 版（python/features.py + board.py）每個局面約 7.5 毫秒，
微調要餵上千萬個局面，資料端會拖住 A100。這裡用 numba 照官方程式逐行改寫，
`tests/test_kata_board.py` 用官方程式產生的答案逐格核對（含征子搜尋）。

只做「日本規則、對局進行中」會用到的部分（官方 Q&A：所有對局日本規則）：
  盤面平面（版本 15 的 22 個）
    0      盤內（全 1）
    1 / 2  輪到的人的子 / 對方的子
    3-5    棋串氣數 1 / 2 / 3（不分顏色）
    6      打劫禁著點
    9-13   前 5 手的位置（顏色必須交替，斷了就不再往前）
    14     現在被征死的子（1 氣逃不掉，或 2 氣但對方先下就征得死）
    15/16  上一個 / 上上個局面被征死的子
    17     征得死對方 2 氣棋串的下法
    7、8、18-21  日本規則對局中恆為 0
  全域數值（19 個）
    0-4    前 5 手是不是 pass
    5      輪到的人的貼目 / 20（數地規則要加上雙方手數差）
    9、10  1（數地、雙活不算目）；其餘 0

征子搜尋的每個判斷（含雙劫的特例、兩個氣不相鄰時的剪枝）都照官方 board.py 的 searchIsLadderCaptured，
因為預訓練的網路就是看這個定義長大的。

外部資源（報告要揭露）：KataGo（https://github.com/lightvector/KataGo，MIT 授權），本檔是其 python/features.py、
python/board.py（v1.15.3）相關段落的改寫。
"""

from __future__ import annotations

import numpy as np

from .go_board import C_PLANES, N, NEIGH, NN, PASS, STRIDE, make_planes, njit

KATA_BIN = 22
KATA_GLOBAL = 19
KATA_PLANES = C_PLANES + KATA_BIN + KATA_GLOBAL      # 我們的 18 + KataGo 22 + 全域 19（鋪成整張平面）= 59
MAX_DEPTH = 2 * NN                                    # 官方：arrSize = 盤面大小 x 2
MAX_MOVES = 96                                        # 一個節點最多幾個候選手（防守方：提子手 + 自己的氣）
W_ROWS = 12                                           # 暫存列：三組（標記、棋串、氣）+ 其他用途


def new_scratch():
    """征子搜尋用的暫存陣列（每個 worker 配一份，重複使用）。"""
    return (np.zeros((W_ROWS, NN), np.int32), np.zeros(2, np.int32),
            np.zeros((MAX_DEPTH + 2, NN), np.int8), np.full(MAX_DEPTH + 2, -1, np.int32),
            np.zeros((MAX_DEPTH + 2, MAX_MOVES), np.int32), np.zeros(MAX_DEPTH + 2, np.int32),
            np.zeros(MAX_DEPTH + 2, np.int32))


@njit(cache=True)
def _flood(board, neigh, start, W, gen, s):
    """走完 start 所在的棋串。回傳 (子數, 氣數)；子在 W[3s+1]、前幾個氣在 W[3s+2]。"""
    mark, stk, lib = W[3 * s], W[3 * s + 1], W[3 * s + 2]
    gen[0] += 1
    g = gen[0]
    color = board[start]
    stk[0] = start
    mark[start] = g
    n = 1
    head = 0
    libs = 0
    while head < n:
        cur = stk[head]
        head += 1
        for k in range(4):
            nb = neigh[cur, k]
            if nb < 0:
                continue
            v = board[nb]
            if v == 0:
                if mark[nb] != g:
                    mark[nb] = g
                    lib[libs] = nb
                    libs += 1
            elif v == color and mark[nb] != g:
                mark[nb] = g
                stk[n] = nb
                n += 1
    return n, libs


@njit(cache=True)
def _nlibs(board, neigh, loc, W, gen, s):
    if board[loc] == 0:
        return 0
    n, libs = _flood(board, neigh, loc, W, gen, s)
    return libs


@njit(cache=True)
def kplay(board, neigh, idx, color, W, gen):
    """落子（含提子、自殺整串移除）。回傳打劫禁著點，沒有就 -1。和 go_board.play_move 的盤面結果相同。"""
    if idx >= PASS or idx < 0:
        return -1
    board[idx] = color
    opp = 3 - color
    ncap = 0
    caploc = -1
    for k in range(4):
        nb = neigh[idx, k]
        if nb < 0:
            continue
        if board[nb] == opp:
            n, libs = _flood(board, neigh, nb, W, gen, 0)
            if libs == 0:
                for j in range(n):
                    board[W[1, j]] = 0
                ncap += n
                caploc = nb
    n, libs = _flood(board, neigh, idx, W, gen, 0)
    if libs == 0:
        for j in range(n):
            board[W[1, j]] = 0
        return -1
    if ncap == 1 and n == 1 and libs == 1:
        return caploc
    return -1


@njit(cache=True)
def _legal(board, neigh, p, loc, ko, W, gen):
    """官方 would_be_legal：空點、不是單子自殺、不是打劫禁著點（多子自殺算合法）。"""
    if loc < 0 or loc >= PASS or board[loc] != 0:
        return False
    opp = 3 - p
    ok = False
    for k in range(4):
        nb = neigh[loc, k]
        if nb < 0:
            continue
        v = board[nb]
        if v == 0 or v == p:
            ok = True
        elif v == opp and _nlibs(board, neigh, nb, W, gen, 1) == 1:
            ok = True
    if not ok:
        return False
    return loc != ko


@njit(cache=True)
def _immediate_libs(board, neigh, loc):
    c = 0
    for k in range(4):
        nb = neigh[loc, k]
        if nb >= 0 and board[nb] == 0:
            c += 1
    return c


@njit(cache=True)
def _adjacent(neigh, a, b):
    for k in range(4):
        if neigh[a, k] == b:
            return True
    return False


@njit(cache=True)
def _conn_libs(board, neigh, loc, pla, W, gen):
    c = 0.0
    for k in range(4):
        nb = neigh[loc, k]
        if nb >= 0 and board[nb] == pla:
            v = _nlibs(board, neigh, nb, W, gen, 1) - 1.5
            if v > 0:
                c += v
    return c


@njit(cache=True)
def _ko_capture(board, neigh, loc, pla, W, gen):
    """官方 wouldBeKoCapture：pla 下在 loc 會不會是提劫。"""
    if board[loc] != 0:
        return False
    opp = 3 - pla
    cap = -1
    for k in range(4):
        nb = neigh[loc, k]
        if nb < 0:
            continue
        if board[nb] != opp:
            return False
        if _nlibs(board, neigh, nb, W, gen, 1) == 1:
            if cap >= 0:
                return False
            cap = nb
    if cap < 0:
        return False
    n, libs = _flood(board, neigh, cap, W, gen, 1)
    return n == 1


@njit(cache=True)
def _libs_after_play(board, neigh, pla, loc, max_libs, W, gen):
    """官方 get_liberties_after_play：pla 下在 loc 之後那串有幾氣（到 max_libs 就停）。"""
    opp = 3 - pla
    gen[0] += 1
    gl = gen[0]          # 已算過的氣：W[6]
    gen[0] += 1
    gc = gen[0]          # 會被提掉的子：W[7]
    gen[0] += 1
    gw = gen[0]          # 已走過的己方棋串：W[8]
    nl = 0
    for k in range(4):
        adj = neigh[loc, k]
        if adj < 0:
            continue
        if board[adj] == 0:
            W[6, adj] = gl
            nl += 1
            if nl >= max_libs:
                return max_libs
        elif board[adj] == opp:
            n, l = _flood(board, neigh, adj, W, gen, 1)
            if l == 1:
                W[6, adj] = gl
                nl += 1
                if nl >= max_libs:
                    return max_libs
                for j in range(n):
                    W[7, W[4, j]] = gc
    for k in range(4):
        adj = neigh[loc, k]
        if adj < 0 or board[adj] != pla or W[8, adj] == gw:
            continue
        n, l = _flood(board, neigh, adj, W, gen, 1)
        for j in range(n):
            s = W[4, j]
            W[8, s] = gw
            for kk in range(4):
                pl = neigh[s, kk]
                if pl < 0 or pl == loc:
                    continue
                if (board[pl] == 0 or (board[pl] == opp and W[7, pl] == gc)) and W[6, pl] != gl:
                    W[6, pl] = gl
                    nl += 1
                    if nl >= max_libs:
                        return max_libs
    return nl


@njit(cache=True)
def _has_lib_gaining_captures(board, neigh, loc, W, gen):
    """loc 那串旁邊有沒有只剩 1 氣的對方棋串。"""
    opp = 3 - board[loc]
    n, libs = _flood(board, neigh, loc, W, gen, 0)
    for j in range(n):
        s = W[1, j]
        for k in range(4):
            nb = neigh[s, k]
            if nb >= 0 and board[nb] == opp and _nlibs(board, neigh, nb, W, gen, 1) == 1:
                return True
    return False


@njit(cache=True)
def ladder_captured(board0, neigh, loc, W, gen, SB, SK, ML, MN, MC):
    """官方 searchIsLadderCaptured(loc, defenderFirst=True)：loc 那串只剩 1 氣、輪它下，逃得掉嗎？逃不掉回傳 True。

    防守方在根節點不受打劫禁著點限制（官方：assume all kos work for the defender）。
    """
    if board0[loc] == 0:
        return False
    pla = board0[loc]
    opp = 3 - pla
    if _nlibs(board0, neigh, loc, W, gen, 0) > 1:
        return False
    SB[0, :] = board0
    SK[0] = -1
    MC[0] = -1
    MN[0] = 0
    si = 0
    ret = False
    while True:
        if si <= -1:
            return ret
        is_def = (si % 2) == 0
        b = SB[si]
        if MC[si] == -1:
            libs = _nlibs(b, neigh, loc, W, gen, 0)
            if (not is_def) and libs <= 1:
                ret = True
                si -= 1
                continue
            if (not is_def) and libs >= 3:
                ret = False
                si -= 1
                continue
            if is_def and libs >= 2:
                ret = False
                si -= 1
                continue
            if is_def and SK[si] != -1:
                ret = False
                si -= 1
                continue
            nm = 0
            if is_def:
                # 先放「提掉旁邊 1 氣的對方棋串」的手，再放自己的氣
                n, l = _flood(b, neigh, loc, W, gen, 0)
                for j in range(n):
                    W[9, j] = W[1, j]
                for j in range(n):
                    s = W[9, j]
                    for k in range(4):
                        nb = neigh[s, k]
                        if nb >= 0 and b[nb] == opp:
                            n2, l2 = _flood(b, neigh, nb, W, gen, 1)
                            if l2 == 1:
                                m = W[5, 0]
                                dup = False
                                for q in range(nm):
                                    if ML[si, q] == m:
                                        dup = True
                                if not dup and nm < MAX_MOVES:
                                    ML[si, nm] = m
                                    nm += 1
                n, l = _flood(b, neigh, loc, W, gen, 0)
                for j in range(l):
                    m = W[2, j]
                    dup = False
                    for q in range(nm):
                        if ML[si, q] == m:
                            dup = True
                    if not dup and nm < MAX_MOVES:
                        ML[si, nm] = m
                        nm += 1
            else:
                n, l = _flood(b, neigh, loc, W, gen, 0)          # 這裡一定是 2 氣
                move0 = W[2, 0]
                move1 = W[2, 1]
                ML[si, 0] = move0
                ML[si, 1] = move1
                nm = 2
                libs0 = _immediate_libs(b, neigh, move0)
                libs1 = _immediate_libs(b, neigh, move1)
                # 雙劫死：兩個氣都是劫口、接回去也不長氣、而且有對方的子正被叫吃 → 視為征死
                if libs0 == 0 and libs1 == 0 and _ko_capture(b, neigh, move0, opp, W, gen) \
                        and _ko_capture(b, neigh, move1, opp, W, gen):
                    if _libs_after_play(b, neigh, pla, move0, 3, W, gen) <= 2 \
                            and _libs_after_play(b, neigh, pla, move1, 3, W, gen) <= 2:
                        if _has_lib_gaining_captures(b, neigh, loc, W, gen):
                            ret = True
                            si -= 1
                            continue
                if not _adjacent(neigh, move0, move1):
                    if libs0 >= 3 and libs1 >= 3:
                        ret = False
                        si -= 1
                        continue
                    elif libs0 >= 3:
                        nm = 1
                    elif libs1 >= 3:
                        ML[si, 0] = move1
                        nm = 1
                if nm > 1:
                    f0 = libs0 + _conn_libs(b, neigh, move0, pla, W, gen)
                    f1 = libs1 + _conn_libs(b, neigh, move1, pla, W, gen)
                    if f1 > f0:
                        ML[si, 0] = move1
                        ML[si, 1] = move0
            MN[si] = nm
            MC[si] = 0
        else:
            if is_def and not ret:
                si -= 1
                continue
            if (not is_def) and ret:
                si -= 1
                continue
            MC[si] += 1
        if MC[si] >= MN[si]:
            ret = is_def
            si -= 1
            continue
        move = ML[si, MC[si]]
        p = pla if is_def else opp
        if not _legal(b, neigh, p, move, SK[si], W, gen):
            ret = is_def
            continue
        if si + 1 >= MAX_DEPTH:           # 官方的堆疊也只有這麼深；真的碰到就當作征不死
            return False
        SB[si + 1, :] = b
        SK[si + 1] = kplay(SB[si + 1], neigh, move, p, W, gen)
        si += 1
        MC[si] = -1
        MN[si] = 0


@njit(cache=True)
def ladder_maps(board, neigh, ko, W, gen, SB, SK, ML, MN, MC, lad, work):
    """官方 iterLadders：lad[i] = 1 表示 i 上的子被征死；work[c-1, m] = 1 表示下在 m 可以征死顏色 c 的 2 氣棋串。"""
    lad[:] = 0
    work[:, :] = 0
    gen[1] += 1
    gv = gen[1]
    tmp = np.empty(NN, np.int8)
    for i in range(NN):
        c = board[i]
        if c == 0 or W[10, i] == gv:
            continue
        n, libs = _flood(board, neigh, i, W, gen, 0)
        for j in range(n):
            W[11, j] = W[1, j]
            W[10, W[1, j]] = gv
        if libs != 1 and libs != 2:
            continue
        laddered = False
        if libs == 1:
            laddered = ladder_captured(board, neigh, i, W, gen, SB, SK, ML, MN, MC)
        else:
            m0 = W[2, 0]
            m1 = W[2, 1]
            opp = 3 - c
            for m in (m0, m1):
                if _legal(board, neigh, opp, m, ko, W, gen):
                    tmp[:] = board
                    kplay(tmp, neigh, m, opp, W, gen)
                    if ladder_captured(tmp, neigh, i, W, gen, SB, SK, ML, MN, MC):
                        laddered = True
                        work[c - 1, m] = 1
        if laddered:
            for j in range(n):
                lad[W[11, j]] = 1


@njit(cache=True)
def kata_planes(board, neigh, ko, pla, moves, t, lad0, work0, lad1, lad2, komi, nb_moves, nw_moves, W, gen, out):
    """填 out[(22 + 19), 361]：前 22 列是盤面平面，後 19 列是全域數值（整列同一個值）。

    board / ko：下第 t 手之前的局面與打劫禁著點；pla：下第 t 手的人；moves：整盤的手數序列（只看 t 之前）。
    lad0、work0：這個局面的征子；lad1、lad2：上一個、上上個局面的征子。
    """
    out[:, :] = 0.0
    opp = 3 - pla
    gen[1] += 1
    gv = gen[1]
    for i in range(NN):
        out[0, i] = 1.0
        c = board[i]
        if c == 0:
            continue
        if c == pla:
            out[1, i] = 1.0
        else:
            out[2, i] = 1.0
        if W[10, i] != gv:
            n, libs = _flood(board, neigh, i, W, gen, 0)
            for j in range(n):
                s = W[1, j]
                W[10, s] = gv
                if 1 <= libs <= 3:
                    out[2 + libs, s] = 1.0
    if ko >= 0:
        out[6, ko] = 1.0
    # 前 5 手：顏色要一路交替（對方、自己、對方、自己、對方），不交替就停
    want = opp
    for h in range(5):
        j = t - 1 - h
        if j < 0:
            break
        v = moves[j]
        if v // STRIDE + 1 != want:
            break
        idx = v % STRIDE
        if idx < PASS:
            out[9 + h, idx] = 1.0
        else:
            for i in range(NN):
                out[KATA_BIN + h, i] = 1.0
        want = 3 - want
    for i in range(NN):
        if lad0[i]:
            out[14, i] = 1.0
        if lad1[i]:
            out[15, i] = 1.0
        if lad2[i]:
            out[16, i] = 1.0
        if work0[opp - 1, i]:
            out[17, i] = 1.0
    wk = komi + nb_moves - nw_moves                  # 數地規則：白的貼目要加上雙方已下手數的差
    self_komi = wk if pla == 2 else -wk
    if self_komi > NN + 1:
        self_komi = NN + 1
    if self_komi < -NN - 1:
        self_komi = -NN - 1
    g5 = self_komi / 20.0
    for i in range(NN):
        out[KATA_BIN + 5, i] = g5
        out[KATA_BIN + 9, i] = 1.0
        out[KATA_BIN + 10, i] = 1.0


@njit(cache=True)
def _replay_kata(moves, neigh, sample_plies, komi, with_ours, W, gen, SB, SK, ML, MN, MC):
    K = sample_plies.shape[0]
    T = moves.shape[0]
    base = C_PLANES if with_ours else 0
    out = np.zeros((K, base + KATA_BIN + KATA_GLOBAL, NN), np.float32)
    board = np.zeros(NN, np.int8)
    hist = np.full(4, -1, np.int32)
    # 最近三個局面（0 = 現在、1 = 上一個、2 = 上上個）的盤面、禁著點、征子（要用到才算）
    B = np.zeros((3, NN), np.int8)
    KO = np.full(3, -1, np.int32)
    LAD = np.zeros((3, NN), np.uint8)
    WORK = np.zeros((3, 2, NN), np.uint8)
    have = np.zeros(3, np.uint8)
    ko = -1
    nb_moves = 0
    nw_moves = 0
    ki = 0
    for t in range(T):
        v = moves[t]
        idx = v % STRIDE
        color = v // STRIDE + 1
        if ki < K and sample_plies[ki] == t:
            B[0, :] = board
            KO[0] = ko
            for s in range(3):
                if s > t:                 # 第 0、1 手沒有更早的局面：官方用最早的那個局面代替
                    LAD[s, :] = LAD[s - 1, :]
                    continue
                if have[s] == 0:
                    ladder_maps(B[s], neigh, KO[s], W, gen, SB, SK, ML, MN, MC, LAD[s], WORK[s])
                    have[s] = 1
            while ki < K and sample_plies[ki] == t:
                if with_ours:
                    out[ki, :C_PLANES, :] = make_planes(board, neigh, color, hist, idx, t).reshape(C_PLANES, NN)
                kata_planes(board, neigh, ko, color, moves, t, LAD[0], WORK[0], LAD[1], LAD[2], komi,
                            nb_moves, nw_moves, W, gen, out[ki, base:, :])
                ki += 1
        # 往下一個局面：三個槽位往後移
        B[2, :] = B[1, :]
        KO[2] = KO[1]
        LAD[2, :] = LAD[1, :]
        have[2] = have[1]
        B[1, :] = board
        KO[1] = ko
        LAD[1, :] = LAD[0, :]
        WORK[1, :, :] = WORK[0, :, :]
        have[1] = have[0]
        have[0] = 0
        ko = kplay(board, neigh, idx, color, W, gen)
        if idx < PASS:
            if color == 1:
                nb_moves += 1
            else:
                nw_moves += 1
        hist[3] = hist[2]
        hist[2] = hist[1]
        hist[1] = hist[0]
        hist[0] = idx if idx < PASS else -1
    return out


_SCRATCH = None


def replay_and_sample_kata(moves: np.ndarray, sample_plies: np.ndarray, komi: float, with_ours: bool = True) -> np.ndarray:
    """重播一盤棋，在指定手數上取樣。回傳 float32[K, 59, 19, 19]（with_ours=False 時只有後 41 個）。

    前 18 個平面和 go_board.replay_and_sample 完全一樣；接著 KataGo 的 22 個盤面平面、19 個全域數值（鋪成整張）。
    sample_plies 必須遞增。
    """
    global _SCRATCH
    if _SCRATCH is None:
        _SCRATCH = new_scratch()
    W, gen, SB, SK, ML, MN, MC = _SCRATCH
    out = _replay_kata(np.ascontiguousarray(moves, dtype=np.int16), NEIGH, np.ascontiguousarray(sample_plies, dtype=np.int32),
                       float(komi), bool(with_ours), W, gen, SB, SK, ML, MN, MC)
    return out.reshape(out.shape[0], out.shape[1], N, N)


def komi_for(hd: int) -> float:
    """官方 Q&A：互先貼 6.5 目；讓先（HD1）與讓子棋不貼目。"""
    return 6.5 if int(hd) == 0 else 0.0

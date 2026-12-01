"""19x19 圍棋盤面模擬（含提子）與特徵平面生成。

設計重點
--------
* 棋譜在磁碟上只存「手數序列」，盤面與特徵平面一律在訓練時即時生成。
  1M 盤 x ~200 手 x 2 bytes ~= 400MB，可整份塞進 RAM；
  若把特徵平面預先算好存檔則會膨脹到數十 TB，完全不可行。
* 每一手用一個 int16 編碼，同時帶顏色：
      val = idx + 362 * (color - 1)     # color: 1=黑, 2=白
      idx: 0..360 為盤上座標 (r*19+c)，361 = pass
  所以 val 範圍 0..723，仍在 int16 內，也不需要依賴「黑先、顏色交替」
  這個在讓子棋/有 pass 的棋譜上會壞掉的假設。
* 有 numba 就用 numba（快 50~100 倍），沒有就退回純 Python，
  功能相同只是慢，方便在沒有 numba 的環境先驗證正確性。
"""

import numpy as np

try:  # pragma: no cover
    from numba import njit

    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        def deco(fn):
            return fn

        if args and callable(args[0]):
            return args[0]
        return deco


N = 19
NN = N * N
PASS = NN          # 361
STRIDE = NN + 1    # 362，編碼顏色用
C_PLANES = 18


def _build_neighbors() -> np.ndarray:
    neigh = -np.ones((NN, 4), dtype=np.int16)
    for r in range(N):
        for c in range(N):
            i = r * N + c
            k = 0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < N and 0 <= cc < N:
                    neigh[i, k] = rr * N + cc
                    k += 1
    return neigh


NEIGH = _build_neighbors()


def encode(idx: int, color: int) -> int:
    """(座標, 顏色) -> int16 編碼。color 1=黑 2=白。"""
    return int(idx) + STRIDE * (int(color) - 1)


def decode(val: int):
    """int16 編碼 -> (座標, 顏色)。"""
    v = int(val)
    return v % STRIDE, v // STRIDE + 1


@njit(cache=True)
def _group_libs(board, neigh, start):
    """回傳 (該子所屬棋串的所有座標, 相異氣數)。"""
    color = board[start]
    stones = np.empty(NN, np.int16)
    inq = np.zeros(NN, np.uint8)
    libseen = np.zeros(NN, np.uint8)
    stones[0] = start
    inq[start] = 1
    n = 1
    head = 0
    libs = 0
    while head < n:
        cur = stones[head]
        head += 1
        for k in range(4):
            nb = neigh[cur, k]
            if nb < 0:
                continue
            v = board[nb]
            if v == 0:
                if libseen[nb] == 0:
                    libseen[nb] = 1
                    libs += 1
            elif v == color and inq[nb] == 0:
                inq[nb] = 1
                stones[n] = nb
                n += 1
    return stones[:n].copy(), libs


@njit(cache=True)
def play_move(board, neigh, idx, color):
    """落子並處理提子（含自殺手的防呆）。回傳提子數。"""
    if idx >= PASS or idx < 0:
        return 0
    board[idx] = color
    opp = 3 - color
    ncap = 0
    for k in range(4):
        nb = neigh[idx, k]
        if nb < 0:
            continue
        if board[nb] == opp:
            stones, libs = _group_libs(board, neigh, nb)
            if libs == 0:
                for j in range(stones.shape[0]):
                    board[stones[j]] = 0
                ncap += stones.shape[0]
    stones, libs = _group_libs(board, neigh, idx)
    if libs == 0:  # 自殺手：正常棋譜不該出現，出現就整串移除以免盤面壞掉
        for j in range(stones.shape[0]):
            board[stones[j]] = 0
    return ncap


@njit(cache=True)
def liberty_map(board, neigh):
    """每個子填上所屬棋串的氣數（>=4 一律記 4），空點為 0。"""
    out = np.zeros(NN, np.uint8)
    done = np.zeros(NN, np.uint8)
    for i in range(NN):
        if board[i] != 0 and done[i] == 0:
            stones, libs = _group_libs(board, neigh, i)
            v = 4 if libs > 4 else libs
            for j in range(stones.shape[0]):
                out[stones[j]] = v
                done[stones[j]] = 1
    return out


@njit(cache=True)
def make_planes(board, neigh, color, hist, played, ply):
    """生成 (C_PLANES, 19, 19) 特徵平面。

    平面配置
      0      我方子（color 視角）
      1      對方子
      2      空點
      3-6    我方棋串氣數 1 / 2 / 3 / >=4
      7-10   對方棋串氣數 1 / 2 / 3 / >=4
      11     「這一手」的位置  <-- 關鍵：模型判斷的是「這個局面下走這一手，像幾段」
      12-15  前 4 手的位置（12 最近）
      16     常數 1（邊界感知）
      17     手數進度 ply/300（截到 1）

    hist: int32[4]，前 4 手座標，-1 表示無，PASS 也記 -1。
    """
    p = np.zeros((C_PLANES, NN), np.float32)
    lib = liberty_map(board, neigh)
    opp = 3 - color
    for i in range(NN):
        v = board[i]
        if v == color:
            p[0, i] = 1.0
            if lib[i] > 0:
                p[2 + lib[i], i] = 1.0
        elif v == opp:
            p[1, i] = 1.0
            if lib[i] > 0:
                p[6 + lib[i], i] = 1.0
        else:
            p[2, i] = 1.0
    if 0 <= played < PASS:
        p[11, played] = 1.0
    for h in range(4):
        m = hist[h]
        if 0 <= m < PASS:
            p[12 + h, m] = 1.0
    prog = ply / 300.0
    if prog > 1.0:
        prog = 1.0
    for i in range(NN):
        p[16, i] = 1.0
        p[17, i] = prog
    return p.reshape(C_PLANES, N, N)


@njit(cache=True)
def replay_and_sample(moves, neigh, sample_plies):
    """重播一盤棋，在指定手數上取樣特徵平面。

    moves: int16[T]，本模組的顏色編碼。
    sample_plies: int32[K]，**必須遞增排序**。
    回傳 float32[K, C_PLANES, 19, 19]。

    一次重播取 K 個樣本，比「一個樣本重播一次」省 K 倍時間，
    這是整條資料管線的吞吐關鍵。
    """
    K = sample_plies.shape[0]
    out = np.zeros((K, C_PLANES, N, N), np.float32)
    board = np.zeros(NN, np.int8)
    hist = np.full(4, -1, np.int32)
    ki = 0
    T = moves.shape[0]
    for t in range(T):
        v = moves[t]
        idx = v % STRIDE
        color = v // STRIDE + 1
        while ki < K and sample_plies[ki] == t:
            out[ki] = make_planes(board, neigh, color, hist, idx, t)
            ki += 1
        play_move(board, neigh, idx, color)
        hist[3] = hist[2]
        hist[2] = hist[1]
        hist[1] = hist[0]
        hist[0] = idx if idx < PASS else -1
    return out


@njit(cache=True)
def final_board(moves, neigh):
    """重播到終局，回傳 int8[361] 盤面。除錯與資料檢查用。"""
    board = np.zeros(NN, np.int8)
    for t in range(moves.shape[0]):
        v = moves[t]
        play_move(board, neigh, v % STRIDE, v // STRIDE + 1)
    return board


def colors_of(moves: np.ndarray) -> np.ndarray:
    """向量化取出每一手的顏色（1/2）。"""
    return (np.asarray(moves) // STRIDE + 1).astype(np.int8)


def coords_of(moves: np.ndarray) -> np.ndarray:
    """向量化取出每一手的座標（0..361）。"""
    return (np.asarray(moves) % STRIDE).astype(np.int16)


# ---------------------------------------------------------------------------
# 讓子棋（官方 Q&A 2026-10-22，Q13）：HD[2]～HD[9] 的棋譜
#   * 讓子石沒有記錄在棋譜裡，要自己補上（標準星位，下表）
#   * 著手的 B/W 標記與實際相反：標成 B 的第一手其實是白棋（上手）下的
# 這裡把這種棋譜還原成「實際顏色 + 開局先擺讓子石」，讓子石用「黑子、白 pass」交錯放，
# 黑白交替的順序才不會亂（之後第一手真正的著手是白棋）。

def _sgf_idx(s: str) -> int:
    return (ord(s[1]) - 97) * N + (ord(s[0]) - 97)


HANDICAP_STONES = {
    2: ["pd", "dp"],
    3: ["pd", "dp", "dd"],
    4: ["pd", "dp", "dd", "pp"],
    5: ["pd", "dp", "dd", "pp", "jj"],
    6: ["pd", "dp", "dd", "pp", "dj", "pj"],
    7: ["pd", "dp", "dd", "pp", "dj", "pj", "jj"],
    8: ["pd", "dp", "dd", "pp", "dj", "pj", "jd", "jp"],
    9: ["pd", "dp", "dd", "pp", "dj", "pj", "jd", "jp", "jj"],
}
HANDICAP_IDX = {h: [_sgf_idx(s) for s in v] for h, v in HANDICAP_STONES.items()}


def handicap_prefix(h: int) -> np.ndarray:
    """讓 h 子的開局：黑子、白 pass、黑子、…、黑子（共 2h-1 手）。h < 2 回傳空陣列。"""
    if h < 2:
        return np.zeros(0, np.int16)
    out = []
    for i, idx in enumerate(HANDICAP_IDX[min(int(h), 9)]):
        if i:
            out.append(encode(PASS, 2))
        out.append(encode(idx, 1))
    return np.asarray(out, np.int16)


def swap_colors(moves: np.ndarray) -> np.ndarray:
    """黑白對調（座標不變）。"""
    m = np.asarray(moves).astype(np.int32)
    return ((m % STRIDE) + STRIDE * (1 - m // STRIDE)).astype(np.int16)

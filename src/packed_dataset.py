"""packed 棋譜 -> PyTorch Dataset。

一個 item = 一盤棋，回傳 K 個手數上的特徵平面（K = `k`）。
一次重播取 K 個樣本，比一個樣本重播一次快 K 倍，這是吞吐的關鍵。
batch 形狀是 (B, K, C, 19, 19)，在訓練迴圈裡 flatten 成 (B*K, C, 19, 19)。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.go_board import NEIGH, STRIDE, handicap_prefix, replay_and_sample, swap_colors

# 讓子棋（HD≥2）的處理方式（官方 Q&A Q13：讓子石沒記錄、B/W 標記與實際相反）
#   off         舊做法：照棋譜標記取樣，color 欄位對應棋譜上的 B/W，不補讓子石
#   flip        不補讓子石，但 color 欄位是「實際顏色」→ 目標玩家的手是標記相反的那一色
#   fix-label   補讓子石、黑白對調成實際顏色；color 欄位對應棋譜上的 B/W
#   fix-actual  補讓子石、黑白對調成實際顏色；color 欄位已是實際顏色
HANDICAP_MODES = ("off", "flip", "fix-label", "fix-actual")


def handicap_mode(stones: bool, color: str) -> str:
    if color not in ("label", "actual"):
        raise ValueError(f"handicap color 只能是 label 或 actual，收到 {color!r}")
    return ("fix-" if stones else "") + color if stones else ("off" if color == "label" else "flip")


def handicap_parts(mode: str) -> tuple[bool, str]:
    if mode not in HANDICAP_MODES:
        raise ValueError(f"handicap 只能是 {HANDICAP_MODES}，收到 {mode!r}")
    return mode.startswith("fix"), ("actual" if mode in ("flip", "fix-actual") else "label")

AUGMENT_CHOICES = ("none", "d4")


def apply_symmetry(x: np.ndarray, sym: int) -> np.ndarray:
    """對最後兩維（19x19 棋盤）套用 8 種對稱之一（二面體群 D4）。

    sym 0~3：逆時針轉 0/90/180/270 度；4~7：先左右翻轉再轉。
    圍棋盤面轉過、翻過之後是同一個局面，棋力當然也一樣，
    所以這 8 種版本都可以拿來訓練。所有特徵平面（子、氣、這一手、前 4 手、
    常數、手數進度）在旋轉翻轉下都保持意義，不需要特別處理任何一層。
    """
    if sym >= 4:
        x = x[..., ::-1]
    return np.rot90(x, sym % 4, axes=(-2, -1))


SIDES = ("target", "opponent", "both")


class PackedGoGames(Dataset):
    def __init__(
        self,
        root: str | Path,
        k: int = 8,
        min_ply: int = 10,
        max_ply: int | None = None,
        train: bool = True,
        seed: int = 0,
        indices: np.ndarray | None = None,
        in_ram: bool = True,
        augment: str = "none",
    ):
        if augment not in AUGMENT_CHOICES:
            raise ValueError(f"augment 只能是 {AUGMENT_CHOICES}，收到 {augment!r}")
        root = Path(root)
        self.root = root
        mode = None if in_ram else "r"
        self.moves = np.load(root / "moves.npy", mmap_mode=mode)
        self.offsets = np.load(root / "offsets.npy")
        self.labels = np.load(root / "labels.npy").astype(np.int64)
        self.tcolor = np.load(root / "target_color.npy")
        p = root / "set_id.npy"
        self.set_id = np.load(p) if p.exists() else np.full(len(self.labels), -1, np.int32)
        self.game_ids = json.loads((root / "game_ids.json").read_text(encoding="utf-8"))
        sk = root / "set_keys.json"
        self.set_keys = json.loads(sk.read_text(encoding="utf-8")) if sk.exists() else []
        hp = root / "hd.npy"
        self.has_hd = hp.exists()
        self.hd = np.load(hp) if self.has_hd else np.zeros(len(self.labels), np.int8)
        self.handicap = "off"
        self.side = "target"     # "opponent"：改取對手的手；"both"：雙方的手都取（v2026-11-05d，訓練用）
        self.inputs = "planes18"  # "kata"：多附 KataGo 的 22 個盤面平面 + 19 個全域數值（共 59 個平面，v2026-11-12）

        n = len(self.labels)
        self.idx = np.arange(n) if indices is None else np.asarray(indices)
        self.k = k
        self.min_ply = min_ply
        self.max_ply = max_ply
        self.train = train
        self.seed = seed
        self.augment = augment

    def with_side(self, side: str) -> "PackedGoGames":
        """回傳同一份資料、但取「目標玩家」「對手」或「雙方」的手的 shallow copy。

        both：取樣時不分顏色（每盤 k 手平均一半是對手的），標籤仍是目標玩家的等級——
        學的是「這盤棋（雙方）像哪個等級的人的對局」。線上對弈配對棋力相近的人，
        對手的手也是目標玩家棋力的證據（v2026-11-05c 的推論實驗：只看對手比只看目標玩家還準）。
        """
        if side not in SIDES:
            raise ValueError(f"side 只能是 {SIDES}，收到 {side!r}")
        d = copy.copy(self)
        d.side = side
        return d

    def with_inputs(self, model_kind: str | None) -> "PackedGoGames":
        """依模型種類決定輸入：--model kata 要 59 個平面，其他都是原本的 18 個。回傳 shallow copy。"""
        d = copy.copy(self)
        d.inputs = "kata" if model_kind == "kata" else "planes18"
        return d

    def with_handicap(self, mode: str) -> "PackedGoGames":
        """回傳同一份資料、但用另一種讓子棋處理方式的 shallow copy（見 HANDICAP_MODES）。"""
        handicap_parts(mode)
        d = copy.copy(self)
        d.handicap = mode
        return d

    def subset(self, indices, train: bool = True, seed: int = 0,
               augment: str = "none") -> "PackedGoGames":
        """共用同一份已載入陣列的子集。

        原本 train_rank.py 會建三個 PackedGoGames（切分用、train、val），
        每一個都把 moves.npy 整份讀進 RAM 一次 —— 100 萬盤就是 3 x 400MB。
        shallow copy 只複製 python 物件，numpy 陣列是共用的，
        所以記憶體只付一次，DataLoader 的 worker fork 之後也是 copy-on-write。
        """
        if augment not in AUGMENT_CHOICES:
            raise ValueError(f"augment 只能是 {AUGMENT_CHOICES}，收到 {augment!r}")
        d = copy.copy(self)
        d.idx = np.asarray(indices)
        d.train = train
        d.seed = seed
        d.augment = augment
        return d

    def __len__(self) -> int:
        return len(self.idx)

    def game_moves(self, g: int) -> np.ndarray:
        return np.asarray(self.moves[self.offsets[g]: self.offsets[g + 1]], dtype=np.int16)

    def game_input(self, g: int) -> tuple[np.ndarray, int, int]:
        """(要重播的手數序列, 目標玩家在這個序列裡的顏色, 真正著手從第幾個開始)。

        互先、讓先（HD 0/1）或 handicap=off：原樣。讓子棋（HD≥2）依 self.handicap 還原。
        """
        seq, tc, off = self._target_input(g)
        if getattr(self, "side", "target") == "opponent" and tc > 0:
            tc = 3 - tc
        return seq, tc, off

    def _target_input(self, g: int) -> tuple[np.ndarray, int, int]:
        mv = self.game_moves(g)
        tc = int(self.tcolor[g])
        h = int(self.hd[g])
        if h < 2 or self.handicap == "off" or tc <= 0:
            return mv, tc, 0
        stones, color = handicap_parts(self.handicap)
        # 棋譜標記與實際相反：color 欄位若對應「標記」，目標玩家的實際顏色就要對調
        actual_tc = 3 - tc if color == "label" else tc
        if not stones:                      # 不補子、不對調：目標玩家的手是「標記」上的哪一色
            return mv, 3 - actual_tc, 0
        pre = handicap_prefix(h)
        return np.concatenate([pre, swap_colors(mv)]), actual_tc, pre.size

    def _pick_plies(self, mv: np.ndarray, tcolor: int, rng: np.random.Generator) -> np.ndarray:
        T = mv.shape[0]
        hi = T if self.max_ply is None else min(T, self.max_ply)
        elig = np.arange(min(self.min_ply, max(hi - 1, 0)), hi)
        if tcolor > 0 and elig.size:
            colors = (mv[elig] // STRIDE + 1).astype(np.int8)
            sel = elig[colors == tcolor]
            if sel.size:
                elig = sel
        if elig.size == 0:
            elig = np.arange(T)
        if self.k <= 0:                     # k=0：這位玩家的每一手都用（只在推論時使用）
            return elig.astype(np.int32)
        if elig.size >= self.k:
            plies = rng.choice(elig, size=self.k, replace=False)
        else:
            plies = rng.choice(elig, size=self.k, replace=True)
        return np.sort(plies).astype(np.int32)

    def __getitem__(self, i: int):
        g = int(self.idx[i])
        seq, tc, off = self.game_input(g)
        # 驗證/測試時用固定 rng，分數才可比較
        rng = np.random.default_rng() if self.train else np.random.default_rng(self.seed * 1_000_003 + g)
        pick_c = 0 if getattr(self, "side", "target") == "both" else tc   # both：不分顏色
        plies = self._pick_plies(seq[off:], pick_c, rng) + off   # min_ply 從真正的第一手算起
        if getattr(self, "inputs", "planes18") == "kata":
            from .kata_board import komi_for, replay_and_sample_kata
            planes = replay_and_sample_kata(seq, plies.astype(np.int32), komi_for(int(self.hd[g])))
        else:
            planes = replay_and_sample(seq, NEIGH, plies.astype(np.int32))
        if self.train and self.augment == "d4":
            # 每個取樣手數各自隨機轉一種：同一盤棋的 K 個局面方向都不同，
            # 模型就很難靠「認得這盤棋」來降低 loss，只能學真正跟棋力有關的東西。
            # 驗證/測試不轉，分數才能和沒有擴增的實驗直接比較。
            syms = rng.integers(0, 8, size=planes.shape[0])
            planes = np.stack([apply_symmetry(p, int(s)) for p, s in zip(planes, syms)])
        return torch.from_numpy(np.ascontiguousarray(planes)), int(self.labels[g]), g


def collate_varlen(batch):
    """每盤手數可以不同（k=0：每一手都用）。把所有局面接成一長串，另外回傳每盤幾手。

    回傳 (planes (總手數, C, 19, 19), lengths (盤數,), labels (盤數,), 盤索引 (盤數,))。
    """
    planes = [b[0] for b in batch]
    lengths = torch.tensor([p.shape[0] for p in planes], dtype=torch.long)
    return (torch.cat(planes, 0), lengths, torch.tensor([b[1] for b in batch], dtype=torch.long),
            torch.tensor([b[2] for b in batch], dtype=torch.long))


def k_label(k: int) -> str:
    """表格與說明裡的寫法：k=0 寫成「全部」。"""
    return "全部" if int(k) <= 0 else str(int(k))


def split_indices(n: int, val_frac: float = 0.02, seed: int = 0, max_val: int = 20000):
    """隨機切分。

    注意：正式驗證應該「按玩家切」而不是按棋譜切，否則同一位玩家的棋譜
    同時出現在 train / val，分數會嚴重高估。等官方資料有玩家 id 之後，
    改成用 set_id / player_id 分組切分（見 README 的「驗證集」一節）。
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = min(int(n * val_frac), max_val)
    return perm[n_val:], perm[:n_val]


def split_indices_by_group(groups: np.ndarray, val_frac: float = 0.02, seed: int = 0):
    """按組（玩家/棋譜集）切分，避免資訊洩漏。"""
    groups = np.asarray(groups)
    uniq = np.unique(groups[groups >= 0])
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(uniq)
    n_val_g = max(1, int(len(uniq) * val_frac))
    val_g = set(uniq[:n_val_g].tolist())
    is_val = np.array([g in val_g for g in groups])
    return np.nonzero(~is_val)[0], np.nonzero(is_val)[0]


def split_by_player_stratified(set_id: np.ndarray, labels: np.ndarray,
                               players_per_rank: int = 20, games_per_player: int = 30,
                               min_games: int = 5, seed: int = 0):
    """按玩家切驗證集，而且**每個等級抽一樣多的玩家**。

    為什麼不能用隨機切 + 截斷：官方資料是依檔名順序讀進來的
    （1D, 2D, …, 6D, A, B, C, D），按玩家隨機切完再「取前 N 盤」，
    會幾乎只剩 1D～5D。用真實的玩家分布模擬過：6D 和全部級位都會消失，
    val 分數等於只在量段位，best.pt 也會被挑成只擅長段位的模型——而且不會報錯。

    做法：
      * 每個等級各抽 players_per_rank 位玩家當驗證（但不超過該等級玩家數的 1/4）
      * 只從「至少 min_games 盤」的玩家裡抽，才能模擬 5~20 盤一題的測試形式
      * 每位驗證玩家最多隨機取 games_per_player 盤，避免單一重度玩家主導分數
        （真實資料裡最多的一位玩家有 1800 盤，中位數只有 51 盤）
      * 驗證玩家的**所有**棋譜都不進訓練集，不只是被取樣的那些
    """
    set_id = np.asarray(set_id)
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    ok = (set_id >= 0) & (labels >= 0)
    uniq, counts = np.unique(set_id[ok], return_counts=True)
    n_games = dict(zip(uniq.tolist(), counts.tolist()))
    player_label = {}
    for pid, lv in zip(set_id[ok].tolist(), labels[ok].tolist()):
        player_label.setdefault(pid, lv)

    val_players = []
    for lv in sorted(set(player_label.values())):
        ps = np.array([p for p, l in player_label.items()
                       if l == lv and n_games[p] >= min_games])
        if ps.size == 0:
            continue
        rng.shuffle(ps)
        n_rank = sum(1 for l in player_label.values() if l == lv)
        take = min(players_per_rank, max(1, n_rank // 4), ps.size)
        val_players.extend(ps[:take].tolist())

    is_val = np.zeros(int(set_id.max()) + 1 if set_id.size else 1, dtype=bool)
    is_val[val_players] = True
    in_val = ok & is_val[np.clip(set_id, 0, None)]
    train_idx = np.nonzero(ok & ~in_val)[0]

    order = np.argsort(set_id, kind="stable")
    sorted_ids = set_id[order]
    val_idx = []
    for pid in val_players:
        lo, hi = np.searchsorted(sorted_ids, [pid, pid + 1])
        g = order[lo:hi]
        if g.size > games_per_player:
            g = rng.choice(g, games_per_player, replace=False)
        val_idx.append(g)
    val_idx = np.sort(np.concatenate(val_idx)) if val_idx else np.array([], dtype=np.int64)
    return train_idx, val_idx


def holdout_split(set_id: np.ndarray, labels: np.ndarray, val_idx: np.ndarray,
                  players_per_rank: int, games_per_player: int = 25, seed: int = 1001):
    """階段 B（v2026-11-07）：驗證玩家以外，再保留一批「訓練時完全不看」的玩家。

    用途：模型在沒看過的玩家身上，各種證據（lp、likc、熵…）該怎麼合併，要在**沒看過的玩家**上學——
    v2026-11-06b 改用訓練玩家學，r06 看過他們，lp 過度自信，學到的權重偏向這批玩家。
    做法和驗證集一樣（每個等級抽一樣多、至少 5 盤、不超過該等級玩家數的 1/4），但先把驗證玩家排除。

    回傳 (保留玩家的 set_id, 每位最多 games_per_player 盤的盤索引)。
    這些玩家的**所有**盤都要從訓練集拿掉（由呼叫的人處理）。
    """
    set_id = np.asarray(set_id)
    lab = np.asarray(labels).copy()
    vp = np.unique(set_id[np.asarray(val_idx, dtype=np.int64)])
    lab[np.isin(set_id, vp)] = -1                      # 驗證玩家不能被抽到
    _, idx = split_by_player_stratified(set_id, lab, players_per_rank, games_per_player, seed=seed)
    players = np.unique(set_id[idx]) if idx.size else np.array([], dtype=set_id.dtype)
    assert not np.isin(players, vp).any()
    return players, idx

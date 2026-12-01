"""把原始棋譜打包成訓練用的 packed 格式。

為什麼要打包
------------
Colab 從 Google Drive 隨機讀取大量小檔是整個流程最容易卡死的地方
（Drive 的 FUSE 對小檔 IO 極慢，100 萬個檔案等於訓練永遠跑不動）。
所以：**原始檔只讀一次**，壓成 5 個 .npy，總共約 400~500MB，
之後每次開 Colab 只要用一次 `cp` 把這幾個檔複製到 /content 本機 SSD，
再整份載入 RAM，訓練過程完全不碰 Drive。

packed 目錄內容
---------------
  moves.npy         int16[總手數]    所有棋譜的手數串接（go_board 的顏色編碼）
  offsets.npy       int64[n+1]       第 i 盤 = moves[offsets[i]:offsets[i+1]]
  labels.npy        int8[n]          棋力等級 id（0..9），-1 = 未知（測試集）
  target_color.npy  int8[n]          要預測的那位玩家執什麼色：1 黑 2 白 0 未知
  set_id.npy        int32[n]         「棋譜集」編號，同一集的棋譜是同一位玩家；-1 = 無
  hd.npy            int8[n]          SGF 的 HD[n]（讓子數；0 互先、1 讓先、2~9 讓子）。v2026-10-23 起
                                     讓子棋的黑白標記與實際相反、讓子石沒記錄（官方 Q&A Q13），
                                     這裡照原樣保存，還原在 packed_dataset 取樣時做（--handicap）
  game_ids.json     list[str]        原始棋譜 id
  set_keys.json     list[str]        set_id -> 原始 question_id / player_id
  meta.json         摘要

輸入格式
--------
官方資料格式在拿到訓練集前無法百分之百確定，所以這裡把「讀檔」隔離成
幾個 reader，只有這一層需要改：

  --format aicup2026       官方 2026 訓練集（預設會自動偵測）
                           train_D.csv ... train_6D.csv
                           欄位 player_id, game_id, rank, color, sgf_content
  --format aicup2026_test  官方 2026 測試題目與候選庫
                           question_id, num_games, sgf_1..20, color_1..20
  --format sgf             資料夾（可含子目錄）裡的 .sgf 檔
  --format aicup_csv       2023 年舊格式：<game_id>,B[qd],W[dd],...

等級標籤來源：
  --label-from filename   從檔名/CSV 檔名抓 1D..6D 或 A..D（例如 dan_1D_train.csv）
  --label-from column     CSV 第 2 欄是等級字串
  --label <LEVEL>         整個檔案都是同一個等級（最常見的情況）

用法
----
  python -m src.sgf_to_packed --input raw/training --out packed/train            # 官方訓練集
  python -m src.sgf_to_packed --input raw/tests --out packed/test                 # 官方測試題目
  加 --dry-run 只印前幾盤的解析結果，先確認格式對了再真的打包。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.step_cache import file_sig, fingerprint, is_fresh, write_stamp  # noqa: E402
from src.go_board import PASS, STRIDE, encode  # noqa: E402
from src.rank_metric import LEVEL_ORDER, LEVEL_TO_ID  # noqa: E402

# 改動解析邏輯或 packed 格式時，這個數字要 +1，
# 否則舊產物的指紋沒變，會被錯誤地重用。
PARSE_VERSION = 3  # v2: game_id 加等級前綴、排除 macOS 垃圾檔；v3: 另存 hd.npy（讓子數）
# 官方訓練集 v1.0 沒有 HD[n]、v1.1（2026-10-31）補上；棋步、順序相同。換資料時檔案大小不同，指紋會自動失效
PACKED_FILES = ["moves.npy", "offsets.npy", "labels.npy",
                "target_color.npy", "set_id.npy", "hd.npy", "game_ids.json", "meta.json"]

SGF_MOVE_RE = re.compile(r";\s*([BW])\s*\[([a-zA-Z]{0,2})\]")
CSV_MOVE_RE = re.compile(r"([BW])\s*\[([a-zA-Z]{0,2})\]")
LEVEL_RE = re.compile(r"(?<![0-9A-Za-z])([1-6]D|[ABCD])(?![0-9A-Za-z])")
HD_RE = re.compile(r"HD\s*\[\s*(\d+)\s*\]")


def handicap_of(sgf: str) -> int:
    """SGF 根節點的 HD[n]（官方前處理後只剩 CA、HD、RE）。沒有就是 0。"""
    m = HD_RE.search(sgf[:400])
    return min(int(m.group(1)), 9) if m else 0


def sgf_coord_to_idx(s: str) -> int:
    """SGF 座標 'qd' -> 0..360；'' 或 'tt' -> PASS。"""
    s = s.strip()
    if len(s) != 2:
        return PASS
    c = ord(s[0].lower()) - 97
    r = ord(s[1].lower()) - 97
    if not (0 <= c < 19 and 0 <= r < 19):
        return PASS  # 'tt' 是舊式 pass
    return r * 19 + c


def _build_token_lut() -> dict:
    """(顏色字元, 座標字串) -> int16 編碼 的查表。

    100 萬盤 x 平均 222 手 = 2.2 億手。逐手呼叫 sgf_coord_to_idx + encode
    是 2.2 億次 Python 函式呼叫；改成一次 dict 查表，打包快好幾倍。
    查不到的（大寫座標、tt、空字串）走原本的慢路徑，結果完全一樣。
    """
    lut = {}
    letters = "abcdefghijklmnopqrs"
    for ci, color in (("B", 1), ("W", 2)):
        for r, rc in enumerate(letters):
            for c, cc in enumerate(letters):
                lut[(ci, cc + rc)] = encode(r * 19 + c, color)
        lut[(ci, "")] = encode(PASS, color)
        lut[(ci, "tt")] = encode(PASS, color)
    return lut


_TOKEN_LUT = _build_token_lut()


def moves_from_text(text: str, regex: re.Pattern) -> np.ndarray:
    lut = _TOKEN_LUT
    out = []
    for color_ch, coord in regex.findall(text):
        v = lut.get((color_ch, coord))
        if v is None:  # 小寫以外的寫法等少見情況，走完整路徑
            v = encode(sgf_coord_to_idx(coord), 1 if color_ch.upper() == "B" else 2)
        out.append(v)
    return np.asarray(out, dtype=np.int16)


def list_inputs(root: Path, pattern: str) -> list[Path]:
    """列出輸入檔，排除隱藏檔與 macOS 的 AppleDouble 垃圾檔。

    官方的 aicup2026_go_training.tar.xz 是在 Mac 上打包的，裡面夾了
    `._train_1D.csv` 這種 163 bytes 的資源分支檔。它們排序時會排在最前面，
    原本的格式偵測就是先讀到它、誤判成 2023 年的舊格式，
    結果「看起來有解析成功」但執色和 player_id 全部遺失——
    驗證集沒辦法按玩家切、取樣也會混進對手的手，而且完全不會報錯。
    """
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob(pattern)
                  if not p.name.startswith(".")
                  and "__MACOSX" not in p.parts
                  and p.is_file())


def level_from_name(name: str) -> int:
    m = LEVEL_RE.search(name.upper())
    if not m:
        return -1
    return LEVEL_TO_ID.get(m.group(1), -1)


# ---------------------------------------------------------------------------
# readers：各自 yield (game_id, moves int16[], level_id, target_color, set_key, hd)


def read_aicup2026_train(root: Path, label: int, label_from: str):
    """官方 2026 訓練集：train_D.csv / train_C.csv / ... / train_6D.csv

    欄位: player_id, game_id, rank, color, sgf_content
    sgf_content 是單行 SGF，例如 (;SZ[19];B[pd];W[pq];...)

    重點：
    * `rank` 直接就是等級標籤，不用從檔名猜。
    * `color` 是「要預測的那位玩家」的執色 -> 取樣時只取他的手。
    * `player_id` 全訓練集一致 -> 拿來當 set_id，驗證集才能按玩家切。

    官方 README 明講「sgf_content 內含逗號，請以標準 CSV 解析器讀取」，
    所以這裡用 csv.reader（會正確處理被引號包住的欄位），
    並且把第 5 欄之後全部接回來（萬一逗號沒有被引號保護，
    標準解析器會把一列切成超過 5 欄，接回去才不會把棋譜截斷）。
    """
    csv.field_size_limit(10 ** 8)
    files = list_inputs(root, "train_*.csv") or list_inputs(root, "*.csv")
    if not files:
        raise SystemExit(f"{root} 底下找不到 train_*.csv")
    for p in files:
        with p.open("r", encoding="utf-8-sig", errors="ignore", newline="") as fh:
            rdr = csv.reader(fh)
            header = next(rdr, [])
            if "sgf_content" not in header:
                raise SystemExit(f"{p.name} 的表頭不像 2026 官方格式: {header[:6]}")
            for lineno, row in enumerate(rdr):
                if len(row) < 5:
                    continue
                pid, gid, rank, color = row[0], row[1], row[2], row[3]
                sgf = ",".join(row[4:])
                moves = moves_from_text(sgf, SGF_MOVE_RE)
                if moves.size == 0:
                    continue
                lv = LEVEL_TO_ID.get(rank.strip().upper(), -1)
                tc = 1 if color.strip().upper() == "B" else 2
                # 官方的 game_id 只在單一等級檔內唯一（每個檔都有 g_0000001），
                # 加上等級前綴才能在 100 萬盤裡唯一對應回去
                yield f"{rank.strip()}/{gid or lineno}", moves, lv, tc, pid, handicap_of(sgf)


def read_aicup2026_test(root: Path, label: int, label_from: str):
    """官方 2026 測試題目：question_id, num_games, sgf_1..sgf_20, color_1..color_20

    一題含 5~20 盤棋，全部屬於同一位玩家。每盤展開成一筆，
    set_id = 題號，推論時再用 set_id 聚合回一題一個答案。
    也吃候選庫（game_id, player_id, sgf_content, color）——欄位有 player_id 就自動走那條路。
    """
    csv.field_size_limit(10 ** 8)
    files = list_inputs(root, "*.csv")
    if not files:
        raise SystemExit(f"{root} 底下找不到 .csv")
    for p in files:
        with p.open("r", encoding="utf-8-sig", errors="ignore", newline="") as fh:
            rdr = csv.DictReader(fh)
            cols = rdr.fieldnames or []
            if "question_id" in cols:
                for row in rdr:
                    qid = row["question_id"]
                    n = int(row.get("num_games") or 0)
                    for i in range(1, n + 1):
                        sgf = (row.get(f"sgf_{i}") or "").strip()
                        if not sgf:
                            continue
                        moves = moves_from_text(sgf, SGF_MOVE_RE)
                        if moves.size == 0:
                            continue
                        c = (row.get(f"color_{i}") or "B").strip().upper()
                        yield f"{qid}#{i}", moves, -1, (1 if c == "B" else 2), qid, handicap_of(sgf)
            elif "player_id" in cols:  # 競賽一的候選庫
                for row in rdr:
                    sgf = row.get("sgf_content", "")
                    moves = moves_from_text(sgf, SGF_MOVE_RE)
                    if moves.size == 0:
                        continue
                    c = (row.get("color") or "B").strip().upper()
                    yield (row.get("game_id", ""), moves, -1, (1 if c == "B" else 2), row["player_id"],
                           handicap_of(sgf))
            else:
                raise SystemExit(f"{p.name} 的表頭認不出來: {cols[:6]}")


def read_sgf_dir(root: Path, label: int, label_from: str):
    files = list_inputs(root, "*.sgf")
    if not files:
        raise SystemExit(f"{root} 底下找不到任何 .sgf")
    for p in files:
        text = p.read_text(errors="ignore")
        moves = moves_from_text(text, SGF_MOVE_RE)
        if moves.size == 0:
            continue
        lv = label if label >= 0 else (level_from_name(p.name) if label_from == "filename" else -1)
        yield p.stem, moves, lv, 0, None, handicap_of(text)


def read_aicup_csv(root: Path, label: int, label_from: str):
    files = list_inputs(root, "*.csv")
    if not files:
        raise SystemExit(f"{root} 底下找不到任何 .csv")
    for p in files:
        file_lv = label if label >= 0 else level_from_name(p.name)
        with p.open("r", encoding="utf-8-sig", errors="ignore") as fh:
            for lineno, line in enumerate(fh):
                line = line.strip()
                if not line or "[" not in line:
                    continue  # 跳過表頭
                gid = line.split(",", 1)[0].strip()
                moves = moves_from_text(line, CSV_MOVE_RE)
                if moves.size == 0:
                    continue
                lv = file_lv
                if label_from == "column" and lv < 0:
                    parts = line.split(",")
                    if len(parts) > 1:
                        lv = level_from_name(parts[1])
                yield (gid or f"{p.stem}_{lineno}"), moves, lv, 0, None, 0


READERS = {
    "aicup2026": read_aicup2026_train,
    "aicup2026_test": read_aicup2026_test,
    "sgf": read_sgf_dir,
    "aicup_csv": read_aicup_csv,
}


def _peek_header(p: Path) -> str:
    with p.open("r", encoding="utf-8-sig", errors="ignore") as fh:
        return fh.readline()


def detect_format(root: Path) -> str:
    """看表頭決定 reader，不用使用者記參數。"""
    csvs = [root] if root.is_file() and root.suffix.lower() == ".csv" else list_inputs(root, "*.csv")
    for p in csvs[:1]:
        h = _peek_header(p)
        if "question_id" in h or ("player_id" in h and "sgf_content" in h and "rank" not in h):
            return "aicup2026_test"
        if "sgf_content" in h:
            return "aicup2026"
    if root.is_file():
        return "aicup_csv" if root.suffix.lower() == ".csv" else "sgf"
    if list_inputs(root, "*.sgf"):
        return "sgf"
    if csvs:
        return "aicup_csv"
    raise SystemExit(f"認不出 {root} 的格式，請用 --format 指定")


def pack(records, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_moves: list[np.ndarray] = []
    offsets = [0]
    labels: list[int] = []
    colors: list[int] = []
    hds: list[int] = []
    set_keys: list = []
    gids: list[str] = []
    total = 0
    bad_alt = 0

    for gid, moves, lv, tcolor, set_key, hd in records:
        all_moves.append(moves)
        hds.append(hd)
        total += moves.size
        offsets.append(total)
        labels.append(lv)
        colors.append(tcolor)
        set_keys.append(set_key)
        gids.append(gid)
        cols = (moves // STRIDE).astype(np.int8)
        if cols.size > 1 and np.any(cols[1:] == cols[:-1]):
            bad_alt += 1

    if not gids:
        raise SystemExit("沒有解析到任何棋譜")

    # set_key -> 連續 id
    uniq = {k: i for i, k in enumerate(dict.fromkeys(k for k in set_keys if k is not None))}
    set_id = np.asarray([uniq.get(k, -1) for k in set_keys], dtype=np.int32)

    np.save(out_dir / "moves.npy", np.concatenate(all_moves).astype(np.int16))
    np.save(out_dir / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    np.save(out_dir / "labels.npy", np.asarray(labels, dtype=np.int8))
    np.save(out_dir / "target_color.npy", np.asarray(colors, dtype=np.int8))
    np.save(out_dir / "set_id.npy", set_id)
    np.save(out_dir / "hd.npy", np.asarray(hds, dtype=np.int8))
    # 讓子棋檢查的結果是針對「這份資料」算的；重新打包（例如換成官方 v1.1）就作廢，要重跑
    stale = out_dir / "handicap.json"
    if stale.exists():
        stale.unlink()
        print(f"  已刪除舊的 {stale.name}（資料換了，讓子棋檢查要重跑：notebook 第 6.0 節）")
    (out_dir / "game_ids.json").write_text(json.dumps(gids), encoding="utf-8")
    # set_id -> 原始鍵值（question_id 或 player_id），submission 要寫回原名
    (out_dir / "set_keys.json").write_text(
        json.dumps(list(uniq.keys()), ensure_ascii=False), encoding="utf-8")

    lab = np.asarray(labels)
    meta = {
        "num_games": len(gids),
        "num_moves": int(total),
        "mean_game_length": round(total / len(gids), 1),
        "level_order": LEVEL_ORDER,
        "label_counts": {LEVEL_ORDER[i]: int((lab == i).sum()) for i in range(len(LEVEL_ORDER))},
        "unlabeled": int((lab < 0).sum()),
        "num_sets": len(uniq),
        "games_with_non_alternating_colors": bad_alt,
        "handicap_counts": {"HD0 互先": int(sum(h == 0 for h in hds)), "HD1 讓先": int(sum(h == 1 for h in hds)),
                            "HD2-9 讓子": int(sum(h >= 2 for h in hds))},
        "has_handicap_info": bool(any(h >= 1 for h in hds)),
        "bytes_moves": int(total * 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


NO_HD_MSG = ("這份資料沒有任何讓先／讓子棋（HD 全是 0）。如果是官方訓練集，這是 v1.0（沒有 HD[n]）："
             "請改用 v1.1（aicup2026_go_training_v1.1.tar.xz），notebook 第 3 節會自動下載並重新打包。")


def meta_has_handicap_info(meta: dict) -> bool:
    """v2026-11-04 以前打包的 meta 沒有 has_handicap_info，從 handicap_counts 推。"""
    if "has_handicap_info" in meta:
        return bool(meta["has_handicap_info"])
    hc = meta.get("handicap_counts") or {}
    return any(v > 0 for k, v in hc.items() if not k.startswith("HD0"))


def _check_hd(meta: dict, require: bool) -> None:
    if meta.get("unlabeled", 0) == meta.get("num_games", -1):   # 測試題、候選庫：不檢查
        return
    if not meta_has_handicap_info(meta):
        if require:
            raise SystemExit(NO_HD_MSG)
        print("  [注意] " + NO_HD_MSG)


def main(argv=None):
    ap = argparse.ArgumentParser(description="原始棋譜 -> packed npy")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None, help="--dry-run 時可省略")
    ap.add_argument("--format", choices=["auto", *READERS], default="auto")
    ap.add_argument("--label", default=None, help="整批的等級，例如 3D 或 B")
    ap.add_argument("--label-from", choices=["filename", "column", "none"], default="filename")
    ap.add_argument("--dry-run", action="store_true", help="只印前 3 盤解析結果")
    ap.add_argument("--force", action="store_true", help="即使已經打包過也重做一次")
    ap.add_argument("--require-handicap-info", action="store_true",
                    help="有等級的訓練資料必須帶 HD[n]（官方 v1.1 起）；沒有就停下來（notebook 第 3 節用）")
    a = ap.parse_args(argv)

    # 已經打包完、而且原始檔被刪掉（為了省 Drive 空間）的情況：
    # 這時沒有輸入可以偵測格式，但產物是完整的，應該直接放行而不是報錯。
    if (a.out is not None and not a.force and not a.dry_run
            and all((a.out / f).exists() for f in PACKED_FILES)
            and not (list_inputs(a.input, "*.csv") + list_inputs(a.input, "*.sgf")
                     if a.input.exists() else [])):
        meta = json.loads((a.out / "meta.json").read_text(encoding="utf-8"))
        print(f"原始檔已不在（{a.input}），但 {a.out} 的產物是完整的，直接沿用。"
              f"（{meta.get('num_games')} 盤）")
        _check_hd(meta, a.require_handicap_info)
        return

    if (a.out is not None and not a.dry_run and (a.out / "moves.npy").exists() and not (a.out / "hd.npy").exists()
            and not (list_inputs(a.input, "*.csv") + list_inputs(a.input, "*.sgf") if a.input.exists() else [])):
        raise SystemExit(f"{a.out} 是舊版打包的（沒有 hd.npy 讓子數），要重新打包：請先把官方壓縮檔解壓到 {a.input}"
                         "（notebook 第 3 節會自動做）")

    fmt = detect_format(a.input) if a.format == "auto" else a.format
    label = LEVEL_TO_ID.get(a.label.upper(), -1) if a.label else -1
    if a.label and label < 0:
        raise SystemExit(f"--label 認不出 {a.label!r}，可用: {LEVEL_ORDER}")

    print(f"格式: {fmt}")

    # ---- 已經打包過而且輸入沒變的話就跳過（打包 100 萬盤要好幾分鐘）----
    srcs = list_inputs(a.input, "*.csv") + ([] if a.input.is_file() else list_inputs(a.input, "*.sgf"))
    fp = fingerprint(version=PARSE_VERSION, fmt=fmt, label=label,
                     label_from=a.label_from, inputs=file_sig(srcs))
    if a.out is not None and not a.force and is_fresh(a.out, fp, PACKED_FILES):
        meta = json.loads((a.out / "meta.json").read_text(encoding="utf-8"))
        print(f"已經打包過且輸入沒變，跳過。({a.out}，{meta.get('num_games')} 盤)")
        print("要強制重做請加 --force")
        _check_hd(meta, a.require_handicap_info)
        return

    records = READERS[fmt](a.input, label, a.label_from)

    if not a.dry_run and a.out is None:
        raise SystemExit("需要 --out（或加 --dry-run 只看解析結果）")

    if a.dry_run:
        for i, (gid, moves, lv, tc, sk, hd) in enumerate(records):
            name = LEVEL_ORDER[lv] if lv >= 0 else "?"
            print(f"  [{i}] id={gid} 手數={moves.size} 等級={name} 執色={tc} 讓子={hd} 前5手={moves[:5].tolist()}")
            if i >= 2:
                break
        return

    meta = pack(records, a.out)
    write_stamp(a.out, fp, {"format": fmt, "num_games": meta["num_games"],
                            "inputs": [x[0] for x in file_sig(srcs)]})
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"\n已寫入 {a.out}")
    _check_hd(meta, a.require_handicap_info)


if __name__ == "__main__":
    main()

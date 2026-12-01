"""競賽二 submission 上傳前檢查：逐條對照官方「上傳格式說明」。

官方規定（任何一條不符就整份不計分）：
  * 單一 CSV 檔，UTF-8、含表頭、逗號分隔，每題一列
  * 欄位 question_id, pred_rank
  * 涵蓋 public + private 兩份測試集的全部題目，共 800 題
  * 不可缺題、重複題、或出現未知 question_id
  * question_id 的 pub_ / priv_ 前綴原樣照抄
  * pred_rank 只能是 D C B A 1D 2D 3D 4D 5D 6D（大寫，大小寫敏感）

這裡額外檢查一件官方沒寫、但可能讓平台解析失敗的事：檔案開頭的 BOM。
Windows 換行（\\r\\n）可以：官方 10/30 測試題附的 sample_submission_rank.csv 本身就是 \\r\\n。

題目順序：官方教學投影片（2026/10 版）要求「順序需與測試集的 question_id 一致」——public 檔的順序在前、
private 檔的順序在後。順序不同但其他都對時，上傳用副本會照官方順序重新排列（內容不變），並印出提醒。

另外會輸出一份檔名剛好是 submission_rank.csv 的上傳用副本（官方說明寫的檔名）。

用法：
  python -m src.check_submission_rank --submission predictions/xxx.csv \\
      --tests raw_official/tests/rank_prediction_test_public.csv \\
              raw_official/tests/rank_prediction_test_private.csv \\
      --upload-copy /content/submission_rank.csv
通過時結束碼 0，不通過時印出所有問題並以結束碼 1 結束。
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

LEGAL_RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
HEADER = ["question_id", "pred_rank"]


def official_question_ids(test_files: list[Path]) -> dict[str, str]:
    """回傳 {question_id: 來自哪個檔案}。讀官方檔一律用 utf-8-sig（容忍 BOM）。"""
    csv.field_size_limit(10 ** 8)
    ids: dict[str, str] = {}
    for f in test_files:
        with Path(f).open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                ids[row["question_id"]] = Path(f).name
    return ids


def check(submission: Path, test_files: list[Path]) -> list[str]:
    problems: list[str] = []
    raw = submission.read_bytes()

    # ---- 檔案層級 ----
    if raw.startswith(b"\xef\xbb\xbf"):
        problems.append("檔案開頭有 UTF-8 BOM，表頭第一欄會被讀成 '\\ufeffquestion_id'")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        return [f"不是合法的 UTF-8：{e}"]

    rows = list(csv.reader(text.lstrip("﻿").splitlines()))
    if not rows:
        return problems + ["檔案是空的"]
    if rows[0] != HEADER:
        problems.append(f"表頭應該是 {HEADER}，實際是 {rows[0]}")
    body = rows[1:]

    # ---- 每一列 ----
    bad_cols = [i + 2 for i, r in enumerate(body) if len(r) != 2]
    if bad_cols:
        problems.append(f"{len(bad_cols)} 列的欄位數不是 2（第 {bad_cols[:5]} 列…）")
    qids = [r[0] for r in body if len(r) >= 1]
    ranks = [r[1] for r in body if len(r) >= 2]

    illegal = sorted({x for x in ranks if x not in LEGAL_RANKS})
    if illegal:
        hint = "（注意大小寫：要大寫）" if any(x.upper() in LEGAL_RANKS for x in illegal) else ""
        problems.append(f"不合法的 pred_rank：{illegal[:10]}{hint}")
    empty = sum(1 for q in qids if not q.strip())
    if empty:
        problems.append(f"{empty} 列的 question_id 是空的")
    spaced = [q for q in qids if q != q.strip()]
    if spaced:
        problems.append(f"{len(spaced)} 個 question_id 前後有空白，例如 {spaced[0]!r}")

    dup = [q for q, c in Counter(qids).items() if c > 1]
    if dup:
        problems.append(f"{len(dup)} 個重複的 question_id，例如 {dup[:3]}")

    # ---- 與官方題目逐一比對 ----
    official = official_question_ids(test_files)
    sub_set = set(qids)
    missing = sorted(set(official) - sub_set)
    unknown = sorted(sub_set - set(official))
    if missing:
        problems.append(f"缺 {len(missing)} 題，例如 {missing[:3]}")
    if unknown:
        problems.append(f"{len(unknown)} 個官方檔案裡沒有的 question_id，例如 {unknown[:3]}")
    for q, src in official.items():
        want = "pub_" if "public" in src else ("priv_" if "private" in src else None)
        if want and not q.startswith(want):
            problems.append(f"官方 {src} 的題號 {q} 前綴不是 {want}（官方檔案本身與說明不一致，請回報）")
            break
    if len(body) != len(official):
        problems.append(f"列數 {len(body)}，官方題數 {len(official)}")
    return problems


def official_order(test_files: list[Path]) -> list[str]:
    """官方題號的順序：依 --tests 給的檔案順序（public 在前），每個檔案內照原本的列順序。"""
    return list(official_question_ids(test_files))


def main(argv=None):
    ap = argparse.ArgumentParser(description="競賽二 submission 上傳前檢查")
    ap.add_argument("--submission", required=True, type=Path)
    ap.add_argument("--tests", required=True, nargs="+", type=Path,
                    help="官方 Rank 測試檔，public 在前、private 在後"
                         "（rank_prediction_test_*.csv；教學投影片寫作 rank_test_*.csv）")
    ap.add_argument("--upload-copy", type=Path, default=None,
                    help="通過時另存一份上傳用的副本（建議檔名 submission_rank.csv）")
    a = ap.parse_args(argv)

    problems = check(a.submission, a.tests)
    n = sum(1 for _ in a.submission.open(encoding="utf-8", errors="ignore")) - 1
    if problems:
        print(f"不通過：{a.submission.name}")
        for p in problems:
            print("  ✗", p)
        sys.exit(1)

    ranks = Counter(r["pred_rank"] for r in csv.DictReader(a.submission.open(encoding="utf-8")))
    print(f"通過：{a.submission.name}（{n} 題，全部對應官方題號，格式符合上傳說明）")
    print("  各等級題數：" + "  ".join(f"{k}:{ranks.get(k, 0)}" for k in LEGAL_RANKS))
    if max(ranks.values()) > 0.6 * n:
        print("  注意：超過六成的題目都猜同一個等級，模型可能還沒學到東西")
    order = official_order(a.tests)
    with a.submission.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))[1:]
    same_order = [r[0] for r in rows] == order
    if not same_order:
        print("  注意：題目順序和官方測試檔不同（官方要求順序一致）；上傳用副本會照官方順序重新排列")
    else:
        print("  題目順序和官方測試檔一致（public 在前、private 在後）")
    if a.upload_copy:
        a.upload_copy.parent.mkdir(parents=True, exist_ok=True)
        if same_order:
            shutil.copyfile(a.submission, a.upload_copy)
        else:
            pred = {r[0]: r[1] for r in rows}
            with a.upload_copy.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, lineterminator="\n")
                w.writerow(HEADER)
                w.writerows([q, pred[q]] for q in order)
        print(f"  上傳用副本 -> {a.upload_copy}")


if __name__ == "__main__":
    main()

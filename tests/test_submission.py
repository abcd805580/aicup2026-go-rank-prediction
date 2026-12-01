"""上傳格式檢查的測試：每一條官方「不予計分」的規則，都要被 check_submission_rank 抓到。

    python -m tests.test_submission
"""

from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.check_submission_rank import check  # noqa: E402

ok = 0
fail = []


def expect(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(f"{name} {extra}")
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra and not cond else ""))


tmp = Path(tempfile.mkdtemp(prefix="sub_test_"))
cols = ["question_id", "num_games"] + [f"sgf_{i}" for i in range(1, 21)] + [f"color_{i}" for i in range(1, 21)]
sgf = "(;SZ[19];B[pd];W[dp];B[qq];W[cc];B[qc])"


def write_tests(prefix, split, n, bom=False):
    p = tmp / f"rank_prediction_test_{split}.csv"
    with p.open("w", encoding="utf-8-sig" if bom else "utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for i in range(1, n + 1):
            row = {"question_id": f"{prefix}_q_{i:04d}", "num_games": 5}
            for j in range(1, 21):
                row[f"sgf_{j}"] = sgf if j <= 5 else ""
                row[f"color_{j}"] = "B" if j <= 5 else ""
            w.writerow(row)
    return p


pub = write_tests("pub", "public", 4)
priv = write_tests("priv", "private", 4, bom=True)   # 故意讓其中一份官方檔帶 BOM
tests = [pub, priv]
ids = [f"pub_q_{i:04d}" for i in range(1, 5)] + [f"priv_q_{i:04d}" for i in range(1, 5)]
ranks = ["D", "3D", "A", "6D", "1D", "C", "B", "5D"]


def sub(name, text):
    p = tmp / name
    p.write_bytes(text.encode("utf-8"))
    return check(p, tests)


good = "question_id,pred_rank\n" + "".join(f"{q},{r}\n" for q, r in zip(ids, ranks))

print("== 正確的檔案 ==")
expect("正確的 submission 通過", sub("good.csv", good) == [], str(sub("good.csv", good)))

print("\n== 官方規定的不予計分情況，每一種都要被抓到 ==")
cases = {
    "缺一題": good.replace(f"{ids[-1]},{ranks[-1]}\n", ""),
    "重複一題": good + f"{ids[0]},{ranks[0]}\n",
    "未知的 question_id": good + "pub_q_9999,D\n",
    "前綴被改寫（pub_ 改成 public_）": good.replace("pub_q_0001", "public_q_0001"),
    "pred_rank 小寫": good.replace(",3D\n", ",3d\n"),
    "pred_rank 不在 10 個合法等級內": good.replace(",A\n", ",7D\n"),
    "表頭錯誤": good.replace("question_id,pred_rank", "id,rank"),
    "多一個欄位": good.replace("question_id,pred_rank", "question_id,pred_rank,prob").replace(",D\n", ",D,0.9\n"),
    "沒有表頭": good.split("\n", 1)[1],
    "question_id 前後有空白": good.replace("pub_q_0002,", " pub_q_0002,"),
}
for name, text in cases.items():
    probs = sub(f"bad_{abs(hash(name))}.csv", text)
    expect(name, bool(probs), "沒有被抓到")

print("\n== 可能讓平台解析失敗的情況 ==")
p = tmp / "bom.csv"
p.write_bytes(b"\xef\xbb\xbf" + good.encode("utf-8"))
expect("檔案開頭有 BOM", any("BOM" in x for x in check(p, tests)))
expect("Windows 換行也可以（官方的 sample_submission_rank.csv 就是 \\r\\n）", not sub("crlf.csv", good.replace("\n", "\r\n")))
p = tmp / "big5.csv"
p.write_bytes(good.encode("utf-8") + "中".encode("big5"))
expect("不是 UTF-8", any("UTF-8" in x for x in check(p, tests)))

print("\n== 官方測試檔帶 BOM 也要能讀 ==")
r = subprocess.run([sys.executable, "-m", "src.sgf_to_packed", "--input", str(priv),
                    "--out", str(tmp / "packed_priv")], cwd=ROOT, capture_output=True, text=True)
expect("sgf_to_packed 能讀帶 BOM 的測試題檔", r.returncode == 0 and "num_sets" in r.stdout,
       (r.stdout + r.stderr)[-300:])
import json  # noqa: E402
keys = json.loads((tmp / "packed_priv" / "set_keys.json").read_text(encoding="utf-8")) if r.returncode == 0 else []
expect("題號原樣保留（沒有被 BOM 汙染）", keys[:1] == ["priv_q_0001"], str(keys[:2]))

print("\n== 命令列：通過時產生上傳用副本 ==")
(tmp / "good_cli.csv").write_text(good, encoding="utf-8")
r = subprocess.run([sys.executable, "-m", "src.check_submission_rank", "--submission", str(tmp / "good_cli.csv"),
                    "--tests", str(pub), str(priv), "--upload-copy", str(tmp / "up" / "submission_rank.csv")],
                   cwd=ROOT, capture_output=True, text=True)
expect("通過時結束碼 0", r.returncode == 0, r.stdout[-300:])
expect("產生 submission_rank.csv", (tmp / "up" / "submission_rank.csv").exists())
(tmp / "bad_cli.csv").write_text(cases["缺一題"], encoding="utf-8")
r = subprocess.run([sys.executable, "-m", "src.check_submission_rank", "--submission", str(tmp / "bad_cli.csv"),
                    "--tests", str(pub), str(priv), "--upload-copy", str(tmp / "up2" / "submission_rank.csv")],
                   cwd=ROOT, capture_output=True, text=True)
expect("不通過時結束碼 1", r.returncode == 1, r.stdout[-300:])
expect("不通過時不產生上傳用副本", not (tmp / "up2" / "submission_rank.csv").exists())

print("\n== 題目順序（官方教學投影片：順序需與測試集一致）==")
expect("順序正確時印出「順序一致」", "順序和官方測試檔一致" in subprocess.run(
    [sys.executable, "-m", "src.check_submission_rank", "--submission", str(tmp / "good_cli.csv"),
     "--tests", str(pub), str(priv)], cwd=ROOT, capture_output=True, text=True).stdout)
lines = good.strip().split("\n")
shuffled = "\n".join([lines[0]] + lines[1:][::-1]) + "\n"          # 題目全對，但順序倒過來
(tmp / "shuffled.csv").write_text(shuffled, encoding="utf-8")
r = subprocess.run([sys.executable, "-m", "src.check_submission_rank", "--submission", str(tmp / "shuffled.csv"),
                    "--tests", str(pub), str(priv), "--upload-copy", str(tmp / "up3" / "submission_rank.csv")],
                   cwd=ROOT, capture_output=True, text=True)
expect("順序不同但內容正確：仍然通過", r.returncode == 0, r.stdout[-300:])
expect("順序不同時印出提醒", "題目順序和官方測試檔不同" in r.stdout, r.stdout[-300:])
up = (tmp / "up3" / "submission_rank.csv").read_text(encoding="utf-8")
expect("上傳用副本照官方順序重新排列、答案不變", up == good, up[:200])
r = subprocess.run([sys.executable, "-m", "src.check_submission_rank", "--submission", str(tmp / "good_cli.csv"),
                    "--tests", str(priv), str(pub)], cwd=ROOT, capture_output=True, text=True)
expect("官方順序依 --tests 的檔案順序（private 放前面就會被視為順序不同）", "順序和官方測試檔不同" in r.stdout)
alt = tmp / "alt"
alt.mkdir()
shutil.copy(pub, alt / "rank_test_public.csv")
shutil.copy(priv, alt / "rank_test_private.csv")
expect("教學投影片的檔名（rank_test_*.csv）也能檢查", not check(tmp / "good_cli.csv",
       [alt / "rank_test_public.csv", alt / "rank_test_private.csv"]))

print(f"\n{ok} passed, {len(fail)} failed")
if fail:
    for f in fail:
        print("  -", f)
    sys.exit(1)

"""「做過的事不要重做」的共用機制。

競賽期間同一個步驟會被跑幾十次，而且 Colab session 隨時會斷。
所以每個昂貴步驟都要能回答一個問題：**這次的輸入和上次一樣嗎？**
一樣就直接跳過，不一樣才重算。

做法是內容指紋（fingerprint）：把「輸入檔的名稱+大小+mtime」和
「這次用的參數」丟進去算一個 sha256，寫成輸出目錄底下的 `.stamp.json`。
下次再跑就比對指紋：

    fp = fingerprint(inputs=file_sig(csv_files), params={...}, version=PARSE_VERSION)
    if is_fresh(out_dir, fp):      # 指紋相同 -> 上次的產物還有效
        return
    ... 做事 ...
    write_stamp(out_dir, fp, {...})

之所以把 mtime 也放進指紋：換了一版原始資料但檔名沒變的情況一定會發生，
只比檔名會安靜地用到舊產物，那是最難抓的 bug。

版本號（VERSION 常數）要在**改動產物格式或解析邏輯時手動 +1**，
否則舊產物指紋仍然相同，會被錯誤地重用。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

STAMP_NAME = ".stamp.json"


def file_sig(paths) -> list:
    """(名稱, 大小, mtime_ns) 清單。用來偵測輸入檔有沒有換過。"""
    out = []
    for p in sorted(Path(x) for x in paths):
        try:
            st = p.stat()
            out.append([p.name, st.st_size, st.st_mtime_ns])
        except FileNotFoundError:
            out.append([p.name, -1, -1])
    return out


def fingerprint(**parts) -> str:
    """把任意可 JSON 化的東西壓成一個短指紋。"""
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def read_stamp(out_dir: str | Path) -> dict | None:
    p = Path(out_dir) / STAMP_NAME
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_stamp(out_dir: str | Path, fp: str, extra: dict | None = None) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"fingerprint": fp, "at": time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {})}
    atomic_write_json(out_dir / STAMP_NAME, payload)


def is_fresh(out_dir: str | Path, fp: str, required: list[str] | None = None) -> bool:
    """指紋相同、而且該有的檔案都在，才算「還有效」。

    只比指紋不夠：複製到一半斷線、或被手動刪掉一個 .npy 的情況都會發生，
    那時指紋還在但產物已經不完整。
    """
    st = read_stamp(out_dir)
    if not st or st.get("fingerprint") != fp:
        return False
    for name in (required or []):
        if not (Path(out_dir) / name).exists():
            return False
    return True


def atomic_write_json(path: str | Path, obj) -> None:
    """先寫 .tmp 再 replace。Drive 上直接覆寫很容易寫出半個檔。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def human(n: float) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if abs(n) < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def dir_size(path: str | Path) -> int:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())

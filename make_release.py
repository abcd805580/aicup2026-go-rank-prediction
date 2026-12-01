"""產生要交給使用者的兩個檔案，檔名都帶版本（版本只寫在 src/__init__.py 的 CODE_VERSION）：

    dist/AICUP2026_Go_code_v<版本>.zip         上傳到 Google Drive 的「比賽」資料夾
    dist/AICUP2026_Go_Rank_Colab_v<版本>.ipynb  在 Colab「檔案 → 上傳筆記本」打開

    python make_release.py

zip 裡的頂層資料夾固定是 aicup2026_go/（notebook 第 0 節照這個路徑安裝），
不放競賽一的 task1_* 檔案（那些由競賽一自己的 zip 安裝），也不放快取與 dist/。
"""

from __future__ import annotations

import runpy
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXCLUDE_DIRS = {"__pycache__", ".numba_cache", "dist", ".git"}


def version() -> str:
    for line in (ROOT / "src" / "__init__.py").read_text(encoding="utf-8").splitlines():
        if line.startswith("CODE_VERSION"):
            return line.split("=")[1].strip().strip('"')
    raise SystemExit("src/__init__.py 裡找不到 CODE_VERSION")


def included(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return False
    name = p.name
    if name.startswith("task1_") or name.startswith("test_task1") or "Task1" in name or name.startswith("build_task1"):
        return False
    return p.is_file()


def main():
    ver = version()
    runpy.run_path(str(ROOT / "notebooks" / "build_colab_notebook.py"))   # notebook 先跟著版本重建
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    zpath = dist / f"AICUP2026_Go_code_v{ver}.zip"
    files = sorted(p for p in ROOT.rglob("*") if included(p))
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, "aicup2026_go/" + p.relative_to(ROOT).as_posix())
    nb = dist / f"AICUP2026_Go_Rank_Colab_v{ver}.ipynb"
    shutil.copyfile(ROOT / "notebooks" / "AICUP2026_Go_Rank_Colab.ipynb", nb)
    print(f"v{ver}")
    print(f"  {zpath.name}（{len(files)} 個檔案，{zpath.stat().st_size / 1024:.0f} KB）")
    print(f"  {nb.name}")


if __name__ == "__main__":
    main()

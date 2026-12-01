"""在 Colab 裝好 KataGo（GPU 版）與人類棋風模型，產生一個可以直接執行的 katago.sh。

  python -m src.katago_setup --dir /content/katago --cache "{PROJ}/external/katago"

做的事（每一步做過就跳過）：
  1. 下載到 Drive 的快取資料夾（之後的 session 不用重下載）：
       KataGo v1.18.2 Linux CUDA 12.8 + cuDNN 9.8 版（約 49MB，檢查 SHA-256）
       人類棋風模型 b18c384nbt-humanv0.bin.gz（約 99MB，KataGo v1.15.0 釋出，檢查大小）
  2. 解壓到 Colab 本機。Linux 版的 katago 是 AppImage，Colab 沒有 FUSE，所以用 --appimage-extract 解開。
  3. 用 ldd 找缺少的函式庫。缺 CUDA / cuDNN / cuBLAS 時，用 pip 裝 NVIDIA 官方的 cu12 套件到獨立資料夾
     （不動 Colab 本來給 PyTorch 用的版本）。
  4. 寫出 katago.sh（設好 LD_LIBRARY_PATH 再執行 katago），並跑 `katago.sh version` 確認。

外部資源與授權（報告要揭露）：
  KataGo  https://github.com/lightvector/KataGo （程式碼授權見 repo 的 LICENSE）
  模型    KataGo Neural Network License（https://katagotraining.org/network_license/，MIT 類，需附版權與授權聲明）
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import shutil
import stat
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

KATAGO_VERSION = "v1.18.2"
KATAGO_ZIP = f"katago-{KATAGO_VERSION}-cuda12.8-cudnn9.8.0-linux-x64.zip"
KATAGO_URL = f"https://github.com/lightvector/KataGo/releases/download/{KATAGO_VERSION}/{KATAGO_ZIP}"
KATAGO_SHA256 = "2cb197fc9bc2050f29112abb5b83cdbad63936cb4605d6e199772aedc9806c02"
HUMAN_MODEL = "b18c384nbt-humanv0.bin.gz"
HUMAN_URL = f"https://github.com/lightvector/KataGo/releases/download/v1.15.0/{HUMAN_MODEL}"
HUMAN_BYTES = 99066230
# v2026-11-10：標準網路（量每一手損失幾目用；src.katago_loss）。katagotraining.org 沒公布 SHA-256，
# 下載後檢查 gzip 檔頭與大小，並把 SHA-256 記在旁邊的 .sha256 檔（報告揭露用）
STD_NETS = {
    "b28": ("kata1-b28c512nbt-s13255194368-d5935380940.bin.gz",
            "https://media.katagotraining.org/uploaded/networks/models/kata1/"
            "kata1-b28c512nbt-s13255194368-d5935380940.bin.gz"),
}
# 11/10 在 Colab 下載實測：271,440,852 bytes，SHA-256 c5bca453d7b08ea8df6546439325d4dd681e77d975e1da3f7593d771147b73bc
STD_NET_BYTES = {"b28": 271440852}
# KataGo 的 CUDA 版要的 NVIDIA 函式庫（cu12），裝到獨立資料夾
PIP_LIBS = ["nvidia-cuda-runtime-cu12>=12.8,<12.10", "nvidia-cublas-cu12>=12.8,<12.10",
            "nvidia-cudnn-cu12>=9.8,<10", "nvidia-cuda-nvrtc-cu12>=12.8,<12.10"]
SYSTEM_LIB_DIRS = ["/usr/lib64-nvidia", "/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"下載 {url}")
    # katagotraining.org 會擋 Python 預設的 User-Agent（HTTP 403；curl 可以），所以帶一個瀏覽器的 User-Agent
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (aicup2026-go katago_setup)"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    os.replace(tmp, dst)


def ensure_file(url: str, dst: Path, sha: str | None = None, size: int | None = None):
    def good():
        if not dst.exists():
            return False
        if size is not None and dst.stat().st_size != size:
            return False
        return sha is None or sha256(dst) == sha
    if good():
        print(f"已有 {dst.name}（{dst.stat().st_size / 1e6:.0f} MB）")
        return
    download(url, dst)
    if not good():
        got = sha256(dst)
        raise SystemExit(f"{dst.name} 檢查不通過（大小 {dst.stat().st_size}、SHA-256 {got}）：檔案可能下載不完整，"
                         f"刪掉 {dst} 再跑一次")


def ensure_std_net(cache: Path, name: str, url: str, size: int | None = None) -> Path:
    """標準網路：沒有官方 SHA-256，檢查 gzip 檔頭與大小（有已知大小就要一樣，否則 > 50 MB），SHA-256 記在 <檔名>.sha256。"""
    dst = cache / name

    def good():
        if not dst.exists() or dst.stat().st_size < 50_000_000:
            return False
        if size is not None and dst.stat().st_size != size:
            return False
        with open(dst, "rb") as f:
            return f.read(2) == b"\x1f\x8b"
    if not good():
        download(url, dst)
        if not good():
            raise SystemExit(f"{name} 下載不完整或不是 gzip（{dst.stat().st_size} bytes）：刪掉 {dst} 再跑一次")
    rec = dst.with_name(dst.name + ".sha256")
    if not rec.exists():
        rec.write_text(f"{sha256(dst)}  {name}  {dst.stat().st_size} bytes  {url}\n", encoding="utf-8")
    print(f"標準網路 {name}（{dst.stat().st_size / 1e6:.0f} MB）SHA-256 {rec.read_text(encoding='utf-8').split()[0]}")
    return dst


def missing_libs(binary: Path, lib_dirs: list) -> list:
    env = dict(os.environ, LD_LIBRARY_PATH=":".join(lib_dirs + [os.environ.get("LD_LIBRARY_PATH", "")]))
    out = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, env=env).stdout
    return sorted({ln.split("=>")[0].strip() for ln in out.splitlines() if "not found" in ln})


def main(argv=None):
    ap = argparse.ArgumentParser(description="在 Colab 裝 KataGo 與人類棋風模型")
    ap.add_argument("--dir", type=Path, default=Path("/content/katago"), help="Colab 本機的安裝位置")
    ap.add_argument("--cache", type=Path, required=True, help="Drive 上的下載快取（例如 {PROJ}/external/katago）")
    ap.add_argument("--net", choices=sorted(STD_NETS), default=None,
                    help="另外下載標準網路（katago_loss 用）；不給就只裝人類棋風模型")
    a = ap.parse_args(argv)

    ensure_file(KATAGO_URL, a.cache / KATAGO_ZIP, sha=KATAGO_SHA256)
    ensure_file(HUMAN_URL, a.cache / HUMAN_MODEL, size=HUMAN_BYTES)
    if a.net:
        ensure_std_net(a.cache, *STD_NETS[a.net], size=STD_NET_BYTES.get(a.net))

    root = a.dir / "squashfs-root"
    binary = root / "usr" / "bin" / "katago"
    if not binary.exists():
        a.dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(a.cache / KATAGO_ZIP) as z:
            z.extractall(a.dir / "zip")
        exe = next(p for p in (a.dir / "zip").rglob("katago") if p.is_file())
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        r = subprocess.run([str(exe), "--appimage-extract"], cwd=a.dir, capture_output=True, text=True)
        if not binary.exists():
            # 不是 AppImage 的版本：直接用解出來的執行檔
            binary.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(exe, binary)
            print("（不是 AppImage，直接使用）", r.stderr[-200:])
    lib_dirs = [str(root / "usr" / "lib")] + [d for d in SYSTEM_LIB_DIRS if os.path.isdir(d)]
    miss = missing_libs(binary, lib_dirs)
    if miss:
        print("缺少的函式庫：", "、".join(miss))
        pylib = a.dir / "pylibs"
        if any(x.startswith(("libcud", "libcublas", "libnvrtc")) for x in miss):
            print("用 pip 裝 NVIDIA cu12 函式庫到", pylib, "（約 1GB，1～2 分鐘）")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", str(pylib), *PIP_LIBS],
                           check=True)
        lib_dirs = [str(root / "usr" / "lib")] + sorted(glob.glob(str(pylib / "nvidia" / "*" / "lib"))) \
            + [d for d in SYSTEM_LIB_DIRS if os.path.isdir(d)]
        miss = missing_libs(binary, lib_dirs)
        if miss:
            raise SystemExit("裝完還是缺：" + "、".join(miss) + "。把這段輸出貼給我")
    sh = a.dir / "katago.sh"
    sh.write_text("#!/bin/bash\n"
                  f'export LD_LIBRARY_PATH="{":".join(lib_dirs)}:$LD_LIBRARY_PATH"\n'
                  f'exec "{binary}" "$@"\n', encoding="utf-8")
    sh.chmod(0o755)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "orjson"], check=False)
    v = subprocess.run([str(sh), "version"], capture_output=True, text=True)
    print((v.stdout + v.stderr).strip())
    if v.returncode != 0:
        raise SystemExit("katago 無法執行：把上面的輸出貼給我")
    print(f"\n可以用了：--katago {sh} --model {a.cache / HUMAN_MODEL}")
    if a.net:
        print(f"標準網路（katago_loss）：--model {a.cache / STD_NETS[a.net][0]}")


if __name__ == "__main__":
    main()

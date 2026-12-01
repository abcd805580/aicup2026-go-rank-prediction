"""準備 --model kata 要用的兩樣外部資源（v2026-11-12）：KataGo 的 python 程式（v1.15.3）與人類棋風網路的 PyTorch 權重。

    python -m src.kata_setup --cache /content/drive/MyDrive/比賽/AICUP2026_Go/katago

做的事（都會跳過已經做好的）：
  1. KataGo v1.15.3 的 python 資料夾 → /content/KataGo/python
     第一次用 git 只抓 python 資料夾（不抓整個 repo），核對是不是 v1.15.3 那個 commit，再打包一份存到 --cache；
     之後每次開新的 Colab 直接從 --cache 解開，不用再連 GitHub。
  2. b18c384nbt-humanv0.ckpt（324 MB，KataGo v1.15.0 的釋出檔）→ --cache，核對大小與 SHA-256。
  3. 試著載入一次，印出模型設定。

外部資源（報告要揭露）
  * KataGo（https://github.com/lightvector/KataGo，MIT 授權）
  * b18c384nbt-humanv0.ckpt（KataGo Neural Network License，https://katagotraining.org/network_license/）
"""

from __future__ import annotations

import argparse
import subprocess
import tarfile
from pathlib import Path

from src.kata_model import CKPT_BYTES, CKPT_NAME, CKPT_SHA256, CKPT_URL, KATAGO_COMMIT, KATAGO_REPO, KATAGO_TAG
from src.katago_setup import ensure_file

PY_TAR = f"KataGo_{KATAGO_TAG}_python.tar.gz"


def ensure_python(dest: Path, cache: Path) -> Path:
    py = dest / "python"
    if (py / "model_pytorch.py").exists():
        print(f"已有 KataGo 的 python 程式：{py}")
        return py
    tar = cache / PY_TAR
    if tar.exists():
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar) as tf:
            try:
                tf.extractall(dest, filter="data")
            except TypeError:                     # 舊版 Python 沒有 filter 參數
                tf.extractall(dest)
        print(f"從 {tar.name} 解開 -> {py}")
    else:
        if dest.exists() and any(dest.iterdir()):
            raise SystemExit(f"{dest} 已經有東西但不是 KataGo 的 python 程式：請換一個 --dir 或先把它改名")
        cmds = [["git", "clone", "--depth", "1", "--branch", KATAGO_TAG, "--filter=blob:none", "--sparse", KATAGO_REPO, str(dest)],
                ["git", "-C", str(dest), "sparse-checkout", "set", "python"]]
        for c in cmds:
            r = subprocess.run(c, capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit(f"{' '.join(c[:3])} 失敗：{r.stderr[-400:]}")
        head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head != KATAGO_COMMIT:
            raise SystemExit(f"抓到的 KataGo 不是 {KATAGO_TAG}（commit {head}，應為 {KATAGO_COMMIT}）")
        cache.mkdir(parents=True, exist_ok=True)
        tmp = tar.with_suffix(".part")
        with tarfile.open(tmp, "w:gz") as tf:
            tf.add(py, arcname="python")
        tmp.replace(tar)
        print(f"KataGo {KATAGO_TAG}（{head[:8]}）的 python 程式 -> {py}；備份 {tar.name}（{tar.stat().st_size / 1e6:.1f} MB）")
    if not (py / "model_pytorch.py").exists():
        raise SystemExit(f"{py} 裡沒有 model_pytorch.py")
    return py


def main(argv=None):
    ap = argparse.ArgumentParser(description="準備 KataGo 的 python 程式與人類棋風網路的 PyTorch 權重")
    ap.add_argument("--cache", required=True, type=Path, help="Drive 上放下載檔的資料夾（例如 <PROJ>/katago）")
    ap.add_argument("--dir", type=Path, default=Path("/content/KataGo"), help="KataGo 程式放哪（預設 /content/KataGo）")
    a = ap.parse_args(argv)
    a.cache.mkdir(parents=True, exist_ok=True)
    py = ensure_python(a.dir, a.cache)
    ck = a.cache / CKPT_NAME
    ensure_file(CKPT_URL, ck, sha=CKPT_SHA256, size=CKPT_BYTES)

    from src.kata_model import build_katago, load_humansl_state
    config, sd = load_humansl_state(ck)
    kata = build_katago(config, py)
    missing, unexpected = kata.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"權重和模型定義對不上（缺 {list(missing)[:5]}、多 {list(unexpected)[:5]}）")
    n = sum(p.numel() for p in kata.parameters())
    print(f"{CKPT_NAME} 載入成功：{len(config['block_kind'])} 個區塊、{config['trunk_num_channels']} 通道、{n / 1e6:.1f}M 參數、"
          f"模型版本 {config['version']}、有對局資訊編碼器 {'metadata_encoder' in config}")
    print(f"KATAGO_PY={py}")
    print(f"KATA_CKPT={ck}")


if __name__ == "__main__":
    main()

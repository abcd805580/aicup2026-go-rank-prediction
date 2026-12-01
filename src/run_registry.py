"""實驗登記簿：每次訓練跑了什麼設定、拿到多少分，集中記一份。

比賽會跑幾十組設定。沒有登記簿的下場是：
兩週後看著一堆 ckpt 資料夾，不記得 v7 和 v11 差在哪，
然後不小心又把同一組設定重跑一次。

每次 `src.train_rank` 啟動與每次 eval 都會更新 `<checkpoints 目錄>/experiments.json`，
一行一個 run。查看：

    python -m src.run_registry --dir /content/drive/MyDrive/比賽/AICUP2026_Go/checkpoints
    python -m src.run_registry --dir ... --sort best --top 10

`config_hash` 只由「會影響結果的設定」算出（模型大小、k、lr、soft_alpha…），
不含 --max-hours / --workers 這種純執行面的參數。所以同一個 config_hash
出現兩次就代表**你重跑了一組已經跑過的設定**，啟動時會警告。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.step_cache import atomic_write_json, fingerprint

REGISTRY = "experiments.json"

# 只有這些參數會改變結果 -> 進 config_hash
CONFIG_KEYS = [
    "k", "min_ply", "max_ply", "batch_games", "val_frac", "val_games", "no_group_split",
    "val_players_per_rank", "val_games_per_player",
    "in_ch", "ch", "blocks", "num_classes", "dropout",
    "steps", "lr", "wd", "warmup", "soft_alpha", "clip", "seed", "data", "loss_level",
]


# 後來才加的參數：等於預設值時不進雜湊，舊 run 的 config_hash 才不會因為改版而全部變掉
OPTIONAL_KEYS = {"augment": "none", "model": "direct", "policy_weight": 1.0, "init_seed": None,
                 "handicap": "off", "handicap_color": "label", "handicap_stones": False,
                 "holdout_per_rank": 0, "holdout_seed": 1001}
PARAM_KEYS = ["k", "ch", "blocks", "batch_games", "lr", "wd", "soft_alpha", "steps", "augment", "model", "init_seed",
              "handicap", "handicap_color", "holdout_per_rank"]


def config_hash(cfg: dict) -> str:
    d = {k: cfg.get(k) for k in CONFIG_KEYS}
    for k, default in OPTIONAL_KEYS.items():
        if cfg.get(k, default) not in (None, default):
            d[k] = cfg[k]
    return fingerprint(**d)


def recent_score(ckpt_dir: str | Path, n: int = 5) -> float | None:
    """log.csv 最後 n 次 eval 的「模擬測試題」平均。

    best 是「挑分數最高的那一次」，在驗證集只有 200 位玩家時會偏樂觀（r01 的 best 0.5438，
    最後 10 次都在 0.52~0.53）。比較兩個實驗時看這個比較公平。
    """
    p = Path(ckpt_dir) / "log.csv"
    if not p.exists():
        return None
    import csv
    vals = []
    try:
        with p.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                v = row.get("score_question") or ""
                if v and v.lower() != "nan":
                    vals.append(float(v))
    except Exception:
        return None
    return sum(vals[-n:]) / len(vals[-n:]) if vals else None


def registry_path(ckpt_dir: str | Path) -> Path:
    return Path(ckpt_dir).parent / REGISTRY


def load(ckpt_dir: str | Path) -> dict:
    p = registry_path(ckpt_dir)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def upsert(ckpt_dir: str | Path, cfg: dict, **fields) -> dict:
    """新增或更新這個 run 的紀錄，回傳整份登記簿。"""
    ckpt_dir = Path(ckpt_dir)
    reg = load(ckpt_dir)
    name = ckpt_dir.name
    entry = reg.get(name, {})
    if not entry:
        entry = {
            "name": name,
            "ckpt": str(ckpt_dir),
            "config_hash": config_hash(cfg),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": 0.0,
            "params": {k: cfg.get(k) for k in PARAM_KEYS},
        }
    entry.update(fields)
    # 每次都重算：續訓時改了 --steps / --lr 之後，登記簿要反映目前真正在跑的設定，
    # 否則「這組設定跑過了」的偵測會用到過期的雜湊。
    entry["config_hash"] = config_hash(cfg)
    entry["params"] = {k: cfg.get(k) for k in PARAM_KEYS}
    entry["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    reg[name] = entry
    atomic_write_json(registry_path(ckpt_dir), reg)
    return reg


def duplicates(ckpt_dir: str | Path, cfg: dict) -> list[str]:
    """回傳設定完全相同、但名字不同的既有 run。"""
    h = config_hash(cfg)
    me = Path(ckpt_dir).name
    return [n for n, e in load(ckpt_dir).items()
            if e.get("config_hash") == h and n != me]


def table(reg: dict, sort: str = "best", top: int = 0) -> str:
    rows = list(reg.values())
    if sort == "best":
        rows.sort(key=lambda e: (e.get("best") if e.get("best") is not None else -1), reverse=True)
    else:
        rows.sort(key=lambda e: e.get("updated", ""), reverse=True)
    if top:
        rows = rows[:top]
    if not rows:
        return "（登記簿是空的）"
    w = max(16, max(len(str(e.get("name", "?"))) for e in rows) + 2)
    head = (f"{'run':<{w}}{'best':>8}{'recent5':>9}{'step':>9}{'hours':>7}  "
            f"{'status':<10}{'params'}")
    out = [head, "-" * (len(head) + 20)]
    for e in rows:
        b = e.get("best")
        r = recent_score(e["ckpt"]) if e.get("ckpt") else None
        p = e.get("params", {})
        ps = " ".join(f"{k}={p[k]}" for k in ["k", "ch", "blocks", "batch_games", "lr", "soft_alpha"]
                      if k in p and p[k] is not None)
        if p.get("augment") not in (None, "none"):
            ps += f" aug={p['augment']}"
        if p.get("model") not in (None, "direct"):
            ps += f" model={p['model']}"
        if p.get("init_seed") is not None:
            ps += f" init_seed={p['init_seed']}"
        if p.get("handicap") not in (None, "off"):
            ps += f" handicap={p['handicap']}/{p.get('handicap_color')}"
        out.append(f"{e.get('name', '?'):<{w}}"
                   f"{(f'{b:.4f}' if isinstance(b, (int, float)) and b >= 0 else '-'):>8}"
                   f"{(f'{r:.4f}' if r is not None else '-'):>9}"
                   f"{e.get('step', 0):>9}"
                   f"{e.get('seconds', 0) / 3600:>7.1f}  "
                   f"{e.get('status', '?'):<10}{ps}")
    out.append("\nbest = 挑過的最高分（偏樂觀）；recent5 = 最後 5 次 eval 平均，比較實驗時看這個")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="列出實驗登記簿")
    ap.add_argument("--dir", required=True, type=Path,
                    help="checkpoints 目錄（experiments.json 放在這裡）")
    ap.add_argument("--sort", choices=["best", "updated"], default="best")
    ap.add_argument("--top", type=int, default=0)
    a = ap.parse_args(argv)
    p = a.dir / REGISTRY
    reg = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    print(f"{p}  ({len(reg)} runs)\n")
    print(table(reg, a.sort, a.top))


if __name__ == "__main__":
    main()

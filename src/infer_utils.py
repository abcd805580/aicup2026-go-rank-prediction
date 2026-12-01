"""推論共用工具：盤面對稱的 TTA、多個模型的 ensemble、自動選擇半精度格式、載入模型。

eval_rank（用驗證集挑推論設定）和 predict_rank（產生 submission）共用這裡，
兩邊算出來的機率才會一模一樣。
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

TTA_CHOICES = ("none", "d4")


def sym_torch(x: torch.Tensor, sym: int) -> torch.Tensor:
    """和 packed_dataset.apply_symmetry 完全相同的 8 種對稱，作用在最後兩維。"""
    if sym >= 4:
        x = x.flip(-1)
    return torch.rot90(x, sym % 4, dims=(-2, -1))


def amp_dtype(device: torch.device) -> torch.dtype:
    """A100 用 bf16；T4 這類不支援 bf16 的卡改用 fp16，推論才不會出錯或變很慢。"""
    if device.type != "cuda":
        return torch.bfloat16
    try:
        ok = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # 舊版 torch 沒有這個參數
        ok = torch.cuda.is_bf16_supported()
    return torch.bfloat16 if ok else torch.float16


@torch.no_grad()
def forward_logp_syms(model, x: torch.Tensor, device: torch.device, syms) -> list[torch.Tensor]:
    """x: (N, C, 19, 19)。回傳每一種對稱各自的 log-prob（float32, (N, 類別數)）。

    model 可以是一個模型，也可以是模型的 list（ensemble）：每個模型的 log-prob 取平均
    （= 機率的幾何平均，和跨手數、跨盤、跨對稱的聚合方式一致）。
    """
    models = model if isinstance(model, (list, tuple)) else [model]
    out = []
    for s in syms:
        xs = sym_torch(x, int(s)).contiguous(memory_format=torch.channels_last)
        lps = []
        for m in models:
            with torch.autocast("cuda", dtype=amp_dtype(device), enabled=device.type == "cuda"):
                logits = m(xs)
            lps.append(F.log_softmax(logits.float(), dim=-1))
        out.append(torch.stack(lps).mean(0))
    return out


@torch.no_grad()
def forward_logp(model, x: torch.Tensor, device: torch.device, tta: str = "none") -> torch.Tensor:
    """tta=none：原盤面；tta=d4：8 種對稱的 log-prob 取平均（= 機率的幾何平均，
    和我們跨手數、跨盤的聚合方式一致）。"""
    if tta not in TTA_CHOICES:
        raise ValueError(f"tta 只能是 {TTA_CHOICES}，收到 {tta!r}")
    lps = forward_logp_syms(model, x, device, range(8) if tta == "d4" else [0])
    return torch.stack(lps).mean(0)


@torch.no_grad()
def game_logp_syms(model, planes: torch.Tensor, lengths: torch.Tensor, device: torch.device, syms,
                   chunk: int = 4096) -> list[torch.Tensor]:
    """planes: (總手數, C, 19, 19)，lengths: 每盤幾手（可以不同，k=0 時就是每盤全部的手）。

    回傳每一種對稱各自的「每盤平均 log 機率」(盤數, 類別數)，在 CPU 上。
    每盤手數都一樣時，結果和原本 view(b, k, -1).mean(1) 完全相同。
    局面很多時分段送進 GPU（chunk 個一段），記憶體不會爆。
    """
    lengths = lengths.to(torch.long)
    b, total = int(lengths.numel()), int(lengths.sum())
    same = bool((lengths == lengths[0]).all()) if b else True
    syms = list(syms)
    parts = [[] for _ in syms]
    for a in range(0, total, chunk):
        x = planes[a:a + chunk].to(device, non_blocking=True)
        for i, lp in enumerate(forward_logp_syms(model, x, device, syms)):
            parts[i].append(lp.float().cpu())
    outs = []
    for pp in parts:
        lp = torch.cat(pp, 0)
        if same:
            outs.append(lp.view(b, int(lengths[0]), -1).mean(1))
        else:
            gid = torch.repeat_interleave(torch.arange(b), lengths)
            acc = torch.zeros(b, lp.shape[1], dtype=lp.dtype).index_add_(0, gid, lp)
            outs.append(acc / lengths.unsqueeze(1).to(lp.dtype))
    return outs


def load_model(ckpt_path: Path, device: torch.device):
    """回傳 (model, checkpoint dict)。依存檔裡的 --model 建對應的網路，切到 eval 模式。"""
    from types import SimpleNamespace

    from src.rank_model import build_model
    from src.train_rank import load_ckpt

    ck = load_ckpt(Path(ckpt_path), device)
    tr = ck.get("args", {})
    cfg = SimpleNamespace(in_ch=int(tr.get("in_ch", 18)), ch=int(tr.get("ch", 128)),
                          blocks=int(tr.get("blocks", 8)), num_classes=int(tr.get("num_classes", 10)),
                          dropout=0.0, model=tr.get("model", "direct") or "direct",
                          kata_config=tr.get("kata_config"), kata_unfreeze=0,
                          kata_meta_rank=tr.get("kata_meta_rank"), kata_py=tr.get("kata_py") or None,
                          kata_rank_input=tr.get("kata_rank_input") or "head", kata_level_ranks=tr.get("kata_level_ranks"),
                          kata_rank_tower=int(tr.get("kata_rank_tower", 0) or 0), kata_tower_ch=int(tr.get("kata_tower_ch", 256) or 256))
    model = build_model(cfg).to(device).to(memory_format=torch.channels_last)
    state = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
    model.load_state_dict(state)
    model.eval()
    return model, ck


def load_models(ckpt_paths, device: torch.device):
    """多個 checkpoint（ensemble）。回傳 (模型 list, checkpoint dict list)。"""
    pairs = [load_model(p, device) for p in ckpt_paths]
    return [m for m, _ in pairs], [c for _, c in pairs]


def ckpt_signature(path: Path) -> dict:
    """推論快取用：同一個檔名、大小、修改時間 = 同一個模型。"""
    st = Path(path).stat()
    return {"ckpt": str(path), "size": st.st_size, "mtime": st.st_mtime_ns}

"""Checkpoint persistence utilities."""

import os
from typing import Dict, Optional
import torch


def save_checkpoint(
    model: torch.nn.Module,
    path: str,
    epoch: int,
    metrics: Optional[Dict[str, float]] = None,
) -> None:
    base_model = model.module if hasattr(model, "module") else model
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "net": base_model.state_dict(),
        "epoch": epoch,
        "metrics": metrics or {},
    }
    torch.save(payload, path)


def load_checkpoint(
    model: torch.nn.Module,
    ckpt_path: str,
    strict: bool = True,
) -> Dict:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("net", ckpt)

    # Dynamic dataset-index buffers (e.g., all_pair differs between CW and OW)
    dynamic_buffers = {"all_pair", "train_idx"}

    cleaned = {}
    for key, val in state.items():
        clean_key = key[7:] if key.startswith("module.") else key
        if clean_key in dynamic_buffers:
            continue
        cleaned[clean_key] = val

    base_model = model.module if hasattr(model, "module") else model
    model_state = {k: v for k, v in base_model.state_dict().items() if k not in dynamic_buffers}

    # Keep only tensors that match keys and shapes; raise if strict and mismatch exists.
    loadable = {
        k: v for k, v in cleaned.items()
        if k in model_state and model_state[k].shape == v.shape
    }
    missing = sorted(set(model_state.keys()) - set(loadable.keys()))
    unexpected = sorted(set(cleaned.keys()) - set(model_state.keys()))
    shape_mismatch = sorted(
        k for k in cleaned if k in model_state and model_state[k].shape != cleaned[k].shape
    )

    if strict and (missing or unexpected or shape_mismatch):
        raise RuntimeError(
            f"Incompatible checkpoint {ckpt_path}: "
            f"{len(missing)} missing, {len(unexpected)} unexpected, "
            f"{len(shape_mismatch)} shape mismatches "
            f"(e.g. missing={missing[:3]}, unexpected={unexpected[:3]}, mismatch={shape_mismatch[:3]})."
        )

    base_model.load_state_dict(loadable, strict=False)
    print(f"[checkpoint] Loaded {len(loadable)}/{len(model_state)} tensors from {ckpt_path}")
    return ckpt

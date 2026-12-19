"""
Reusable inference helpers for local demo execution.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.model import load_checkpoint_model
from src.rasters import KEEP_BANDS, corridor_pixels, open_aligned_pair
S2_NORM = 10000.0
TM_SIZE = 224
DEFAULT_THRESHOLD = 0.30


def resolve_input_paths(s2_path=None, corridor_path=None, sample=None, sample_dir="sample_input"):
    sample_dir = Path(sample_dir)

    if sample:
        s2_path = sample_dir / f"{sample}_s2.tif"
        corridor_path = sample_dir / f"{sample}_corridor.tif"
    elif s2_path and corridor_path is None:
        s2_path = Path(s2_path)
        if s2_path.name.endswith("_s2.tif"):
            corridor_path = s2_path.with_name(
                s2_path.name.replace("_s2.tif", "_corridor.tif")
            )
        else:
            raise ValueError(
                "--corridor is required when --s2 does not use the '*_s2.tif' naming convention."
            )
    elif s2_path and corridor_path:
        s2_path = Path(s2_path)
        corridor_path = Path(corridor_path)
    else:
        raise ValueError("Provide either --sample or --s2.")

    if not s2_path.exists():
        raise FileNotFoundError(f"Sentinel-2 file not found: {s2_path}")
    if not corridor_path.exists():
        raise FileNotFoundError(f"Corridor mask not found: {corridor_path}")
    return s2_path, corridor_path


def _resize_array(arr, mode):
    tensor = torch.from_numpy(arr).unsqueeze(0)
    kwargs = {"align_corners": False} if mode == "bilinear" else {}
    return (
        F.interpolate(tensor, (TM_SIZE, TM_SIZE), mode=mode, **kwargs)
        .squeeze(0)
        .numpy()
    )


def load_input_tensors(s2_path, corridor_path, device):
    with open_aligned_pair(s2_path, corridor_path) as (image, mask):
        s2 = np.ma.masked_invalid(image.read(KEEP_BANDS, out_dtype="float32", masked=True)).filled(0) / S2_NORM
        corridor = corridor_pixels(mask).filled(0)[None, ...]
    s2 = np.clip(s2, 0, 3.0)
    s2_tensor = torch.from_numpy(_resize_array(s2, "bilinear")).unsqueeze(0).to(device)
    corridor_tensor = torch.from_numpy(
        (_resize_array(corridor, "nearest") > 0.5).astype(np.float32)
    ).unsqueeze(0).to(device)
    if not corridor_tensor.any():
        raise ValueError("No corridor pixels remain after resizing.")
    return s2_tensor, corridor_tensor


def resolve_threshold(model, override=None):
    value = getattr(model, "decision_threshold", DEFAULT_THRESHOLD) if override is None else override
    if not 0 <= value <= 1:
        raise ValueError("Threshold must be between zero and one.")
    return value


def predict(model, s2_tensor, corridor_tensor, threshold=None):
    threshold = resolve_threshold(model, threshold)
    with torch.no_grad():
        logit = model(s2_tensor, corridor_tensor)
    if not torch.isfinite(logit).all():
        raise ValueError("The classifier returned a nonfinite score.")
    probability = torch.sigmoid(logit).item()
    return {
        "encroached": int(probability >= threshold),
        "probability": round(probability, 4),
        "threshold_used": threshold,
    }


def load_model(weights_path, device, allow_backbone_download=False):
    return load_checkpoint_model(
        weights_path,
        device=device,
        pretrained_backbone=allow_backbone_download,
    )

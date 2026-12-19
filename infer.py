#!/usr/bin/env python3
"""
Single-patch inference for the TerraMind encroachment detector.

Examples:
    python infer.py --sample karnataka_nc_g1_r0010
    python infer.py --s2 path/to/patch_s2.tif --corridor path/to/patch_corridor.tif
    python infer.py --s2 path/to/patch_s2.tif

Supply the trained checkpoint via --weights. Full checkpoints include the
backbone and can run without a separate backbone download.
"""

import argparse
import json

import torch

from src.inference import (
    load_input_tensors,
    load_model,
    predict,
    resolve_input_paths,
)


def parse_args():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--sample",
        help="Sample stem from sample_input/, for example 'karnataka_nc_g1_r0010'.",
    )
    parser.add_argument(
        "--sample-dir",
        default="sample_input",
        help="Directory containing bundled or user-provided sample pairs.",
    )
    source.add_argument(
        "--s2",
        help="Path to a Sentinel-2 GeoTIFF. If it ends with '_s2.tif', the matching corridor file is inferred automatically.",
    )
    parser.add_argument(
        "--corridor",
        help="Path to the corridor mask GeoTIFF. Optional when --s2 follows the '*_s2.tif' naming convention.",
    )
    parser.add_argument("--weights", default="checkpoints/best_model.pt")
    parser.add_argument("--threshold", type=float, help="Override checkpoint threshold (legacy default 0.30)")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--allow-backbone-download",
        action="store_true",
        help="Allow TerraTorch to fetch pretrained backbone weights from the internet. The default expects a complete checkpoint supplied via --weights.",
    )
    args = parser.parse_args()
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.corridor and not args.s2:
        parser.error("--corridor requires --s2")
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    s2_path, corridor_path = resolve_input_paths(
        s2_path=args.s2,
        corridor_path=args.corridor,
        sample=args.sample,
        sample_dir=args.sample_dir,
    )

    s2_tensor, corridor_tensor = load_input_tensors(s2_path, corridor_path, device)
    model = load_model(
        args.weights,
        device=device,
        allow_backbone_download=args.allow_backbone_download,
    )
    result = predict(
        model,
        s2_tensor,
        corridor_tensor,
        threshold=args.threshold,
    )
    result["s2_path"] = str(s2_path)
    result["corridor_path"] = str(corridor_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

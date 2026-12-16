"""Validate the committed Sentinel-2 and corridor pairs without model weights."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.rasters import open_aligned_pair


def inspect_pair(directory, stem):
    with open_aligned_pair(directory / f"{stem}_s2.tif", directory / f"{stem}_corridor.tif") as (image, mask):
        mask_array = mask.read(1, masked=True)
        valid = mask_array.count()
        if not valid:
            raise ValueError(f"{stem}: corridor mask has no valid pixels")
        return {
            "sample": stem,
            "bands": image.count,
            "height": image.height,
            "width": image.width,
            "corridor_fraction": round(float(np.ma.sum(mask_array > 0.5)) / valid, 4),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, default=Path("sample_input"))
    args = parser.parse_args()
    with (args.sample_dir / "sample_labels.csv").open(newline="", encoding="utf-8") as labels:
        report = [
            dict(inspect_pair(args.sample_dir, row["stem"]), expected_encroached=int(row["encroached"]))
            for row in csv.DictReader(labels)
        ]
    if not report:
        parser.error("sample_labels.csv lists no sample pairs")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

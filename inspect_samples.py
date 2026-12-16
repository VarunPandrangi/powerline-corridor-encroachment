"""Validate the committed Sentinel-2 and corridor pairs without model weights."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio


def inspect_pair(directory, stem):
    with (
        rasterio.open(directory / f"{stem}_s2.tif") as image,
        rasterio.open(directory / f"{stem}_corridor.tif") as mask,
    ):
        if image.count < 12 or mask.count != 1:
            raise ValueError(f"{stem}: expected 12+ image bands and a single-band mask")
        image_grid = (image.shape, image.transform, image.crs)
        mask_grid = (mask.shape, mask.transform, mask.crs)
        if image_grid != mask_grid:
            raise ValueError(f"{stem}: image and mask must share a pixel grid")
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

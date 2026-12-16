"""Open Sentinel-2 and corridor rasters on a common georeferenced grid."""

from contextlib import contextmanager

import rasterio

KEEP_BANDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]


@contextmanager
def open_aligned_pair(s2_path, corridor_path):
    with rasterio.open(s2_path) as image, rasterio.open(corridor_path) as corridor:
        if image.count < max(KEEP_BANDS) or corridor.count != 1:
            raise ValueError("Expected a Sentinel-2 stack with at least 12 bands and a single-band corridor mask.")
        if image.crs is None or (image.shape, image.transform, image.crs) != (
            corridor.shape, corridor.transform, corridor.crs
        ):
            raise ValueError("The Sentinel-2 image and corridor mask must share a pixel grid and coordinate system.")
        yield image, corridor

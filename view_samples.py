"""Review co-registered Sentinel-2 and corridor sample rasters in the browser."""

import csv
from io import BytesIO

from PIL import Image
from pathlib import Path

import numpy as np
import streamlit as st

from src.rasters import corridor_pixels, open_aligned_pair

SAMPLES = Path(__file__).resolve().parent / "sample_input"


def display_band(band):
    band = np.ma.masked_invalid(band)
    valid = band.compressed()
    if not valid.size:
        return np.zeros((*band.shape, 3), dtype=np.uint8)
    low, high = np.percentile(valid, [2, 98])
    scaled = (band.astype(np.float32) - low) / max(high - low, 1)
    grayscale = (np.ma.clip(scaled, 0, 1).filled(0) * 255).astype(np.uint8)
    return np.repeat(grayscale[..., None], 3, axis=-1)


def main():
    st.set_page_config(page_title="Corridor Sample Viewer", layout="wide")
    st.html("""<style>
        .block-container { max-width:1250px; padding-top:4.25rem; }
        .raster-intro { padding:1.6rem 2rem; border-bottom:4px solid #dfa16e; background:#192230; color:#f8f3ed; }
        .raster-intro h1 { color:inherit; font:500 clamp(2.25rem,5vw,4.2rem)/1.05 Georgia,serif; }
        .raster-intro p { max-width:58ch; margin:0; color:#e5d7ce; }
        [data-testid="stMetric"] { padding:.5rem 0; border-top:1px solid #a66948; }
        </style>
        <header class="raster-intro"><h1>Corridor Sample Viewer</h1>
        <p>Compare a Sentinel-2 image with its registered power-line corridor mask.</p></header>""")

    with (SAMPLES / "sample_labels.csv").open(newline="", encoding="utf-8") as manifest:
        samples = {row["stem"]: row for row in csv.DictReader(manifest)}
    controls, view = st.columns([1, 3], gap="medium")
    with controls:
        st.subheader("Image controls")
        stem = st.selectbox("Sample patch", samples)
    with open_aligned_pair(SAMPLES / f"{stem}_s2.tif", SAMPLES / f"{stem}_corridor.tif") as (image, corridor):
        with controls:
            band = st.selectbox("Spectral band index", range(1, image.count + 1), index=3)
            opacity = st.slider("Mask opacity", 0, 100, 58, format="%d%%") / 100
            st.caption("The image is stretched from its 2nd to 98th percentile for review.")
        raw = display_band(image.read(band, masked=True))
        mask = corridor_pixels(corridor)
        coverage = (mask > 0.5).filled(False)
        overlay = raw.copy()
        overlay[coverage] = np.round(raw[coverage] * (1 - opacity) + np.array([247, 142, 72]) * opacity)
        resolution = f"{image.width} × {image.height} px"

    with view:
        label, covered, dimensions = st.columns(3)
        label.metric("Reference label", "Encroached" if samples[stem]["encroached"] == "1" else "Clear")
        covered.metric("Corridor coverage", f"{coverage.sum() / mask.count():.1%}" if mask.count() else "Unavailable")
        dimensions.metric("Patch dimensions", resolution)
        controls.caption(f"{coverage.sum():,} corridor pixels out of {mask.count():,} valid mask pixels.")
        export = BytesIO()
        Image.fromarray(overlay).save(export, format="PNG")
        controls.download_button("Download overlay PNG", export.getvalue(),
                                 file_name=f"{stem}-band{band}-opacity{round(opacity * 100)}.png",
                                 mime="image/png")
        left, right = st.columns(2)
        left.image(raw, caption=f"Sentinel-2 band {band}", width="stretch")
        right.image(overlay, caption="Corridor mask in copper", width="stretch")
        st.caption("Reference labels come from the sample manifest. This viewer does not run the classifier.")


if __name__ == "__main__":
    main()

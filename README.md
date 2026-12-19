# Power Line Corridor Encroachment Detection

[Workflow overview](#workflow-overview) · [Quick check](#quick-check)

A remote-sensing prototype that pairs Sentinel-2 image patches with power-line corridor masks and trains a TerraMind-based classifier to flag possible encroachment.

![Power Line Corridor showing sentinel-2 sample and corridor overlay](docs/screenshots/readme-preview.jpg)

## Inspect the bundled samples

Four paired GeoTIFF examples and their labels ship with the repository. The browser viewer displays each patch beside its registered corridor overlay. Select a sample or spectral band, then adjust the overlay opacity to inspect the underlying raster. Select **Download overlay PNG** to save the current view. The file name includes the patch, band and opacity. The image is a display preview. Use the original GeoTIFFs for geospatial analysis. Both the viewer and the CLI input check run without model weights.

```bash
python -m pip install -r requirements-viewer.txt
python -m streamlit run view_samples.py
```

For just the input check, install `rasterio` and `numpy`, then run the following command.

```bash
python inspect_samples.py
```

![Change the sample, spectral band, and mask opacity.](docs/screenshots/corridor.gif)

## Run model inference

Use Python 3.11 and a T4 GPU where available. The trained checkpoint is required for prediction and must be supplied separately. Place a checkpoint from this project at `checkpoints/best_model.pt` or pass its path with `--weights`.

```bash
python -m pip install -r requirements.txt
python infer.py --sample karnataka_nc_g1_r0010 --weights checkpoints/best_model.pt
python demo.py --weights checkpoints/best_model.pt
```

For your own pair, pass `--s2 PATH --corridor PATH`. [Notebook setup](docs/platform_setup.md) covers Kaggle and Colab. [Training configuration](configs/train_config.json) and the [experiment notebook](notebooks/training-experiment.ipynb) record the training workflow. The four sample pairs are intended for inspection and smoke checks. Re-training requires the original training manifest and imagery.

The model input check rejects a mask with zero valid corridor pixels. It treats nonfinite raster values as missing data.

![Review the classifier outputs recorded for the bundled patch examples.](checkpoints/demo_panel.png)

## How the decision threshold works

Training reserves the northeast area for validation and the north-central area for the final test. It rejects duplicate patch IDs and missing area labels. Each epoch uses validation scores to find the threshold with the highest F1. The checkpoint with the best validation ROC AUC stores that threshold. The test, demo and single-patch commands use it without fitting it again. A score equal to the threshold counts as positive.

Use `--threshold` to override the stored value. Older checkpoints without a threshold use 0.30. Check `threshold_used` in the output. Run `python -m unittest test_decisions` to check the decision logic and the four raster pairs without a downloaded backbone.

The following metrics are from the original training run. The original weights and full training set are unavailable here. The revised selection procedure has no new test score.

## Recorded evaluation

The [saved test evaluation](checkpoints/test_metrics.json) reports ROC AUC **0.787**, average precision **0.905**, F1 **0.831**, and accuracy **0.767**. See the [recorded predictions](checkpoints/demo_panel.png), [training curves](checkpoints/training_curves.png), and [edge feasibility notes](docs/edge_feasibility.md) for more context.

![Review the recorded training curves.](checkpoints/training_curves.png)

## How corridor patches are evaluated

A maintenance team could use a patch score to prioritize visual inspection of a corridor. Each image and mask must describe the same pixel grid. The model combines Sentinel-2 features, the corridor geometry, and the contrast between vegetation inside and outside it.

```mermaid
flowchart LR
  A["Sentinel-2 patch + corridor mask"] --> B["Validate aligned raster pair"]
  B --> C["TerraMind image features"]
  B --> D["Corridor features + vegetation contrast"]
  C --> E["Encroachment score"]
  D --> E
  E --> F["Candidate for human review"]
```

With the source dataset, train using `python train.py --data-dir PATH --image-dir PATH --checkpoint-dir checkpoints`. The data directory needs a `labels.csv` manifest with `stem`, `aoi`, `has_line` and `encroached`, and matching line rasters in `lines/`. The image directory holds the Sentinel-2 rasters. The training loader builds each corridor mask in memory and holds out complete geographic areas for validation and testing.

## Workflow overview

![Corridor review workflow](docs/workflow.svg)

1. Select a sample.
2. Read the spectral band.
3. Align the corridor mask.
4. Compare the two views.

## Quick check

1. Open the sample viewer.
2. Select a patch.
3. Select a spectral band.
4. Adjust the mask opacity.
5. Compare the two views.
6. Read the reference label from the sample manifest.

**Expected result.** The selected band appears in both views. The right view adds the corridor mask at the selected opacity.

**If the check fails.** Use the paired sample files to check alignment. Supply trained weights separately if you run the classifier.

# Power Line Corridor Encroachment Detection

A remote-sensing prototype that pairs Sentinel-2 image patches with power-line corridor masks and trains a TerraMind-based classifier to flag possible encroachment.

![Example Sentinel-2 corridor patches and recorded predictions](checkpoints/demo_panel.png)

## Inspect the bundled samples

Four paired GeoTIFF examples and their labels ship with the repository. The input check reports band count, dimensions, corridor coverage, and the reference label for each pair.

```bash
python -m pip install rasterio numpy
python inspect_samples.py
```

## Run model inference

Use Python 3.11 and a T4 GPU where available. The trained checkpoint is required for prediction and must be supplied separately. Place a checkpoint from this project at `checkpoints/best_model.pt` or pass its path with `--weights`.

```bash
python -m pip install -r requirements.txt
python infer.py --sample karnataka_nc_g1_r0010 --weights checkpoints/best_model.pt
python demo.py --weights checkpoints/best_model.pt
```

For your own pair, pass `--s2 PATH --corridor PATH`. [Notebook setup](docs/platform_setup.md) covers Kaggle and Colab. [Training configuration](configs/train_config.json) and the [experiment notebook](notebooks/notebook-%20aeon.ipynb) record the training workflow. The four sample pairs are intended for inspection and smoke checks. Re-training requires the original training manifest and imagery.

## Recorded evaluation

The [saved test evaluation](checkpoints/test_metrics.json) reports ROC AUC **0.787**, average precision **0.905**, F1 **0.831**, and accuracy **0.767**. See the [training curves](checkpoints/training_curves.png) and [edge feasibility notes](docs/edge_feasibility.md) for more context.

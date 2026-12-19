"""Train the corridor classifier using geographically disjoint data splits."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.amp import autocast, GradScaler
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score, precision_recall_curve
from scipy.ndimage import binary_dilation

from src.inference import S2_NORM, TM_SIZE
from src.model import TerraMindEncroachmentModel
from src.rasters import KEEP_BANDS, corridor_pixels, open_aligned_pair

TARGET_PIXELS = 180
CORRIDOR_RADIUS = 4
DILATION_WINDOW = np.ones((2 * CORRIDOR_RADIUS + 1,) * 2, dtype=bool)


def equalize_corridor(line_mask):
    line = line_mask > 0
    coords = np.argwhere(line)
    if len(coords) > TARGET_PIXELS:
        distance = np.abs(np.arange(len(coords)) - len(coords) // 2)
        rows, cols = coords[np.argsort(distance, kind="stable")[:TARGET_PIXELS]].T
        line = np.zeros_like(line)
        line[rows, cols] = True
    return binary_dilation(line, structure=DILATION_WINDOW).astype(np.float32)


VAL_AOIS  = ['karnataka_ne']
TEST_AOIS = ['karnataka_nc']

def build_dataloaders(data_dir, image_dir, batch_size, num_workers):
    df = pd.read_csv(data_dir / "labels.csv")
    df = df[df.has_line == 1].reset_index(drop=True)
    if df[["aoi", "stem"]].isna().any().any() or df["stem"].duplicated().any():
        raise ValueError("Each patch must have a unique stem and a geographic area.")
    if not df["encroached"].isin([0, 1]).all():
        raise ValueError("Expected binary encroachment labels.")

    test  = df[df.aoi.isin(TEST_AOIS)]
    val   = df[df.aoi.isin(VAL_AOIS)]
    train = df[~df.aoi.isin(VAL_AOIS + TEST_AOIS)]

    print("Data splits:")
    for name, sub in [("Train", train), ("Val", val), ("Test", test)]:
        n0 = int((sub.encroached==0).sum())
        n1 = int((sub.encroached==1).sum())
        if not n0 or not n1:
            raise ValueError(f"{name} split requires examples of both labels.")
        print(f"  {name:5s}: n={len(sub):4d}  enc0={n0:3d}  enc1={n1:4d}  "
              f"({sub.encroached.mean():.1%} enc)  "
              f"AOIs={sorted(sub.aoi.unique())}")

    # WeightedRandomSampler on training
    labels = train.encroached.values.astype(int)
    cls_w  = 1.0 / np.bincount(labels)
    sampler = WeightedRandomSampler(cls_w[labels], len(train), replacement=True)
    print(f"  Sampler: enc=0 seen {cls_w[0]/cls_w[1]:.1f}× more often\n")

    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return (
        DataLoader(EncroachmentDataset(train, data_dir, image_dir, augment=True),
                   batch_size, sampler=sampler, drop_last=False, **kw),
        DataLoader(EncroachmentDataset(val, data_dir, image_dir, augment=False),
                   batch_size, shuffle=False, **kw),
        DataLoader(EncroachmentDataset(test, data_dir, image_dir, augment=False),
                   batch_size, shuffle=False, **kw),
        train,
    )


# ═══════════════════════════════════════════════════════════════
# STEP 3 — Dataset
# FIX: compute NDVI-diff (in minus out) instead of NDVI-in-corridor
# NDVI-diff removes geographic bias (AUC 0.57 vs 0.72 for NDVI-in)
# FIX: severity REMOVED from loss — it's a perfect label leak
# ═══════════════════════════════════════════════════════════════

class EncroachmentDataset(Dataset):
    def __init__(self, df, data_dir, image_dir, augment=False):
        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.image_dir = image_dir
        self.augment = augment

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row  = self.df.iloc[idx]
        stem = row["stem"]

        image_path = self.image_dir / f"{stem}_s2.tif"
        line_path = self.data_dir / "lines" / f"{stem}_lines.tif"
        with open_aligned_pair(image_path, line_path) as (image, line):
            s2 = np.ma.masked_invalid(image.read(KEEP_BANDS, out_dtype="float32", masked=True)).filled(0) / S2_NORM
            corridor = equalize_corridor(corridor_pixels(line).filled(0) > 0.5)[np.newaxis]
        s2 = np.clip(s2, 0, 3.0)

        if self.augment:
            s2, corridor = self._aug(s2, corridor)

        s2       = self._resize(s2, TM_SIZE, 'bilinear')
        corridor = (self._resize(corridor, TM_SIZE, 'nearest') > 0.5).astype(np.float32)

        return {
            "s2":       torch.from_numpy(s2),
            "corridor": torch.from_numpy(corridor),
            "enc":      torch.tensor(float(row["encroached"]), dtype=torch.float32),
            # severity intentionally excluded
        }

    def _resize(self, arr, size, mode):
        t  = torch.from_numpy(arr).unsqueeze(0)
        kw = {"align_corners": False} if mode == "bilinear" else {}
        return F.interpolate(t, (size, size), mode=mode, **kw).squeeze(0).numpy()

    def _aug(self, s2, corridor):
        # Flip / rotate
        if np.random.rand() < 0.5:
            s2 = s2[:, :, ::-1].copy(); corridor = corridor[:, :, ::-1].copy()
        if np.random.rand() < 0.5:
            s2 = s2[:, ::-1].copy(); corridor = corridor[:, ::-1].copy()
        k = np.random.randint(4)
        if k:
            s2 = np.rot90(s2, k, (1,2)).copy()
            corridor = np.rot90(corridor, k, (1,2)).copy()
        # Spectral jitter
        if np.random.rand() < 0.5:
            s2 *= np.random.uniform(0.85, 1.15, (s2.shape[0], 1, 1)).astype(np.float32)
        # Gaussian noise
        if np.random.rand() < 0.4:
            s2 += np.random.normal(0, 0.025, s2.shape).astype(np.float32)
        # CutOut — random 32×32 block zeroed (forces local feature learning)
        if min(s2.shape[1:]) >= 32 and np.random.rand() < 0.3:
            r = np.random.randint(0, s2.shape[1] - 31)
            c = np.random.randint(0, s2.shape[2] - 31)
            s2[:, r:r+32, c:c+32] = 0.0
        return np.clip(s2, 0, 3.0), corridor


# ═══════════════════════════════════════════════════════════════
# STEP 4 — Model
# FIX: Backbone FULLY FROZEN — 28M params / 1288 samples = overfit
# FIX: NDVI-diff feature (in-out) replaces NDVI-in-corridor
# FIX: Severity head removed entirely
# ═══════════════════════════════════════════════════════════════

def focal_bce(logit, target, gamma=2.0, smoothing=0.05):
    """Focal BCE with label smoothing — down-weights easy enc=1 predictions."""
    smooth_t = target * (1 - smoothing) + 0.5 * smoothing
    bce   = F.binary_cross_entropy_with_logits(logit, smooth_t, reduction='none')
    prob  = torch.sigmoid(logit)
    pt    = prob * target + (1 - prob) * (1 - target)
    focal = ((1 - pt) ** gamma) * bce
    return focal.mean()


def validation_threshold(labels, probabilities):
    """Maximize validation F1. Prefer higher recall when several cutoffs tie."""
    if len(np.unique(labels)) != 2 or not np.isfinite(probabilities).all():
        raise ValueError("Threshold selection needs both labels and finite scores.")
    precision, recall, cutoffs = precision_recall_curve(labels, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(cutoffs[np.argmax(f1)])


class MetricTracker:
    def __init__(self): self.reset()
    def reset(self):
        self.logits, self.labels, self.losses = [], [], []
    def update(self, logit, label, loss):
        self.logits.append(logit.detach().cpu())
        self.labels.append(label.detach().cpu())
        self.losses.append((loss, label.numel()))

    def compute(self, threshold):
        logits = torch.cat(self.logits).numpy()
        y      = (torch.cat(self.labels).numpy() > 0.5).astype(int)
        probs  = torch.sigmoid(torch.tensor(logits)).numpy()
        if threshold is None:
            threshold = validation_threshold(y, probs)
        preds = (probs >= threshold).astype(int)
        return {
            "threshold": threshold,
            "loss": sum(loss * n for loss, n in self.losses) / len(y),
            "auc":  float(roc_auc_score(y, probs)) if len(np.unique(y))>1 else 0.0,
            "ap":   float(average_precision_score(y, probs)) if len(np.unique(y))>1 else 0.0,
            "f1":   float(f1_score(y, preds, zero_division=0)),
            "acc":  float((preds==y).mean()),
        }


def run_epoch(model, loader, optimizer, scaler, device, train=True, scheduler=None, threshold=0.5):
    model.train() if train else model.eval()
    tracker = MetricTracker()
    ctx = torch.enable_grad() if train else torch.no_grad()

    with ctx:
        for batch in loader:
            s2  = batch["s2"].to(device)
            cor = batch["corridor"].to(device)
            enc = batch["enc"].to(device)

            if train: optimizer.zero_grad(set_to_none=True)

            with autocast(device_type=device.type, enabled=device.type == "cuda"):
                logit = model(s2, cor)
                loss  = focal_bce(logit, enc, gamma=2.0, smoothing=0.05)

            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer); scaler.update()
                if scheduler: scheduler.step()

            tracker.update(logit, enc, loss.item())

    return tracker.compute(threshold)


def train_model(config, data_dir, image_dir, checkpoint_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    train_dl, val_dl, test_dl, _ = build_dataloaders(
        data_dir, image_dir, config["batch_size"], config["num_workers"])

    model = TerraMindEncroachmentModel(pretrained_backbone=True).to(device)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in trainable_parameters)
    frozen = total - trainable
    print(f"Params: {total:,} total | {trainable:,} trainable | {frozen:,} frozen\n")

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=config["lr"],
        weight_decay=config["wd"],
    )

    total_steps  = config["epochs"] * len(train_dl)
    warmup_steps = config["warmup_epochs"] * len(train_dl)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        p = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler("cuda", enabled=device.type == "cuda")
    ckpt_dir = checkpoint_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_auc, patience_ctr, history = -1, 0, []
    hdr = (f"{'Ep':>4}  {'TrLoss':>7} {'TrAUC':>6} {'TrF1':>6}  "
           f"{'VaLoss':>7} {'VaAUC':>6} {'VaF1':>6} {'VaAP':>6}  "
           f"{'LR':>9}  {'Time':>6}")
    print(f"\n{hdr}\n{'─'*len(hdr)}")

    for ep in range(1, config["epochs"]+1):
        t0   = time.time()
        tr_m = run_epoch(model, train_dl, optimizer, scaler, device,
                         train=True, scheduler=scheduler)
        va_m = run_epoch(model, val_dl, optimizer, scaler, device, train=False, threshold=None)
        elapsed = time.time() - t0
        cur_lr  = optimizer.param_groups[0]["lr"]

        history.append({"epoch": ep,
                        **{f"tr_{k}": v for k,v in tr_m.items()},
                        **{f"va_{k}": v for k,v in va_m.items()},
                        "lr": cur_lr})

        marker = ""
        if va_m["auc"] > best_auc:
            best_auc, patience_ctr = va_m["auc"], 0
            torch.save({"epoch": ep, "model_state": model.state_dict(),
                        "val_metrics": va_m, "threshold": va_m["threshold"]}, f"{ckpt_dir}/best_model.pt")
            marker = " ★"
        else:
            patience_ctr += 1

        gap = tr_m['auc'] - va_m['auc']
        gap_flag = " ⚠️OVF" if gap > 0.15 else ""

        print(f"{ep:>4}  {tr_m['loss']:>7.4f} {tr_m['auc']:>6.3f} {tr_m['f1']:>6.3f}  "
              f"{va_m['loss']:>7.4f} {va_m['auc']:>6.3f} {va_m['f1']:>6.3f} "
              f"{va_m['ap']:>6.3f}  {cur_lr:>9.2e}  {elapsed:>5.1f}s{marker}{gap_flag}",
              flush=True)

        if patience_ctr >= config["patience"]:
            print(f"\nEarly stop at epoch {ep}")
            break

    print("\n── Test evaluation ──")
    ckpt = torch.load(f"{ckpt_dir}/best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.decision_threshold = ckpt["threshold"]
    te_m = run_epoch(model, test_dl, None, scaler, device, train=False, threshold=model.decision_threshold)
    for k in ["auc","ap","f1","acc"]:
        print(f"  {k.upper():6s}: {te_m[k]:.4f}")

    pd.DataFrame(history).to_csv(f"{ckpt_dir}/train_history.csv", index=False)
    with open(f"{ckpt_dir}/test_metrics.json","w") as f:
        json.dump(te_m, f, indent=2)

    print(f"\n✅ Done. Best val AUC: {best_auc:.4f}")
    return model, history, te_m


# ═══════════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════════
CONFIG = {
    "epochs":        60,
    "batch_size":    16,
    "lr":            2e-4,    # higher — head-only with frozen backbone
    "wd":            1e-2,    # strong weight decay
    "warmup_epochs": 5,
    "patience":      15,
    "num_workers":   2,
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="Directory with labels.csv and lines/")
    parser.add_argument("--image-dir", required=True, type=Path, help="Directory with Sentinel-2 TIFFs")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--workers", type=int, default=CONFIG["num_workers"])
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    args = parser.parse_args()
    if args.workers < 0 or args.epochs < 1:
        parser.error("--workers must be nonnegative and --epochs must be positive")
    config = dict(CONFIG, num_workers=args.workers, epochs=args.epochs)
    np.random.seed(42)
    torch.manual_seed(42)
    train_model(config, args.data_dir, args.image_dir, args.checkpoint_dir)


if __name__ == "__main__":
    main()
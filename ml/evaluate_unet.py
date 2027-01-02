from pathlib import Path

import numpy as np
import torch

from backend.app.ml.chip_dataset import ChipDataset
from backend.app.ml.metrics import counts_from_masks, scores_from_counts
from backend.app.ml.unet import UNet

RAW = Path("data/raw")
MODEL_PATH = Path("models/unet_best.pt")
WATER_SHARE_CUTOFF = 0.01

model = UNet(base_channels=8)
model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
model.eval()

dataset = ChipDataset("data/splits/flood_test_data.csv", RAW)
total = {"tp": 0, "fp": 0, "fn": 0}
groups = {
    "little_or_no_water": {"tp": 0, "fp": 0, "fn": 0, "chips": 0},
    "has_water": {"tp": 0, "fp": 0, "fn": 0, "chips": 0},
}
chip_ious = []
skipped = 0

with torch.no_grad():
    for i in range(len(dataset)):
        image, target, valid = dataset[i]
        valid_np = valid.numpy()
        if valid_np.sum() == 0:
            skipped += 1
            continue
        logits = model(image.unsqueeze(0))
        predicted = (logits[0, 0] > 0).numpy()
        target_np = target.numpy()
        counts = counts_from_masks(predicted, target_np, valid_np)

        name = "little_or_no_water" if target_np[valid_np].mean() < WATER_SHARE_CUTOFF else "has_water"
        for key in total:
            total[key] += counts[key]
            groups[name][key] += counts[key]
        groups[name]["chips"] += 1
        chip_ious.append(scores_from_counts(**counts)["iou"])

print("Chips scored:", len(chip_ious), "| skipped (no fair pixels):", skipped)
print("Pooled counts:", total)
print("Pooled scores:", scores_from_counts(**total))
print("Mean per-chip IoU:", np.mean(chip_ious))
print("Median per-chip IoU:", np.median(chip_ious))
for name, g in groups.items():
    print(name, "| chips:", g["chips"], "|", scores_from_counts(g["tp"], g["fp"], g["fn"]))
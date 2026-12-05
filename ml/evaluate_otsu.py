import csv
from pathlib import Path

import numpy as np
import rasterio
from skimage.filters import threshold_otsu

from backend.app.ml.metrics import counts_from_masks, scores_from_counts

RAW = Path("data/raw")

with open("data/splits/flood_test_data.csv") as f:
    rows = [row for row in csv.reader(f) if row]

total = {"tp": 0, "fp": 0, "fn": 0}
chip_ious = []
skipped = 0

for s1_name, label_name in rows:
    with rasterio.open(RAW / s1_name) as src:
        vh = src.read(2)
    with rasterio.open(RAW / label_name) as src:
        label = src.read(1)

    radar_valid = ~np.isnan(vh)
    if radar_valid.sum() == 0:
        skipped += 1
        continue

    threshold = threshold_otsu(vh[radar_valid])
    predicted = vh < threshold
    counts = counts_from_masks(predicted, label, radar_valid)

    for key in total:
        total[key] += counts[key]
    chip_ious.append(scores_from_counts(**counts)["iou"])

print("Chips scored:", len(chip_ious), "| skipped (no radar):", skipped)
print("Pooled counts:", total)
print("Pooled scores:", scores_from_counts(**total))
print("Mean per-chip IoU:", np.mean(chip_ious))
print("Median per-chip IoU:", np.median(chip_ious))
print("Chips with IoU of 0:", sum(v == 0 for v in chip_ious))
import csv
from pathlib import Path

import numpy as np
import rasterio
from skimage.filters import threshold_otsu

from backend.app.ml.metrics import counts_from_masks, scores_from_counts

RAW = Path("data/raw")
WATER_SHARE_CUTOFF = 0.01

with open("data/splits/flood_test_data.csv") as f:
    rows = [row for row in csv.reader(f) if row]

groups = {
    "little_or_no_water": {"tp": 0, "fp": 0, "fn": 0, "chips": 0},
    "has_water": {"tp": 0, "fp": 0, "fn": 0, "chips": 0},
}

for s1_name, label_name in rows:
    with rasterio.open(RAW / s1_name) as src:
        vh = src.read(2)
    with rasterio.open(RAW / label_name) as src:
        label = src.read(1)

    radar_valid = ~np.isnan(vh)
    usable = radar_valid & (label != -1)
    if usable.sum() == 0:
        continue

    water_share = (label[usable] == 1).mean()
    name = "little_or_no_water" if water_share < WATER_SHARE_CUTOFF else "has_water"

    threshold = threshold_otsu(vh[radar_valid])
    counts = counts_from_masks(vh < threshold, label, radar_valid)
    for key in ("tp", "fp", "fn"):
        groups[name][key] += counts[key]
    groups[name]["chips"] += 1

for name, g in groups.items():
    scores = scores_from_counts(g["tp"], g["fp"], g["fn"])
    print(name, "| chips:", g["chips"])
    print("  tp, fp, fn:", g["tp"], g["fp"], g["fn"])
    print("  scores:", scores)
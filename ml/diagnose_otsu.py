import csv
from pathlib import Path

import numpy as np
import rasterio
from skimage.filters import threshold_otsu

from backend.app.ml.metrics import counts_from_masks, scores_from_counts

RAW = Path("data/raw")

with open("data/splits/flood_test_data.csv") as f:
    rows = [row for row in csv.reader(f) if row]

results = []
for s1_name, label_name in rows:
    with rasterio.open(RAW / s1_name) as src:
        vh = src.read(2)
    with rasterio.open(RAW / label_name) as src:
        label = src.read(1)

    radar_valid = ~np.isnan(vh)
    if radar_valid.sum() == 0:
        print("No radar at all:", s1_name)
        continue

    threshold = threshold_otsu(vh[radar_valid])
    predicted = vh < threshold
    counts = counts_from_masks(predicted, label, radar_valid)
    iou = scores_from_counts(**counts)["iou"]

    usable = radar_valid & (label != -1)
    water_share = (label[usable] == 1).mean() if usable.sum() else 0.0
    results.append((iou, water_share, threshold, s1_name))

results.sort()
print("IoU    human water %   Otsu cut-off   chip")
for iou, share, thr, name in results[:10] + results[-10:]:
    print(f"{iou:.2f}   {share * 100:8.1f}      {thr:9.2f}   {name}")
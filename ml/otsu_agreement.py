import numpy as np
import rasterio
from skimage.filters import threshold_otsu

with rasterio.open("data/raw/Bolivia_103757_S1Hand.tif") as src:
    vh = src.read(2)
with rasterio.open("data/raw/Bolivia_103757_LabelHand.tif") as src:
    label = src.read(1)

radar_ok = ~np.isnan(vh)
label_ok = label != -1
valid = radar_ok & label_ok
print("Pixels with both radar and a label:", valid.sum())

threshold = threshold_otsu(vh[radar_ok])
otsu_water = vh < threshold
human_water = label == 1

o = otsu_water[valid]
h = human_water[valid]

print("Both say water:       ", (o & h).sum())
print("Only Otsu says water: ", (o & ~h).sum())
print("Only humans say water:", (~o & h).sum())
print("Neither says water:   ", (~o & ~h).sum())
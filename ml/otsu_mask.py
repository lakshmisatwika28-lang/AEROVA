import matplotlib.pyplot as plt
import numpy as np
import rasterio
from skimage.filters import threshold_otsu

with rasterio.open("data/raw/Bolivia_103757_S1Hand.tif") as src:
    vh = src.read(2)
with rasterio.open("data/raw/Bolivia_103757_LabelHand.tif") as src:
    label = src.read(1)

threshold = threshold_otsu(vh[~np.isnan(vh)])
water = vh < threshold

print("Pixels Otsu calls water:", water.sum())
print("Pixels humans call water:", (label == 1).sum())

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(water, cmap="gray")
axes[0].set_title("Otsu mask (white = water)")
axes[1].imshow(label, cmap="viridis")
axes[1].set_title("Human labels")
plt.show()
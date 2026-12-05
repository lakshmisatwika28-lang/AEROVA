import matplotlib.pyplot as plt
import numpy as np
import rasterio
from skimage.filters import threshold_otsu

with rasterio.open("data/raw/Bolivia_103757_S1Hand.tif") as src:
    vh = src.read(2)

valid = vh[~np.isnan(vh)]
threshold = threshold_otsu(valid)
print("Otsu threshold (dB):", threshold)

plt.hist(valid, bins=100)
plt.axvline(threshold, color="red")
plt.xlabel("VH brightness (dB)")
plt.ylabel("Number of pixels")
plt.show()
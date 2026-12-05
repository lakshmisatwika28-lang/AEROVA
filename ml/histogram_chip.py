import matplotlib.pyplot as plt
import numpy as np
import rasterio

with rasterio.open("data/raw/Bolivia_103757_S1Hand.tif") as src:
    vh = src.read(2)

valid = vh[~np.isnan(vh)]
print("Valid pixels:", valid.size)

plt.hist(valid, bins=100)
plt.xlabel("VH brightness (dB)")
plt.ylabel("Number of pixels")
plt.show()
import matplotlib.pyplot as plt
import numpy as np
import rasterio

with rasterio.open("data/raw/Bolivia_103757_S1Hand.tif") as src:
    print("Band names:", src.descriptions)
    vv = src.read(1)
    vh = src.read(2)

with rasterio.open("data/raw/Bolivia_103757_LabelHand.tif") as src:
    label = src.read(1)

print("VV min and max:", np.nanmin(vv), np.nanmax(vv))
print("VH min and max:", np.nanmin(vh), np.nanmax(vh))
print("Empty (NaN) pixels in VV:", np.isnan(vv).sum())

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(vv, cmap="gray")
axes[0].set_title("Band 1 (VV?)")
axes[1].imshow(vh, cmap="gray")
axes[1].set_title("Band 2 (VH?)")
axes[2].imshow(label, cmap="viridis")
axes[2].set_title("Human labels")
plt.show()
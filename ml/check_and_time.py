import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from backend.app.ml.chip_dataset import ChipDataset
from backend.app.ml.train import train_step
from backend.app.ml.unet import UNet

RAW = Path("data/raw")

for split in ("train", "valid"):
    dataset = ChipDataset(f"data/splits/flood_{split}_data.csv", RAW)
    shapes = set()
    empty = 0
    for i in range(len(dataset)):
        image, _, valid = dataset[i]
        shapes.add(tuple(image.shape))
        if valid.sum() == 0:
            empty += 1
    print(split, "| chips:", len(dataset), "| shapes:", shapes, "| no valid pixels:", empty)

dataset = ChipDataset("data/splits/flood_train_data.csv", RAW)
loader = DataLoader(dataset, batch_size=4, shuffle=True)
model = UNet(base_channels=8)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

start = time.time()
for step, (image, target, valid) in enumerate(loader):
    loss = train_step(model, optimizer, image, target, valid)
    elapsed = round(time.time() - start, 1)
    print("step", step + 1, "| loss", round(loss, 3), "| seconds so far", elapsed)
    if step == 4:
        break
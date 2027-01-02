import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from backend.app.ml.chip_dataset import ChipDataset
from backend.app.ml.train import train_epoch, validate
from backend.app.ml.unet import UNet

RAW = Path("data/raw")
MODEL_PATH = Path("models/unet_best.pt")
epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 2

torch.manual_seed(0)
train_set = ChipDataset("data/splits/flood_train_data.csv", RAW)
valid_set = ChipDataset("data/splits/flood_valid_data.csv", RAW)
train_loader = DataLoader(train_set, batch_size=4, shuffle=True)
valid_loader = DataLoader(valid_set, batch_size=4)

model = UNet(base_channels=8)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
MODEL_PATH.parent.mkdir(exist_ok=True)

best = float("inf")
for epoch in range(1, epochs + 1):
    start = time.time()
    train_loss = train_epoch(model, optimizer, train_loader)
    valid_loss = validate(model, valid_loader)
    saved = valid_loss < best
    if saved:
        best = valid_loss
        torch.save(model.state_dict(), MODEL_PATH)
    seconds = time.time() - start
    note = " | saved" if saved else ""
    print(
        f"epoch {epoch}/{epochs} | train {train_loss:.3f} "
        f"| valid {valid_loss:.3f} | {seconds:.0f}s{note}"
    )
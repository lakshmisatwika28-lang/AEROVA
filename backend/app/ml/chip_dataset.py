import csv
from pathlib import Path

import rasterio
import torch
from torch.utils.data import Dataset

from backend.app.ml.dataset import prepare_chip


class ChipDataset(Dataset):
    def __init__(self, csv_path, raw_dir):
        self.raw_dir = Path(raw_dir)
        with open(csv_path) as f:
            self.rows = [row for row in csv.reader(f) if row]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        s1_name, label_name = self.rows[index]
        with rasterio.open(self.raw_dir / s1_name) as src:
            radar = src.read()
        with rasterio.open(self.raw_dir / label_name) as src:
            label = src.read(1)
        image, target, valid = prepare_chip(radar, label)
        return torch.from_numpy(image), torch.from_numpy(target), torch.from_numpy(valid)
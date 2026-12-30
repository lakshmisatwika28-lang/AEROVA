import csv
import sys
import urllib.request
from pathlib import Path

BASE = "https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled"
OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)

split = sys.argv[1] if len(sys.argv) > 1 else "test"
with open(f"data/splits/flood_{split}_data.csv") as f:
    rows = [row for row in csv.reader(f) if row]

for i, (s1_name, label_name) in enumerate(rows, start=1):
    for folder, name in (("S1Hand", s1_name), ("LabelHand", label_name)):
        target = OUT / name
        if not target.exists():
            urllib.request.urlretrieve(f"{BASE}/{folder}/{name}", target)
    if i % 10 == 0:
        print(f"Downloaded {i} of {len(rows)} chips")

print("Total .tif files in data/raw:", len(list(OUT.glob("*.tif"))))
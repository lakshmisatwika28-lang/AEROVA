from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "data" / "splits" / "flood_test_data.csv"
RAW = ROOT / "data" / "raw"

pytestmark = pytest.mark.skipif(not CSV.exists(), reason="test split not downloaded")


def test_first_chip_shapes_and_types():
    torch = pytest.importorskip("torch")
    from backend.app.ml.chip_dataset import ChipDataset

    dataset = ChipDataset(CSV, RAW)
    image, target, valid = dataset[0]
    assert len(dataset) == 90
    assert image.shape == (2, 512, 512)
    assert target.shape == (512, 512)
    assert valid.shape == (512, 512)
    assert image.dtype == torch.float32
    assert valid.dtype == torch.bool
    assert not torch.isnan(image).any()


def test_all_chips_have_the_same_size():
    pytest.importorskip("torch")
    from backend.app.ml.chip_dataset import ChipDataset

    dataset = ChipDataset(CSV, RAW)
    shapes = {tuple(dataset[i][0].shape) for i in range(len(dataset))}
    assert shapes == {(2, 512, 512)}
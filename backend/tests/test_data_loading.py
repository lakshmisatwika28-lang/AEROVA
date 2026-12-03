from pathlib import Path

import numpy as np
import pytest
import rasterio

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
S1_PATH = RAW / "Bolivia_103757_S1Hand.tif"
LABEL_PATH = RAW / "Bolivia_103757_LabelHand.tif"

pytestmark = pytest.mark.skipif(
    not (S1_PATH.exists() and LABEL_PATH.exists()),
    reason="Sen1Floods11 sample chip not downloaded (see data/README.md)",
)


def test_s1_chip_shape_dtype_and_crs():
    with rasterio.open(S1_PATH) as src:
        assert src.count == 2
        assert (src.height, src.width) == (512, 512)
        assert src.dtypes == ("float32", "float32")
        assert src.crs.to_epsg() == 4326


def test_label_matches_s1_grid():
    with rasterio.open(S1_PATH) as s1, rasterio.open(LABEL_PATH) as lab:
        assert (lab.height, lab.width) == (s1.height, s1.width)
        assert lab.crs == s1.crs
        assert np.allclose(tuple(lab.transform), tuple(s1.transform), rtol=1e-9, atol=0)


def test_label_values_and_nodata_counts():
    with rasterio.open(LABEL_PATH) as lab:
        mask = lab.read(1)
    values, counts = np.unique(mask, return_counts=True)
    assert dict(zip(values.tolist(), counts.tolist())) == {-1: 174067, 0: 52715, 1: 35362}
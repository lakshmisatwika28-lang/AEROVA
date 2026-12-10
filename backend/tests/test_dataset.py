import numpy as np
import pytest

from backend.app.ml.dataset import prepare_chip


def test_radar_is_scaled_and_empty_pixels_filled():
    radar = np.array([[[-20.0, np.nan]], [[-30.0, np.nan]]])
    label = np.array([[1, 0]])
    image, target, valid = prepare_chip(radar, label)
    assert image.shape == (2, 1, 2)
    assert image.dtype == np.float32
    assert image[0, 0, 0] == pytest.approx(0.0)
    assert image[1, 0, 0] == pytest.approx(-1.0)
    assert image[0, 0, 1] == 0.0
    assert image[1, 0, 1] == 0.0
    assert valid.tolist() == [[True, False]]
    assert target.tolist() == [[1.0, 0.0]]


def test_unlabeled_pixels_are_not_valid():
    radar = np.array([[[-20.0, -20.0]], [[-30.0, -30.0]]])
    label = np.array([[-1, 1]])
    _image, target, valid = prepare_chip(radar, label)
    assert valid.tolist() == [[False, True]]
    assert target.tolist() == [[0.0, 1.0]]
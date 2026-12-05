import numpy as np
import pytest

from backend.app.ml.metrics import counts_from_masks, scores_from_counts


def test_small_example_worked_by_hand():
    scores = scores_from_counts(tp=2, fp=1, fn=1)
    assert scores["precision"] == pytest.approx(2 / 3)
    assert scores["recall"] == pytest.approx(2 / 3)
    assert scores["iou"] == pytest.approx(2 / 4)
    assert scores["dice"] == pytest.approx(4 / 6)


def test_perfect_prediction_scores_one():
    scores = scores_from_counts(tp=5, fp=0, fn=0)
    assert all(value == 1.0 for value in scores.values())


def test_no_water_anywhere_does_not_crash():
    scores = scores_from_counts(tp=0, fp=0, fn=0)
    assert all(value == 0.0 for value in scores.values())

def test_counts_ignore_unlabeled_pixels():
    predicted = np.array([[True, True, False], [False, True, False]])
    label = np.array([[1, 0, 1], [0, -1, -1]])
    radar_valid = np.array([[True, True, True], [True, True, False]])
    counts = counts_from_masks(predicted, label, radar_valid)
    assert counts == {"tp": 1, "fp": 1, "fn": 1}


def test_counts_ignore_pixels_without_radar():
    predicted = np.array([[True, True]])
    label = np.array([[1, 1]])
    radar_valid = np.array([[True, False]])
    counts = counts_from_masks(predicted, label, radar_valid)
    assert counts == {"tp": 1, "fp": 0, "fn": 0}
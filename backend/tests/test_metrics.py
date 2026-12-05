import pytest

from backend.app.ml.metrics import scores_from_counts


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
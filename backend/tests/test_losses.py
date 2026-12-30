import pytest


def _loss(logits, target, valid):
    torch = pytest.importorskip("torch")
    from backend.app.ml.losses import masked_bce_loss

    return masked_bce_loss(
        torch.tensor([[logits]]),
        torch.tensor([target]),
        torch.tensor([valid]),
    ).item()


def test_confident_correct_predictions_give_tiny_loss():
    assert _loss([[10.0, -10.0]], [[1.0, 0.0]], [[True, True]]) < 0.001


def test_confident_wrong_predictions_give_large_loss():
    assert _loss([[-10.0, 10.0]], [[1.0, 0.0]], [[True, True]]) > 5


def test_invalid_pixels_are_ignored():
    with_mask = _loss([[10.0, 10.0]], [[1.0, 0.0]], [[True, False]])
    without_mask = _loss([[10.0, 10.0]], [[1.0, 0.0]], [[True, True]])
    assert with_mask < 0.001
    assert without_mask > 4


def test_all_invalid_gives_zero_not_nan():
    assert _loss([[10.0, 10.0]], [[1.0, 0.0]], [[False, False]]) == 0.0
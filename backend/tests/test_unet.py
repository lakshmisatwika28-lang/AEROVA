import pytest


def test_conv_block_keeps_size_and_changes_channels():
    torch = pytest.importorskip("torch")
    from backend.app.ml.unet import ConvBlock

    block = ConvBlock(2, 8)
    x = torch.rand(1, 2, 64, 64)
    y = block(x)
    assert y.shape == (1, 8, 64, 64)


def test_conv_block_output_is_not_negative():
    torch = pytest.importorskip("torch")
    from backend.app.ml.unet import ConvBlock

    block = ConvBlock(2, 8)
    y = block(torch.rand(1, 2, 64, 64))
    assert (y >= 0).all()


def test_down_block_halves_size_and_changes_channels():
    torch = pytest.importorskip("torch")
    from backend.app.ml.unet import DownBlock

    block = DownBlock(8, 16)
    y = block(torch.rand(1, 8, 64, 64))
    assert y.shape == (1, 16, 32, 32)


def test_down_block_rounds_odd_sizes_down():
    torch = pytest.importorskip("torch")
    from backend.app.ml.unet import DownBlock

    block = DownBlock(8, 16)
    y = block(torch.rand(1, 8, 65, 65))
    assert y.shape == (1, 16, 32, 32)
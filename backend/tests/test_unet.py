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


def test_up_block_doubles_size_and_uses_skip_channels():
    torch = pytest.importorskip("torch")
    from backend.app.ml.unet import UpBlock

    block = UpBlock(16, 8)
    x = torch.rand(1, 16, 32, 32)
    skip = torch.rand(1, 8, 64, 64)
    y = block(x, skip)
    assert y.shape == (1, 8, 64, 64)


def test_up_block_output_depends_on_the_skip():
    torch = pytest.importorskip("torch")
    from backend.app.ml.unet import UpBlock

    block = UpBlock(16, 8)
    x = torch.rand(1, 16, 32, 32)
    y1 = block(x, torch.rand(1, 8, 64, 64))
    y2 = block(x, torch.rand(1, 8, 64, 64))
    assert not torch.allclose(y1, y2)


def test_unet_output_has_one_channel_and_same_size():
    torch = pytest.importorskip("torch")
    from backend.app.ml.unet import UNet

    model = UNet()
    y = model(torch.rand(2, 2, 64, 64))
    assert y.shape == (2, 1, 64, 64)


def test_unet_gradients_reach_every_weight():
    torch = pytest.importorskip("torch")
    from backend.app.ml.unet import UNet

    model = UNet()
    model(torch.rand(2, 2, 64, 64)).mean().backward()
    assert all(p.grad is not None for p in model.parameters())
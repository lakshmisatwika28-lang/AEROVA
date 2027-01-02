import pytest


def _setup():
    torch = pytest.importorskip("torch")
    from backend.app.ml.unet import UNet

    torch.manual_seed(0)
    model = UNet(base_channels=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    image = torch.randn(2, 2, 32, 32)
    target = (image[:, 0] > 0).float()
    valid = torch.ones(2, 32, 32, dtype=torch.bool)
    return torch, model, optimizer, image, target, valid


def test_loss_goes_down_on_a_tiny_batch():
    _, model, optimizer, image, target, valid = _setup()
    from backend.app.ml.train import train_step

    losses = [train_step(model, optimizer, image, target, valid) for _ in range(30)]
    assert losses[-1] < losses[0] * 0.8


def test_one_step_changes_the_weights():
    torch, model, optimizer, image, target, valid = _setup()
    from backend.app.ml.train import train_step

    before = [p.detach().clone() for p in model.parameters()]
    train_step(model, optimizer, image, target, valid)
    after = list(model.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after, strict=True))
import torch

from backend.app.ml.losses import masked_bce_loss


def train_step(model, optimizer, image, target, valid):
    model.train()
    optimizer.zero_grad()
    logits = model(image)
    loss = masked_bce_loss(logits, target, valid)
    loss.backward()
    optimizer.step()
    return loss.item()


def train_epoch(model, optimizer, loader):
    losses = [
        train_step(model, optimizer, image, target, valid)
        for image, target, valid in loader
    ]
    return sum(losses) / len(losses)


def validate(model, loader):
    model.eval()
    losses = []
    with torch.no_grad():
        for image, target, valid in loader:
            losses.append(masked_bce_loss(model(image), target, valid).item())
    return sum(losses) / len(losses)
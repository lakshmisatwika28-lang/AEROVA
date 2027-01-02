from backend.app.ml.losses import masked_bce_loss


def train_step(model, optimizer, image, target, valid):
    model.train()
    optimizer.zero_grad()
    logits = model(image)
    loss = masked_bce_loss(logits, target, valid)
    loss.backward()
    optimizer.step()
    return loss.item()
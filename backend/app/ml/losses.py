import torch.nn.functional as F


def masked_bce_loss(logits, target, valid):
    logits = logits.squeeze(1)
    per_pixel = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    valid = valid.float()
    total = (per_pixel * valid).sum()
    return total / valid.sum().clamp(min=1.0)
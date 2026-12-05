import numpy as np


def safe_divide(numerator, denominator):
    if denominator == 0:
        return 0.0
    return numerator / denominator


def scores_from_counts(tp, fp, fn):
    return {
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "iou": safe_divide(tp, tp + fp + fn),
        "dice": safe_divide(2 * tp, 2 * tp + fp + fn),
    }

def counts_from_masks(predicted, label, radar_valid):
    valid = radar_valid & (label != -1)
    p = predicted[valid]
    t = label[valid] == 1
    return {
        "tp": int(np.sum(p & t)),
        "fp": int(np.sum(p & ~t)),
        "fn": int(np.sum(~p & t)),
    }
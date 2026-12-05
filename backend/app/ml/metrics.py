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
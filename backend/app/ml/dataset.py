import numpy as np


def prepare_chip(radar, label):
    radar_valid = ~np.isnan(radar).any(axis=0)
    valid = radar_valid & (label != -1)

    scaled = (radar + 20.0) / 10.0
    image = np.where(np.isnan(scaled), 0.0, scaled).astype(np.float32)

    target = (label == 1).astype(np.float32)
    return image, target, valid
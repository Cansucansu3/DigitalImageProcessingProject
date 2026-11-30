"""Fuse calibrated feature maps over active features."""
import numpy as np

from .config import DifferenceConfig, FEATURES


def fuse(maps: dict[str, np.ndarray], config: DifferenceConfig) -> np.ndarray:
    active = [(maps[name], weight) for name, weight in zip(FEATURES, config.feature_weights)
              if weight > 0]
    if config.fusion == "mean":
        total = sum(weight for _, weight in active)
        return np.clip(sum((weight / total) * values for values, weight in active), 0, 1)
    peak = np.maximum.reduce([values for values, _ in active])
    if config.fusion == "max":
        return peak
    total = sum(weight for _, weight in active)
    mean = sum((weight / total) * values for values, weight in active)
    fraction = config.hybrid_max_fraction
    return np.clip((1 - fraction) * mean + fraction * peak, 0, 1)


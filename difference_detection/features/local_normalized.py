"""Locally standardized grayscale evidence."""
import numpy as np

from ..normalization import box_mean


def local_difference(a: np.ndarray, b: np.ndarray, window: int, std_floor: float) -> np.ndarray:
    """Regularize the local standard deviation to limit flat-region noise gain."""
    standardized = []
    for image in (a, b):
        mean = box_mean(image, window)
        variance = np.maximum(box_mean(image**2, window) - mean**2, 0)
        standardized.append((image - mean) / np.sqrt(variance + std_floor**2))
    return np.abs(standardized[0] - standardized[1])


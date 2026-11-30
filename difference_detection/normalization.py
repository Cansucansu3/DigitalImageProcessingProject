"""Fixed calibration in feature units."""
import cv2
import numpy as np


def normalize(values: np.ndarray, floor: float, scale: float) -> np.ndarray:
    """Map the floor to zero and the saturation scale to one."""
    return np.clip((values - floor) / (scale - floor), 0, 1).astype(np.float32)


def box_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Compute a reflected-border local mean, including on singleton axes."""
    return cv2.blur(values, (window, window), borderType=cv2.BORDER_REFLECT)


"""Weighted CIELAB difference."""
import cv2
import numpy as np


def lab_difference(a: np.ndarray, b: np.ndarray, weights: tuple[float, ...]) -> np.ndarray:
    """Use standard CIELAB units from unit-range floating-point BGR."""
    lab_a = cv2.cvtColor(a.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    lab_b = cv2.cvtColor(b.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    delta = (lab_a - lab_b) * np.asarray(weights, dtype=np.float32)
    return np.linalg.norm(delta, axis=2)


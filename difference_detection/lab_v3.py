"""Provisional R166 detector on preprocessed BGR images in Image A coordinates."""
from dataclasses import dataclass

import numpy as np
from skimage.filters import threshold_otsu

from .lab_v1 import lab_image, symmetric_local_distance


@dataclass(frozen=True)
class LabV3Config:
    configuration: str = "R166"
    radius: int = 3
    lightness: float = 0.5
    a_weight: float = 1.0
    b_weight: float = 1.0
    multiplier: float = 1.15
    minimum_lab: float = 16.25


R166 = LabV3Config()


@dataclass(frozen=True)
class LabV3Result:
    difference_map: np.ndarray
    binary_mask: np.ndarray
    otsu_threshold: float
    final_threshold: float


def detect_lab_v3(image_a, image_b, *, valid_overlap) -> LabV3Result:
    """Run the fixed R166 configuration without alignment or region processing."""
    for name, image in (("image_a", image_a), ("image_b", image_b)):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError(f"{name} must be a uint8 NumPy BGR image")
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
            raise ValueError(f"{name} must have nonempty (height, width, 3) shape")
    if image_a.shape != image_b.shape:
        raise ValueError("Image B must already match the Image A reference dimensions")
    overlap = np.asarray(valid_overlap)
    if overlap.shape != image_a.shape[:2] or not (
        overlap.dtype == np.bool_ or
        overlap.dtype == np.uint8 and
        (np.isin(overlap, (0, 255)).all() or np.isin(overlap, (0, 1)).all())
    ):
        raise ValueError("valid_overlap must match Image A and use bool, uint8 0/1, or uint8 0/255")
    valid = overlap != 0
    if not valid.any():
        raise ValueError("valid_overlap contains no valid pixels")
    if np.array_equal(image_a, image_b):
        distance = np.zeros(valid.shape, np.float32)
    else:
        a, b = lab_image(image_a), lab_image(image_b)
        a[..., 0] *= R166.lightness
        b[..., 0] *= R166.lightness
        distance = symmetric_local_distance(a, b, R166.radius, valid=valid)
    sample = distance[valid]
    otsu = float(sample.max()) if sample.min() == sample.max() else float(threshold_otsu(sample))
    cutoff = max(R166.minimum_lab, R166.multiplier * otsu)
    mask = ((distance > cutoff) & valid).astype(np.uint8) * 255
    return LabV3Result(distance, mask, otsu, cutoff)

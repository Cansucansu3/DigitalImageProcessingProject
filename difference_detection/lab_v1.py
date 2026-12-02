"""Selected provisional V1 detector: unweighted CIELAB local matching + Otsu."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.filters import threshold_otsu


@dataclass(frozen=True)
class LabV1Result:
    difference_map: np.ndarray
    binary_mask: np.ndarray
    otsu_threshold: float
    final_threshold: float
    diagnostics: dict[str, object]


def lab_image(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def symmetric_local_distance(a: np.ndarray, b: np.ndarray, radius: int = 1) -> np.ndarray:
    """Maximum directed nearest-neighbour LAB distance in a square radius."""
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError("LAB images must have identical (height, width, 3) shapes")
    height, width = a.shape[:2]
    forward = np.full((height, width), np.inf, dtype=np.float32)
    reverse = np.full_like(forward, np.inf)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            overlap_h, overlap_w = height - abs(dy), width - abs(dx)
            if min(overlap_h, overlap_w) <= 0:
                continue
            ay, ax = max(0, -dy), max(0, -dx)
            by, bx = max(0, dy), max(0, dx)
            src = np.s_[ay:ay + overlap_h, ax:ax + overlap_w]
            dst = np.s_[by:by + overlap_h, bx:bx + overlap_w]
            delta = a[src] - b[dst]
            squared = np.einsum("ijk,ijk->ij", delta, delta)
            np.minimum(forward[src], squared, out=forward[src])
            np.minimum(reverse[dst], squared, out=reverse[dst])
    return np.sqrt(np.maximum(forward, reverse), dtype=np.float32)


def detect_lab_v1(
    image_a: np.ndarray,
    image_b: np.ndarray,
    *,
    valid_overlap: np.ndarray | None = None,
    radius: int = 1,
    otsu_multiplier: float = 1.15,
    minimum_threshold: float = 10.0,
) -> LabV1Result:
    """Run published V1 unchanged: standard LAB, radius 1, Otsu × 1.15, floor 10.

    ``valid_overlap`` is a boolean/uint8 mask where nonzero pixels are valid.
    Invalid warp borders are excluded from threshold estimation and output.
    """
    for name, image in (("image_a", image_a), ("image_b", image_b)):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError(f"{name} must be a uint8 NumPy array")
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
            raise ValueError(f"{name} must have nonempty BGR shape (height, width, 3)")
    if image_a.shape != image_b.shape:
        raise ValueError("image_a and image_b must have identical shapes")
    if radius < 0 or otsu_multiplier <= 0 or minimum_threshold < 0:
        raise ValueError("radius must be >= 0; threshold parameters must be positive")
    shape = image_a.shape[:2]
    if valid_overlap is None:
        valid = np.ones(shape, dtype=bool)
    else:
        valid_overlap = np.asarray(valid_overlap)
        if valid_overlap.shape != shape:
            raise ValueError("valid_overlap must match image dimensions")
        valid = valid_overlap.astype(bool)
        if not valid.any():
            raise ValueError("valid_overlap contains no valid pixels")

    identical = np.array_equal(image_a, image_b)
    if identical:
        distance = np.zeros(shape, dtype=np.float32)
    else:
        distance = symmetric_local_distance(lab_image(image_a), lab_image(image_b), radius)
    sample = distance[valid]
    otsu = 0.0 if sample.size == 0 or float(sample.min()) == float(sample.max()) else float(threshold_otsu(sample))
    final_threshold = max(float(minimum_threshold), float(otsu_multiplier) * otsu)
    mask = ((distance > final_threshold) & valid).astype(np.uint8) * 255
    distance = distance.astype(np.float32, copy=False)
    distance[~valid] = 0.0
    return LabV1Result(
        distance_map=distance,  # type: ignore[call-arg]
        difference_map=distance,
        binary_mask=mask,
        otsu_threshold=otsu,
        final_threshold=final_threshold,
        diagnostics={
            "algorithm": "unweighted CIELAB symmetric local matching + Otsu",
            "lab_weights": [1.0, 1.0, 1.0],
            "radius_pixels": radius,
            "neighborhood": [2 * radius + 1, 2 * radius + 1],
            "otsu_multiplier": float(otsu_multiplier),
            "minimum_threshold_lab": float(minimum_threshold),
            "otsu_threshold_lab": otsu,
            "final_threshold_lab": final_threshold,
            "valid_pixels": int(valid.sum()),
            "invalid_pixels": int((~valid).sum()),
            "detected_pixels": int(np.count_nonzero(mask)),
            "identical_inputs": identical,
        },
    )

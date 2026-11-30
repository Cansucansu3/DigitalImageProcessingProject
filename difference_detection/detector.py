"""Public detector orchestration."""
from dataclasses import asdict
from time import perf_counter

import cv2
import numpy as np

from .config import DifferenceConfig, FEATURES
from .features.gradient import gradient_difference
from .features.lab import lab_difference
from .features.local_normalized import local_difference
from .features.ssim import combine_scales, ssim_difference
from .fusion import fuse
from .normalization import normalize
from .result import DifferenceResult
from .thresholding import apply_threshold


def validate_images(image_a: np.ndarray, image_b: np.ndarray) -> None:
    for name, image in (("image_a", image_a), ("image_b", image_b)):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError(f"{name} must be a NumPy array with dtype uint8")
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
            raise ValueError(f"{name} must have nonempty shape (height, width, 3) in BGR order")
    if image_a.shape != image_b.shape:
        raise ValueError("image_a and image_b must have identical shapes")


def gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2GRAY)


def detect_differences(
    image_a: np.ndarray, image_b: np.ndarray, config: DifferenceConfig | None = None,
) -> DifferenceResult:
    """Detect candidate changes between aligned, preprocessed uint8 BGR images."""
    started = perf_counter()
    validate_images(image_a, image_b)
    if config is None:
        config = DifferenceConfig()
    if not isinstance(config, DifferenceConfig):
        raise TypeError("config must be a DifferenceConfig or None")
    identical = np.array_equal(image_a, image_b)
    warnings = []
    if max(config.ssim_windows) > min(image_a.shape[:2]):
        warnings.append("At least one SSIM window exceeds an image axis and uses reflected samples")
    if identical:
        maps = {name: np.zeros(image_a.shape[:2], np.float32) for name in FEATURES}
        ssim_maps = {window: maps["ssim"].copy() for window in config.ssim_windows}
    else:
        a, b = gray(image_a), gray(image_b)
        raw_ssim = {window: ssim_difference(a, b, window) for window in config.ssim_windows}
        raw_maps = (
            lab_difference(image_a, image_b, config.lab_weights),
            combine_scales(raw_ssim, config.ssim_weights),
            gradient_difference(a, b, config.gradient_tolerance, config.gradient_match_discount),
            local_difference(a, b, config.local_window, config.local_std_floor),
        )
        maps = {name: normalize(values, floor, scale)
                for name, values, floor, scale in zip(
                    FEATURES, raw_maps, config.feature_floors, config.feature_scales)}
        ssim_maps = {window: normalize(values, config.feature_floors[1], config.feature_scales[1])
                     for window, values in raw_ssim.items()}
    combined = fuse(maps, config).astype(np.float32, copy=False)
    final, strong, weak, thresholds = apply_threshold(combined, config)
    statistics = {name: {"min": float(values.min()), "mean": float(values.mean()),
                         "max": float(values.max())}
                  for name, values in maps.items()}
    diagnostics = {"runtime_seconds": perf_counter() - started, "config": asdict(config),
                   "feature_statistics": statistics, "identical_inputs": identical,
                   "warnings": warnings}
    return DifferenceResult(final, combined, maps, strong, weak, thresholds, diagnostics, ssim_maps)


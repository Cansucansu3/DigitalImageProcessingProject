"""Simple comparison algorithms operating in normalized grayscale."""
from time import perf_counter

import numpy as np

from .detector import gray, validate_images
from .features.ssim import ssim_difference
from .thresholding import otsu_cutoff


def baseline_detections(
    image_a: np.ndarray, image_b: np.ndarray, *, fixed_threshold: float = 20 / 255,
    otsu_minimum: float = 5 / 255, ssim_window: int = 7, ssim_threshold: float = 0.12,
) -> dict[str, tuple[np.ndarray, float]]:
    """Return each mask and its runtime, including shared grayscale conversion."""
    started = perf_counter()
    validate_images(image_a, image_b)
    for cutoff in (fixed_threshold, otsu_minimum, ssim_threshold):
        if not 0 <= cutoff <= 1:
            raise ValueError("Baseline cutoffs must be in [0, 1]")
    if type(ssim_window) is not int or ssim_window < 3 or ssim_window % 2 == 0:
        raise ValueError("ssim_window must be an odd integer of at least 3")
    a, b = gray(image_a), gray(image_b)
    shared = perf_counter() - started
    started = perf_counter()
    absolute = np.abs(a - b)
    absolute_time = perf_counter() - started

    started = perf_counter()
    fixed = (absolute > fixed_threshold).astype(np.uint8) * 255
    fixed_time = perf_counter() - started

    started = perf_counter()
    otsu = (absolute > otsu_cutoff(absolute, otsu_minimum)).astype(np.uint8) * 255
    otsu_time = perf_counter() - started

    started = perf_counter()
    ssim = (ssim_difference(a, b, ssim_window) > ssim_threshold).astype(np.uint8) * 255
    return {
        "absolute_fixed": (fixed, shared + absolute_time + fixed_time),
        "absolute_otsu": (otsu, shared + absolute_time + otsu_time),
        "single_ssim": (ssim, shared + perf_counter() - started),
    }


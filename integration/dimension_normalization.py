"""Aspect-preserving normalization of game Image B into Image A's canvas."""

from dataclasses import dataclass

import cv2
import numpy as np

from dip_project.alignment import register, warp_with_overlap
from dip_project.image_preprocessing import equalize_brightness

MAX_ASPECT_MISMATCH = .03


@dataclass(frozen=True)
class NormalizedDimensions:
    image: np.ndarray
    support: np.ndarray
    raw_to_canvas: np.ndarray
    aspect_mismatch: float
    resized_size: tuple[int, int]
    content_origin: tuple[int, int]


def normalize_dimensions(image_b, reference_shape):
    """Fit B uniformly, rounding to an integer raster, then center it on A."""
    ha, wa = reference_shape[:2]
    hb, wb = image_b.shape[:2]
    aspect_ratio = (wa * hb) / (ha * wb)
    mismatch = max(aspect_ratio, 1 / aspect_ratio) - 1
    if mismatch > MAX_ASPECT_MISMATCH + 1e-12:
        raise ValueError(
            f"Incompatible image aspect ratios: Image A is {wa} × {ha} and Image B is {wb} × {hb} "
            f"({mismatch:.1%} difference, maximum {MAX_ASPECT_MISMATCH:.0%}). "
            "Choose corresponding images with similar width-to-height ratios."
        )

    scale = min(wa / wb, ha / hb)
    width = min(wa, max(1, round(wb * scale)))
    height = min(ha, max(1, round(hb * scale)))
    left, top = (wa - width) // 2, (ha - height) // 2
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image_b, (width, height), interpolation=interpolation)
    # Replicate edges for registration, without introducing a black frame.
    # The separate support mask never considers these replicated pixels valid.
    canvas = cv2.copyMakeBorder(resized, top, ha - height - top, left, wa - width - left,
                                cv2.BORDER_REPLICATE)
    support = np.zeros((ha, wa), dtype=np.float32)
    support[top:top + height, left:left + width] = 1
    sx, sy = width / wb, height / hb
    # cv2.resize uses pixel centers, so include the half-pixel offset.
    transform = np.array([[sx, 0, left + (sx - 1) / 2],
                          [0, sy, top + (sy - 1) / 2],
                          [0, 0, 1]], dtype=np.float64)
    return NormalizedDimensions(canvas, support, transform, mismatch, (width, height), (left, top))


def _match_reference_sampling(image_a, image_b, normalized, canvas_to_reference):
    """Sample A through B's native grid and apply the identical forward path.

    This gives the two detector inputs comparable sampling footprints. In
    particular, an unchanged one-pixel edge in A should not be compared
    directly against a blurred, resampled edge in B. Displayed A is untouched.
    """
    reference_shape = image_a.shape[:2]
    height, width = reference_shape
    native_height, native_width = image_b.shape[:2]
    fitted_width, fitted_height = normalized.resized_size
    x, y = normalized.content_origin
    roi = np.s_[y:y + fitted_height, x:x + fitted_width]
    canvas, support = warp_with_overlap(image_a, np.linalg.inv(canvas_to_reference), reference_shape)
    native_size = native_width, native_height
    to_native = cv2.INTER_AREA if native_width <= fitted_width and native_height <= fitted_height else cv2.INTER_LINEAR
    projected = cv2.resize(canvas[roi], native_size, interpolation=to_native)
    reference_on_canvas = normalize_dimensions(projected, reference_shape).image
    prepared_a, _ = warp_with_overlap(reference_on_canvas, canvas_to_reference, reference_shape)

    # Apply the same sampling chain to source support. Reflecting/replicating
    # pixels is for display continuity only; it never creates valid evidence.
    to_canvas = cv2.INTER_AREA if min(fitted_width / native_width, fitted_height / native_height) < 1 else cv2.INTER_LINEAR
    native_support = cv2.resize(support[roi].astype(np.float32), native_size, interpolation=to_native)
    canvas_support = np.zeros(reference_shape, np.float32)
    canvas_support[roi] = cv2.resize(native_support, normalized.resized_size, interpolation=to_canvas)
    final_support = cv2.warpPerspective(canvas_support, canvas_to_reference, (width, height),
                                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return prepared_a, final_support >= 1.0 - 1e-6


def preprocess_different_dimensions(image_a, image_b):
    """Apply unchanged ORB/ECC and brightness stages with composed support."""
    normalized = normalize_dimensions(image_b, image_a.shape)
    registration = register(image_a, normalized.image)
    height, width = image_a.shape[:2]
    support = cv2.warpPerspective(
        normalized.support, registration.moving_to_reference, (width, height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
    )
    if registration.method == "identical":
        # Normalization already produced exact equality, so avoid resampling A.
        prepared_a, reference_support = image_a, registration.valid_overlap
    else:
        prepared_a, reference_support = _match_reference_sampling(
            image_a, image_b, normalized, registration.moving_to_reference
        )
    valid = registration.valid_overlap & (support >= 1.0 - 1e-6) & reference_support
    if valid.mean() < .70:
        raise ValueError("Alignment left less than 70% real image overlap after dimension normalization.")
    transform = registration.moving_to_reference @ normalized.raw_to_canvas
    aligned = registration.image
    if registration.method != "identical":
        aligned = equalize_brightness(prepared_a, aligned, valid)
    return {
        "ref_color": image_a,
        "analysis_a": prepared_a,
        "aligned_color": aligned,
        "valid_overlap": valid,
        "transform": transform,
        "reference_to_moving": np.linalg.inv(transform),
        "alignment_method": registration.method,
        "inlier_ratio": registration.inlier_ratio,
        "dimension_normalization": {
            "original_a_size": [width, height],
            "original_b_size": list(image_b.shape[:2][::-1]),
            "normalized_b_size": list(normalized.resized_size),
            "aspect_mismatch": normalized.aspect_mismatch,
            "reference_sampling": "matched_to_native_b",
            "raw_b_to_canvas": normalized.raw_to_canvas.tolist(),
            "canvas_to_reference": registration.moving_to_reference.tolist(),
        },
    }

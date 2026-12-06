"""V3 preprocessing, detection, and automatic region proposals for the game UI."""
from __future__ import annotations

import json
import re
from hashlib import sha256
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np

from dip_project.image_preprocessing import preprocess_images
from difference_detection.lab_v3 import detect_lab_v3
from region_processing import extract_regions
from .dimension_normalization import preprocess_different_dimensions


def detect_game_pair(
    image_a: np.ndarray,
    image_b: np.ndarray,
    *,
    min_region_area: int | None = None,
    close_kernel_size: int | None = None,
    min_fragment_area: int | None = None,
) -> dict:
    """Run the shared preprocessing and V3 detector, then group mask pixels.

    The boxes are derived from V3's binary mask. They are gameplay proposals,
    not ground-truth annotations.
    """
    for name, image in (("image_a", image_a), ("image_b", image_b)):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError(f"{name} must be a uint8 BGR NumPy array")
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
            raise ValueError(f"{name} must have nonempty shape (height, width, 3)")
    if min_region_area is not None and (type(min_region_area) is not int or min_region_area < 1):
        raise ValueError("min_region_area must be a positive integer")
    if close_kernel_size is not None and (
        type(close_kernel_size) is not int or close_kernel_size < 1 or close_kernel_size % 2 == 0
    ):
        raise ValueError("close_kernel_size must be a positive odd integer")

    if min_fragment_area is not None and (type(min_fragment_area) is not int or min_fragment_area < 1):
        raise ValueError("min_fragment_area must be a positive integer")

    if image_a.shape == image_b.shape:
        stages = preprocess_images(image_a, image_b, filter_method=None, strict_alignment=True)
    else:
        stages = preprocess_different_dimensions(image_a, image_b)
    aligned_a = stages["ref_color"]
    aligned_b = stages["aligned_color"]
    valid = np.asarray(stages["valid_overlap"], dtype=bool)
    analysis_a = stages.get("analysis_a", aligned_a)
    detected = detect_lab_v3(analysis_a, aligned_b, valid_overlap=valid)

    overrides = {}
    if close_kernel_size is not None:
        overrides["close_kernel_size"] = close_kernel_size
    if min_fragment_area is not None:
        overrides["min_fragment_area"] = min_fragment_area
    regions = extract_regions(detected.binary_mask, valid, min_region_area=min_region_area, **overrides)
    return {
        "image_a": aligned_a,
        "analysis_a": analysis_a,
        "image_b": aligned_b,
        "valid_overlap": valid,
        "difference_map": detected.difference_map,
        "binary_mask": detected.binary_mask,
        "grouped_mask": regions["cleaned_mask"],
        "boxes": regions["boxes"],
        "regions": regions["regions"],
        "moving_to_reference": stages["transform"],
        "reference_to_moving": stages["reference_to_moving"],
        "otsu_threshold": detected.otsu_threshold,
        "final_threshold": detected.final_threshold,
        "alignment_method": stages["alignment_method"],
        "inlier_ratio": stages["inlier_ratio"],
        "dimension_normalization": stages.get("dimension_normalization"),
    }


def decode_png(payload: bytes) -> np.ndarray:
    if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Both images must be PNG files")
    try:
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8),
                             cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as error:
        raise ValueError("The selected PNG could not be decoded") from error
    if image is None:
        raise ValueError("The selected PNG could not be decoded")
    return image


def save_independent_pair(
    pairs_root: str | Path, pair_id: str, image_a_png: bytes, image_b_png: bytes,
) -> Path:
    """Preserve original bytes and an evaluation-ready snapshot in Image A coordinates."""
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", pair_id):
        raise ValueError("Pair name must use lowercase letters, numbers, and single hyphens")

    root = Path(pairs_root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / pair_id
    if destination.exists():
        raise FileExistsError(f"Pair already exists and will not be overwritten: {destination}")
    result = detect_game_pair(decode_png(image_a_png), decode_png(image_b_png))
    images = {
        "preprocessed_a.png": result["analysis_a"],
        "preprocessed_b.png": result["image_b"],
        "valid_overlap.png": result["valid_overlap"].astype(np.uint8) * 255,
    }
    raw = {"image_a.png": image_a_png, "image_b.png": image_b_png}
    metadata = {
        "schema_version": 1,
        "coordinate_frame": "image_a",
        "color_space": "BGR uint8 (OpenCV)",
        "shape": list(result["image_a"].shape),
        "alignment_method": result["alignment_method"],
        "inlier_ratio": float(result["inlier_ratio"]),
        "raw_sha256": {name: sha256(payload).hexdigest() for name, payload in raw.items()},
        **{key: result[key].tolist() for key in ("moving_to_reference", "reference_to_moving")},
    }
    if result["dimension_normalization"] is not None:
        metadata["dimension_normalization"] = result["dimension_normalization"]
    with TemporaryDirectory(prefix=".sample-", dir=root) as temp:
        staged = Path(temp) / pair_id
        staged.mkdir()
        for name, payload in raw.items():
            (staged / name).write_bytes(payload)
        for name, image in images.items():
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise OSError(f"Could not encode {name}")
            (staged / name).write_bytes(encoded.tobytes())
        (staged / "preprocessing.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staged.rename(destination)
    return destination

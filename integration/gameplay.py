"""V3 preprocessing, detection, and automatic region proposals for the game UI."""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from dip_project.alignment import AlignmentError
from dip_project.image_preprocessing import preprocess_images
from difference_detection.lab_v3 import detect_lab_v3


def detect_game_pair(
    image_a: np.ndarray,
    image_b: np.ndarray,
    *,
    min_region_area: int = 60,
    close_kernel_size: int = 5,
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
    if image_a.shape != image_b.shape:
        raise ValueError("Game image pairs must have identical dimensions")
    if type(min_region_area) is not int or min_region_area < 1:
        raise ValueError("min_region_area must be a positive integer")
    if type(close_kernel_size) is not int or close_kernel_size < 1 or close_kernel_size % 2 == 0:
        raise ValueError("close_kernel_size must be a positive odd integer")

    stages = preprocess_images(image_a, image_b, filter_method=None, strict_alignment=True)
    aligned_a = stages["ref_color"]
    aligned_b = stages["aligned_color"]
    valid = np.asarray(stages["valid_overlap"], dtype=bool)
    detected = detect_lab_v3(aligned_a, aligned_b, valid_overlap=valid)

    raw_mask = (detected.binary_mask != 0) & valid
    if close_kernel_size > 1:
        kernel = np.ones((close_kernel_size, close_kernel_size), dtype=np.uint8)
        grouped_mask = cv2.morphologyEx(raw_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        grouped_mask[~valid] = 0
    else:
        grouped_mask = raw_mask.astype(np.uint8)

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        grouped_mask, connectivity=8, ltype=cv2.CV_32S
    )
    boxes = []
    for component_id in range(1, component_count):
        x, y, width, height, area = map(int, stats[component_id])
        if area >= min_region_area:
            boxes.append((x, y, width, height))

    boxes.sort(key=lambda box: (box[1], box[0], box[2], box[3]))
    return {
        "image_a": aligned_a,
        "image_b": aligned_b,
        "valid_overlap": valid,
        "difference_map": detected.difference_map,
        "binary_mask": detected.binary_mask,
        "grouped_mask": grouped_mask * 255,
        "boxes": boxes,
        "otsu_threshold": detected.otsu_threshold,
        "final_threshold": detected.final_threshold,
        "alignment_method": stages["alignment_method"],
        "inlier_ratio": stages["inlier_ratio"],
    }


def save_independent_pair(
    pairs_root: str | Path,
    pair_id: str,
    image_a_png: bytes,
    image_b_png: bytes,
    valid_overlap: np.ndarray | None = None,
) -> Path:
    """Save untouched PNG bytes under the independent test split."""
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", pair_id):
        raise ValueError("Pair name must use lowercase letters, numbers, and single hyphens")
    png_signature = b"\x89PNG\r\n\x1a\n"
    if not image_a_png.startswith(png_signature) or not image_b_png.startswith(png_signature):
        raise ValueError("Both uploads must be PNG files")

    decoded = []
    for name, payload in (("image_a", image_a_png), ("image_b", image_b_png)):
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"{name} is not a readable PNG")
        decoded.append(image)
    if decoded[0].shape != decoded[1].shape:
        raise ValueError("Image A and Image B must have identical dimensions")
    overlap_png = None
    if valid_overlap is not None:
        valid = np.asarray(valid_overlap)
        if valid.shape != decoded[0].shape[:2] or not (
            valid.dtype == np.bool_
            or valid.dtype == np.uint8 and (
                np.isin(valid, (0, 1)).all() or np.isin(valid, (0, 255)).all()
            )
        ):
            raise ValueError("valid_overlap must match the image size and use bool or uint8 0/1 or 0/255")
        binary = valid.astype(bool).astype(np.uint8) * 255
        if not binary.all():
            encoded_ok, encoded = cv2.imencode(".png", binary)
            if not encoded_ok:
                raise OSError("Could not encode valid_overlap.png")
            overlap_png = encoded.tobytes()

    root = Path(pairs_root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / pair_id
    if destination.exists():
        raise FileExistsError(f"Pair already exists and will not be overwritten: {destination}")
    destination.mkdir()
    try:
        (destination / "image_a.png").write_bytes(image_a_png)
        (destination / "image_b.png").write_bytes(image_b_png)
        if overlap_png is not None:
            (destination / "valid_overlap.png").write_bytes(overlap_png)
    except OSError:
        for path in destination.iterdir():
            path.unlink()
        destination.rmdir()
        raise
    return destination

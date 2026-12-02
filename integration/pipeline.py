"""Preprocessing-to-V1 detection integration and artifact export."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dip_project.image_preprocessing import preprocess_images
from difference_detection.image_io import read_image
from difference_detection.lab_v1 import detect_lab_v1


def _validate_pair(a: np.ndarray, b: np.ndarray) -> None:
    for name, image in (("image_a", a), ("image_b", b)):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError(f"{name} must be a uint8 BGR NumPy array")
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
            raise ValueError(f"{name} must have nonempty shape (height, width, 3)")
    if a.shape != b.shape:
        raise ValueError("Input images must already have identical dimensions; no resizing is implicit")


def _color_filter(image: np.ndarray, method: str) -> np.ndarray:
    """Apply Naz's selected spatial filter and kernel to each BGR channel."""
    method = method.lower().strip()
    if method == "gaussian":
        return cv2.GaussianBlur(image, (5, 5), 0)
    if method == "median":
        return cv2.medianBlur(image, 5)
    if method == "bilateral":
        return cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
    raise ValueError(f"Unsupported filter method: {method!r}")


def run_pair(image_a: np.ndarray, image_b: np.ndarray, *, filter_method: str = "gaussian") -> dict[str, Any]:
    """Preprocess a same-size BGR pair in A's coordinate frame, then run V1."""
    _validate_pair(image_a, image_b)
    preprocessed = preprocess_images(image_a, image_b, filter_method=filter_method, use_clahe=False)
    # Naz's color stages are fixed-reference alignment and LAB-L brightness matching.
    # The existing grayscale filter is applied to BGR channels for detector input.
    out_a = _color_filter(np.asarray(preprocessed["ref_color"]), filter_method)
    out_b = _color_filter(np.asarray(preprocessed["aligned_color"]), filter_method)
    overlap = np.asarray(preprocessed.get("valid_overlap", np.ones(image_a.shape[:2], np.uint8)))
    result = detect_lab_v1(out_a, out_b, valid_overlap=overlap)
    return {
        "image_a": out_a,
        "image_b": out_b,
        "valid_overlap": overlap.astype(np.uint8),
        "transform": preprocessed.get("transform"),
        "alignment_method": preprocessed.get("alignment_method", "unknown"),
        "inlier_ratio": preprocessed.get("inlier_ratio", 0.0),
        "result": result,
    }


def _overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = image.copy()
    selected = mask == 255
    overlay[selected] = np.rint(0.5 * image[selected] + np.array((0, 0, 127.5))).astype(np.uint8)
    return overlay


def save_result(output_dir: str | Path, run: dict[str, Any]) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    result = run["result"]
    for filename, image in (
        ("preprocessed_a.png", run["image_a"]),
        ("preprocessed_b.png", run["image_b"]),
        ("binary_mask.png", result.binary_mask),
        ("overlay.png", _overlay(run["image_a"], result.binary_mask)),
        ("valid_overlap.png", run["valid_overlap"] * 255),
    ):
        if not cv2.imwrite(str(directory / filename), image):
            raise OSError(f"Failed to write {directory / filename}")
    np.save(directory / "lab_difference.npy", result.difference_map, allow_pickle=False)
    metadata = {
        **result.diagnostics,
        "alignment_method": run["alignment_method"],
        "inlier_ratio": float(run["inlier_ratio"]),
        "transform_moving_to_reference": run["transform"],
        "coordinate_reference": "image_a",
        "filtering": "selected Naz spatial filter applied to each BGR channel",
        "output_contract": "binary_mask.png is uint8 single-channel 0/255 lossless PNG",
    }
    (directory / "diagnostics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def run_paths(path_a: str | Path, path_b: str | Path, output_dir: str | Path, *, filter_method: str = "gaussian") -> dict[str, Any]:
    a, b = read_image(path_a), read_image(path_b)
    run = run_pair(a, b, filter_method=filter_method)
    save_result(output_dir, run)
    return run


def run_batch(pairs_dir: str | Path, output_dir: str | Path, *, filter_method: str = "gaussian") -> list[dict[str, Any]]:
    """Run pair folders containing image_a.png and image_b.png; duplicates are caller-managed."""
    root, output = Path(pairs_dir), Path(output_dir)
    summaries = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        a_path, b_path = folder / "image_a.png", folder / "image_b.png"
        if not a_path.is_file() or not b_path.is_file():
            continue
        try:
            run = run_paths(a_path, b_path, output / folder.name, filter_method=filter_method)
            summaries.append({"pair": folder.name, **run["result"].diagnostics})
        except (OSError, ValueError, TypeError) as error:
            summaries.append({"pair": folder.name, "error": str(error)})
    (output / "batch_summary.json").parent.mkdir(parents=True, exist_ok=True)
    (output / "batch_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries

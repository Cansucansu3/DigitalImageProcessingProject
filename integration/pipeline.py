"""Run Naz's color preprocessing followed by the unchanged selected LAB V1."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from dip_project.alignment import AlignmentError
from dip_project.image_preprocessing import preprocess_images
from difference_detection.image_io import read_image
from difference_detection.lab_v1 import detect_lab_v1


def run_pair(image_a: np.ndarray, image_b: np.ndarray, *, allow_unequal: bool = False) -> dict:
    """Return aligned, brightness-corrected BGR images and V1 evidence in A coordinates."""
    for name, image in (("image_a", image_a), ("image_b", image_b)):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError(f"{name} must be a uint8 BGR NumPy array")
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
            raise ValueError(f"{name} must have nonempty shape (height, width, 3)")
    if not allow_unequal and image_a.shape != image_b.shape:
        raise ValueError("Input images must have identical dimensions unless unequal input is explicit")
    stages = preprocess_images(image_a, image_b, filter_method=None, strict_alignment=True)
    a, b = stages["ref_color"], stages["aligned_color"]
    valid = stages["valid_overlap"]
    if a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError("Preprocessing must return equal-size uint8 BGR images in Image A coordinates")
    return {
        "image_a": a, "image_b": b, "valid_overlap": valid,
        "transform": stages["transform"], "reference_to_moving": stages["reference_to_moving"],
        "alignment_method": stages["alignment_method"], "inlier_ratio": stages["inlier_ratio"],
        "alignment_attempts": stages["alignment_attempts"], "source_a_shape": image_a.shape,
        "source_b_shape": image_b.shape,
        "result": detect_lab_v1(a, b, valid_overlap=valid),
    }


def _overlay(image, mask):
    tinted = image.copy()
    selected = mask == 255
    tinted[selected] = np.rint(0.5 * image[selected] + (0, 0, 127.5)).astype(np.uint8)
    return tinted


def write_png(path: Path, image: np.ndarray, *, verify=False):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Failed to encode {path}")
    path.write_bytes(encoded.tobytes())
    if verify:
        saved = read_image(path, cv2.IMREAD_UNCHANGED)
        if saved.dtype != np.uint8 or not np.array_equal(saved, image) or not np.isin(saved, (0, 255)).all():
            raise OSError(f"Binary PNG verification failed: {path}")


def write_json(path: Path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def save_result(output_dir: str | Path, run: dict, *, extra_diagnostics=None) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    result = run["result"]
    for filename, image in (
        ("preprocessed_a.png", run["image_a"]),
        ("preprocessed_b.png", run["image_b"]),
        ("binary_mask.png", result.binary_mask),
        ("overlay.png", _overlay(run["image_a"], result.binary_mask)),
        ("valid_overlap.png", run["valid_overlap"].astype(np.uint8) * 255),
    ):
        write_png(directory / filename, image, verify=filename in ("binary_mask.png", "valid_overlap.png"))
    np.save(directory / "lab_difference.npy", result.difference_map, allow_pickle=False)
    if not np.array_equal(np.load(directory / "lab_difference.npy", allow_pickle=False), result.difference_map):
        raise OSError("Saved LAB map differs from detector output")
    a, b = run["source_a_shape"], run["source_b_shape"]
    write_json(directory / "diagnostics.json", {
        **result.diagnostics, **(extra_diagnostics or {}),
        "status": "preliminary_without_manual_ground_truth",
        "alignment_method": run["alignment_method"], "inlier_ratio": run["inlier_ratio"],
        "alignment_attempts": run["alignment_attempts"],
        "transform_moving_to_reference": run["transform"].tolist(),
        "transform_reference_to_moving": run["reference_to_moving"].tolist(),
        "coordinate_reference": "image_a", "coordinate_convention": "zero-based (x,y) pixel centers",
        "source_a_width_height": [a[1], a[0]], "source_b_width_height": [b[1], b[0]],
        "warp_interpolation": "OpenCV INTER_LINEAR; only pixels with full source support are valid",
        "brightness": "Naz LAB-L mean/std match over valid overlap; float LAB",
        "spatial_filter": "none",
        "output_contract": "A-grid BGR uint8 images; float32 LAB distances; uint8 0/255 mask and overlap",
    })


def run_paths(path_a: str | Path, path_b: str | Path, output_dir: str | Path, *, allow_unequal=False) -> dict:
    a, b = read_image(path_a), read_image(path_b)
    run = run_pair(a, b, allow_unequal=allow_unequal)
    save_result(output_dir, run)
    return run


def run_batch(pairs_dir: str | Path, output_dir: str | Path, *, allow_unequal=False) -> list[dict]:
    """Run arbitrary pair folders, reporting errors instead of exporting unaligned masks."""
    root, output = Path(pairs_dir), Path(output_dir)
    summaries = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        a, b = folder / "image_a.png", folder / "image_b.png"
        if not a.is_file() or not b.is_file():
            continue
        try:
            run = run_paths(a, b, output / folder.name, allow_unequal=allow_unequal)
            summaries.append({"pair": folder.name, "status": "ok", **run["result"].diagnostics})
        except AlignmentError as error:
            summaries.append({"pair": folder.name, "status": "alignment_failed",
                              "error": str(error), "alignment_attempts": error.attempts})
        except (OSError, ValueError, TypeError) as error:
            summaries.append({"pair": folder.name, "status": "error", "error": str(error)})
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "batch_summary.json", summaries)
    return summaries

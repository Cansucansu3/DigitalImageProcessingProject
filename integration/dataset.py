"""Inventory source, cropped, duplicate, and presentation assets for both modules."""
from hashlib import sha256
import json
from pathlib import Path

import cv2

from difference_detection.image_io import read_image

DEMONSTRATION = ("01-bird", "02-park", "04-big-ben", "05-harbor", "09-underwater")
CHALLENGING = {
    "03-mountain-forest": "Broad color and lighting differences. Intended edits need verification.",
    "naz-medium-level-01": "Unequal framing and broad residual contours. Intended edits need verification.",
}


def _image(root, path):
    pixels = read_image(path, cv2.IMREAD_UNCHANGED)
    return {
        "path": path.relative_to(root).as_posix(),
        "width": pixels.shape[1], "height": pixels.shape[0],
        "channels": 1 if pixels.ndim == 2 else pixels.shape[2],
        "dtype": str(pixels.dtype),
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "decoded_sha256": sha256(pixels.tobytes()).hexdigest(),
    }


def build_manifest(root: Path):
    files, rows, seen = {}, [], {}

    def inspect(path, stage, owner):
        key = path.relative_to(root).as_posix()
        if key not in files:
            files[key] = {**_image(root, path), "stage": stage, "owner": owner}
        return files[key]

    def pair(name, a_path, b_path, owner, raw=None, control=False):
        stage = "cropped_unprocessed" if owner == "Seray" else "raw_unprocessed"
        a, b = (inspect(p, stage, owner) for p in (a_path, b_path))
        crop = a_path.parent / "crop.json"
        provenance = json.loads(crop.read_text(encoding="utf-8-sig")) if crop.is_file() else {}
        annotation_path = root / "data/annotations" / name / "annotation.json"
        truth_mask = annotation_path.with_name("ground_truth.png")
        annotation = (json.loads(annotation_path.read_text(encoding="utf-8-sig"))
                      if annotation_path.is_file() else {})
        key = tuple(sorted((item["width"], item["height"], item["channels"], item["dtype"],
                            item["decoded_sha256"]) for item in (a, b)))
        duplicate = seen.get(key) if not control else None
        if not control:
            seen.setdefault(key, name)
        a_shape, b_shape = [a["width"], a["height"]], [b["width"], b["height"]]
        classification = ("duplicate" if duplicate else "control" if control else
                          "demonstration" if name in DEMONSTRATION else
                          "challenging" if name in CHALLENGING else "development")
        rows.append({
            "pair": name, "owner": owner, "stage": stage,
            "image_a": a["path"], "image_b": b["path"],
            "source_width_height_a": a_shape, "source_width_height_b": b_shape,
            "raw_puzzle": raw["path"] if raw else None,
            "duplicate_of": duplicate, "identical_control": control,
            "classification": classification,
            "main_preview": classification == "demonstration",
            "handoff_included": classification in ("demonstration", "development", "control"),
            "review_reason": CHALLENGING.get(name),
            "v2_artifacts": (None if duplicate else f"archive/challenging_cases/{name}"
                             if classification == "challenging" else
                             f"outputs/sumeyra_handoff_v2/{name}"),
            "run_candidate": duplicate is None, "requires_unequal_input_registration": a_shape != b_shape,
            "crop_alignment_warnings": provenance.get("warnings", []),
            "crop_alignment_signals": provenance.get("alignment_signals", []),
            "annotation_status": ("verified_identical_source_by_design" if control else
                                  annotation.get("status", "missing") if truth_mask.is_file() else "missing"),
            "annotation_path": (truth_mask.relative_to(root).as_posix()
                                if truth_mask.is_file() and annotation else None),
        })

    raw = {p.stem: inspect(p, "raw_composite", "Seray")
           for p in sorted((root / "data/raw").glob("*.png"))}
    for folder in sorted((root / "data/pairs").iterdir()):
        a, b = folder / "image_a.png", folder / "image_b.png"
        if a.is_file() and b.is_file():
            pair(folder.name, a, b, "Seray", raw.get(folder.name))
    for folder in sorted((root / "dip_project/game_images").glob("*/*")):
        a, b = folder / "img1.png", folder / "img2.png"
        if a.is_file() and b.is_file():
            pair(f"naz-{folder.parent.name}-{folder.name.replace('_', '-')}", a, b, "Naz")
    bird = root / "data/pairs/01-bird/image_a.png"
    if bird.is_file():
        pair("01-bird-identical", bird, bird, "Seray", raw.get("01-bird"), control=True)
    for path in sorted((root / "dip_project/outputs").glob("*.png")):
        inspect(path, "presentation_or_processed_export_excluded", "Naz")
    decoded, byte_groups = {}, {}
    for item in files.values():
        key = (item["width"], item["height"], item["channels"], item["dtype"], item["decoded_sha256"])
        item["decoded_duplicate_of"] = decoded.setdefault(key, item["path"])
        if item["decoded_duplicate_of"] == item["path"]:
            item["decoded_duplicate_of"] = None
        item["byte_duplicate_of"] = byte_groups.setdefault(item["sha256"], item["path"])
        if item["byte_duplicate_of"] == item["path"]:
            item["byte_duplicate_of"] = None
    return {"schema": 2, "reference": "image_a",
            "demonstration_note": "Curated after visual review; not an unbiased performance benchmark.",
            "pairs": rows, "assets": list(files.values())}

"""Export a verified provisional V3 handoff from the published V2 preprocessing cache."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
from statistics import mean
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from difference_detection.image_io import read_image
from difference_detection.lab_v3 import R166, detect_lab_v3
from evaluation.annotation_data import dataset, load, strict_mask
from evaluation.region_metrics import matched_regions
from evaluation.simple_detection import write_csv
from .dataset import DEMONSTRATION
from .pipeline import _overlay, write_json, write_png
from .release import ROOT, _preview

MASKS, OVERLAYS, HANDOFF = "final_masks_v3", "final_overlays_v3", "sumeyra_handoff_v3"
PREVIEW, COMPARISON = "all_masks_preview_v3.png", "v2_vs_v3_comparison.png"
NAMES = (MASKS, OVERLAYS, HANDOFF, PREVIEW, COMPARISON)
RULES = {"legacy": (1, 0.), "light": (4, .005), "primary": (8, .01), "strict": (16, .02)}
TRANSFORM_FIELDS = (
    "coordinate_reference", "coordinate_convention", "source_a_width_height", "source_b_width_height",
    "transform_moving_to_reference", "transform_reference_to_moving", "alignment_method",
    "alignment_attempts", "inlier_ratio", "warp_interpolation", "brightness", "spatial_filter",
    "source_image_a", "source_image_b", "crop_alignment_warnings",
)


def score_masks(name, control, v2, v3, regions, ignore, box_ids):
    rows = []
    for detector, mask in (("V2", v2), ("V3 R166", v3)):
        for rule, (minimum, fraction) in RULES.items():
            score = matched_regions(mask, regions, ignore, box_ids=box_ids,
                                    minimum_box_pixels=minimum, minimum_box_fraction=fraction)
            rows.append({"version": detector, "rule": rule, "pair": name, "control": control,
                         "minimum_overlap_pixels": minimum, "minimum_valid_box_fraction": fraction,
                         **score})
    return rows


def score_summary(rows):
    summary = []
    for detector in ("V2", "V3 R166"):
        for rule in RULES:
            grouped = [r for r in rows if r["version"] == detector and r["rule"] == rule and not r["control"]]
            scores = {f"macro_{key}": mean(r[key] for r in grouped if r[key] is not None)
                      for key in ("region_precision", "region_recall", "region_f1")}
            hits = sum(r["detected_regions"] for r in grouped)
            total = sum(r["genuine_regions"] for r in grouped)
            false = sum(r["false_positive_regions"] for r in grouped)
            summary.append({"version": detector, "rule": rule, **scores, "regions": total,
                            "detected": hits, "missed": total - hits, "false_positive_fragments": false})
    return summary


def export_pair(case, stage, reference_dir):
    name = case.name
    a, b = case.images()
    shape = a.shape[:2]
    valid = case.valid_mask(shape)
    annotation = load(case, shape)
    expected = "verified_control" if case.control else "complete"
    if annotation.status != expected:
        raise ValueError(f"{name}: expected annotation status {expected}")
    _, ignore, regions = annotation.masks(include_boxes=True)
    if set(regions) != annotation.box_ids:
        raise ValueError(f"{name}: expected complete manual box regions")
    ignore[~valid] = 255
    result = detect_lab_v3(a, b, valid_overlap=valid)
    v2 = strict_mask(ROOT / "outputs/final_masks_v2" / f"{name}.png", shape)
    mask = result.binary_mask
    if mask[~valid].any() or result.difference_map[~valid].any() or not np.isfinite(result.difference_map).all():
        raise ValueError(f"{name}: invalid V3 evidence escaped the overlap mask")
    if case.control and (mask.any() or regions):
        raise ValueError("Identical-image control must be empty")
    if reference_dir is not None:
        np.testing.assert_array_equal(mask, strict_mask(reference_dir / f"{name}.png", shape))
    pair = stage / HANDOFF / name
    pair.mkdir()
    for file in ("preprocessed_a.png", "preprocessed_b.png", "valid_overlap.png"):
        shutil.copyfile(case.inputs / file, pair / file)
        flags = cv2.IMREAD_UNCHANGED if file == "valid_overlap.png" else cv2.IMREAD_COLOR
        expected_pixels = valid.astype(np.uint8) * 255 if file == "valid_overlap.png" else (
            a if file == "preprocessed_a.png" else b)
        np.testing.assert_array_equal(read_image(pair / file, flags), expected_pixels)
    ground_truth = pair / "ground_truth"
    ground_truth.mkdir()
    for file in ("annotation.json", "ground_truth.png", "ignore.png"):
        shutil.copyfile(case.output / file, ground_truth / file)
    write_png(stage / MASKS / f"{name}.png", mask, verify=True)
    write_png(pair / "binary_mask.png", mask, verify=True)
    np.save(pair / "lab_difference.npy", result.difference_map, allow_pickle=False)
    saved = np.load(pair / "lab_difference.npy", allow_pickle=False)
    assert saved.dtype == np.float32 and saved.shape == shape
    np.testing.assert_array_equal(saved, result.difference_map)
    overlay = _overlay(a, mask)
    write_png(stage / OVERLAYS / f"{name}.png", overlay)
    write_png(pair / "overlay.png", overlay)
    prep = json.loads((case.inputs / "diagnostics.json").read_text(encoding="utf-8"))
    transforms = {key: prep[key] for key in TRANSFORM_FIELDS}
    write_json(pair / "diagnostics.json", {
        "pair": name, "status": "provisional_development_only",
        "configuration": asdict(R166), "otsu_threshold_lab": result.otsu_threshold,
        "final_threshold_lab": result.final_threshold, "marked_pixels": int(np.count_nonzero(mask)),
        "valid_pixels": int(valid.sum()), "manual_box_count": len(regions), "preprocessing": transforms,
    })
    title = f"{name} | R166 {np.count_nonzero(mask):,} marked pixels"
    return (
        score_masks(name, case.control, v2, mask, regions, ignore, annotation.box_ids),
        (title, (a, b, mask, overlay)),
        (title, (a, b, v2, mask, _overlay(a, v2), overlay)),
    )


def generate(output, reference_dir=None):
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in NAMES):
        raise FileExistsError("Use a new output directory to preserve existing V3 artifacts")
    dataset_manifest = json.loads((ROOT / "data/dataset_manifest.json").read_text(encoding="utf-8"))
    source_entries = {row["pair"]: row for row in dataset_manifest["pairs"]}
    rows, demos, comparisons, entries = [], [], [], []
    with TemporaryDirectory(dir=output, prefix=".integration-v3-") as temporary:
        stage = Path(temporary)
        for name in (MASKS, OVERLAYS, HANDOFF):
            (stage / name).mkdir()
        for case in dataset("development"):
            scored, demo, comparison = export_pair(case, stage, reference_dir)
            rows.extend(scored)
            comparisons.append(comparison)
            if case.name in DEMONSTRATION:
                demos.append(demo)
            src = source_entries[case.name]
            entries.append({**src, "cached_v2_preprocessing": src["v2_artifacts"],
                            "v3_artifacts": case.name,
                            "annotation_status": "verified_control" if case.control else "complete"})
        assert len(entries) == len(comparisons) == 8 and len(demos) == 5
        summaries = score_summary(rows)
        primary = {r["version"]: r for r in summaries if r["rule"] == "primary"}
        assert (primary["V2"]["regions"], primary["V2"]["detected"],
                primary["V2"]["false_positive_fragments"]) == (45, 45, 3927)
        assert (primary["V3 R166"]["regions"], primary["V3 R166"]["detected"],
                primary["V3 R166"]["false_positive_fragments"]) == (45, 44, 300)
        handoff = stage / HANDOFF
        write_json(handoff / "config.json", asdict(R166))
        write_json(handoff / "dataset_manifest.json", {
            "schema": 1, "coordinate_reference": "image_a",
            "demo_status": "curated showcase; development data only",
            "pairs": entries,
            "excluded_challenging_cases": [e for e in source_entries.values()
                                           if e["classification"] == "challenging"],
        })
        write_csv(handoff / "evaluation_per_pair.csv", rows)
        write_csv(handoff / "matching_sensitivity.csv", summaries)
        shutil.copyfile(ROOT / "integration/v3_handoff.md", handoff / "README.md")
        _preview(stage / PREVIEW, "Provisional V3 R166 | curated demonstration | development data",
                 ("Reference A", "Aligned and corrected B", "V3 mask", "V3 overlay"), demos, mask_columns={2})
        _preview(stage / COMPARISON, "V2 vs provisional V3 R166 | same cached preprocessing",
                 ("Reference A", "Aligned B", "V2 mask", "V3 mask", "V2 overlay", "V3 overlay"),
                 comparisons, mask_columns={2, 3})
        for name in NAMES:
            (stage / name).rename(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--verify-against", type=Path, help="optional directory of reviewed R166 masks")
    args = parser.parse_args()
    generate(args.output_dir, args.verify_against)
    print(f"Verified V3 handoff written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

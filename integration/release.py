"""Generate the verified V2 masks, handoff, and before/after previews."""
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from dip_project.alignment import AlignmentError
from difference_detection.image_io import read_image
from difference_detection.lab_v1 import detect_lab_v1
from evaluation.lab_threshold_sensitivity import draw_text, show_full
from .dataset import build_manifest
from .pipeline import _overlay, run_pair, save_result, write_json, write_png

ROOT = Path(__file__).resolve().parents[1]
MASKS, OVERLAYS, HANDOFF = "final_masks_v2", "final_overlays_v2", "sumeyra_handoff_v2"
PREVIEW, COMPARISON = "all_masks_preview_v2.png", "preprocessing_comparison.png"
DEMO_TITLE = "V2 curated demonstration | selected after visual review | no performance benchmark"


def write_batch_summaries(handoff, archive, summaries):
    active = {"demonstration", "development", "control"}
    write_json(handoff / "batch_summary.json",
               [row for row in summaries if row["classification"] in active])
    write_json(archive / "batch_summary.json",
               [row for row in summaries if row["classification"] == "challenging"])


def _raw_in_reference(a, b):
    if a.shape == b.shape:
        return b, np.ones(a.shape[:2], bool)
    h, w = (min(x, y) for x, y in zip(a.shape[:2], b.shape[:2]))
    baseline = np.zeros_like(a)
    valid = np.zeros(a.shape[:2], bool)
    baseline[:h, :w] = b[:h, :w]
    valid[:h, :w] = True
    return baseline, valid


def _preview(path, title, headings, rows, *, mask_columns):
    col, row_h = 335, 224
    canvas = np.full((75 + row_h * len(rows), col * len(headings), 3), 245, np.uint8)
    draw_text(canvas, title, 10, 25, .65)
    for i, text in enumerate(headings):
        draw_text(canvas, text, i * col + 10, 58, .6)
    for j, (name, images) in enumerate(rows):
        y = 75 + j * row_h
        draw_text(canvas, name, 10, y + 18)
        for i, image in enumerate(images):
            show_full(canvas, image, i * col + 8, y + 24, col - 16, row_h - 29,
                      binary=i in mask_columns)
    write_png(path, canvas)


def generate(root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    names = MASKS, OVERLAYS, HANDOFF, PREVIEW, COMPARISON
    collisions = [name for name in names if (output / name).exists()]
    if collisions:
        raise FileExistsError("Move the existing V2 deliverables before regenerating: " + ", ".join(collisions))
    archive = (root / "archive/challenging_cases" if output.resolve() == (root / "outputs").resolve()
               else output / "challenging_cases")
    if archive.exists():
        raise FileExistsError(f"Challenging-case archive already exists: {archive}")
    manifest = build_manifest(root)
    summaries, before_after, previews = [], [], []
    with TemporaryDirectory(prefix=".integration-", dir=output) as scratch:
        stage = Path(scratch)
        for name in (MASKS, OVERLAYS, HANDOFF):
            (stage / name).mkdir()
        challenge_stage = stage / "challenging_cases"
        for name in (MASKS, OVERLAYS):
            (challenge_stage / name).mkdir(parents=True)
        for case in manifest["pairs"]:
            name = case["pair"]
            classification = case["classification"]
            if not case["run_candidate"]:
                summaries.append({"pair": name, "status": "duplicate", "classification": classification,
                                  "duplicate_of": case["duplicate_of"]})
                continue
            a, b = (read_image(root / case[key]) for key in ("image_a", "image_b"))
            b_before, unwarped_valid = _raw_in_reference(a, b)
            before = detect_lab_v1(a, b_before, valid_overlap=unwarped_valid)
            reference_file = root / "outputs/final_masks" / f"{name}.png"
            verified = None
            if reference_file.exists():
                verified = np.array_equal(read_image(reference_file, cv2.IMREAD_UNCHANGED), before.binary_mask)
                if not verified:
                    raise ValueError(f"{name}: selected V1 differs from the published mask")
            try:
                run = run_pair(a, b, allow_unequal=case["requires_unequal_input_registration"])
            except AlignmentError as error:
                summaries.append({"pair": name, "status": "alignment_failed", "classification": classification,
                                  "error": str(error),
                                  "alignment_attempts": error.attempts, "v1_published_mask_match": verified})
                continue
            result, valid = run["result"], run["valid_overlap"]
            common = unwarped_valid & valid
            if not common.any():
                raise ValueError(f"{name}: before/after comparison has no common Image A pixels")
            if case["identical_control"] and result.binary_mask.any():
                raise ValueError("Identical control produced detections")
            before_counts = int(np.count_nonzero(before.binary_mask[common]))
            after_counts = int(np.count_nonzero(result.binary_mask[common]))
            count = int(np.count_nonzero(result.binary_mask))
            diagnostics = {
                "pair": name, "source_image_a": case["image_a"], "source_image_b": case["image_b"],
                "crop_alignment_warnings": case["crop_alignment_warnings"],
                "annotation_status": case["annotation_status"],
                "v1_published_mask_match": verified,
                "before_final_threshold_lab": before.final_threshold,
                "before_detected_pixels": before.diagnostics["detected_pixels"],
                "compared_common_valid_pixels": int(common.sum()),
                "before_detected_on_common": before_counts, "after_detected_on_common": after_counts,
            }
            target = challenge_stage if classification == "challenging" else stage
            pair_output = (target if classification == "challenging" else target / HANDOFF) / name
            save_result(pair_output, run, extra_diagnostics=diagnostics)
            write_png(target / MASKS / f"{name}.png", result.binary_mask, verify=True)
            after_overlay = _overlay(run["image_a"], result.binary_mask)
            write_png(target / OVERLAYS / f"{name}.png", after_overlay)
            before_overlay = _overlay(a, before.binary_mask)
            if case["main_preview"]:
                previews.append((f"{name} | {count:,} marked pixels | {run['alignment_method']}",
                                 (run["image_a"], run["image_b"], result.binary_mask, after_overlay)))
            before_after.append((f"{name} | common pixels: {before_counts:,} to {after_counts:,} marked",
                                 (b_before, before.binary_mask, before_overlay, run["image_b"],
                                  result.binary_mask, after_overlay)))
            summaries.append({"pair": name, "status": "ok", "classification": classification,
                              "alignment_method": run["alignment_method"],
                              "valid_fraction": float(valid.mean()), "after_detected_pixels": count,
                              "after_final_threshold_lab": result.final_threshold,
                              **{key: value for key, value in diagnostics.items() if key != "pair"}})
            print(f"{name}: {run['alignment_method']} | {before_counts:,} to {after_counts:,} "
                  f"marked on common overlap", flush=True)
        if not previews:
            raise ValueError("No demonstration pair produced verified V2 outputs")
        _preview(stage / PREVIEW, DEMO_TITLE,
                 ("Reference A", "Aligned + brightness corrected B", "Final mask", "Overlay on A"),
                 previews, mask_columns={2})
        _preview(stage / COMPARISON, "Same LAB detector before and after preprocessing | no ground truth",
                 ("Raw B in A grid", "Before mask", "Before overlay", "Preprocessed B", "After mask", "After overlay"),
                 before_after, mask_columns={1, 4})
        write_batch_summaries(stage / HANDOFF, challenge_stage, summaries)
        (stage / HANDOFF / "README.txt").write_text(
            "V2 handoff. Demonstration, development, and control pairs in Image A coordinates.\n"
            "Each successful pair includes two uint8 BGR images; binary_mask.png and valid_overlap.png "
            "use 0/255. LAB distances are float32 raw units in lab_difference.npy. A zero overlap pixel "
            "is excluded from matching, Otsu, and final detections. The diagnostics give both transform "
            "directions and the before/after counts on common valid pixels. The shared manifest lists "
            "excluded cases. No region outputs or accuracy scores are included.\n",
            encoding="utf-8",
        )
        for name in names:
            (stage / name).rename(output / name)
        archive.parent.mkdir(parents=True, exist_ok=True)
        challenge_stage.rename(archive)
    write_json(root / "data/dataset_manifest.json", manifest)
    for summary in summaries:
        if summary["status"] != "ok":
            print(f"{summary['pair']}: {summary['status']}: "
                  f"{summary.get('error', summary.get('duplicate_of', ''))}", flush=True)
    return summaries

"""Evaluate seven fixed detector variants on completed manual annotations."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from difference_detection.lab_v1 import detect_lab_v1, lab_image, symmetric_local_distance
from difference_detection.lab_v3 import detect_lab_v3
from .annotation_data import dataset, load, strict_mask
from .metrics import error_classes, rates, scored_pixels
from .region_metrics import matched_regions, proposal_metrics, region_rates
from .simple_detection import ROOT, otsu_cutoff, write_csv

METHODS = ("symmetric_local_otsu", "v2", "v3")
RATE_KEYS = ("precision", "recall", "f1", "iou", "false_positive_rate", "false_negative_rate")
COUNT_KEYS = ("tp", "fp", "tn", "fn")


@dataclass(frozen=True, order=True)
class SimpleConfig:
    radius: int
    lightness: float
    multiplier: float
    minimum_lab: float


V1 = SimpleConfig(1, 1.0, 1.15, 10.0)


def lab_scores(a, b, radius, lightness, valid):
    a, b = lab_image(a), lab_image(b)
    a[:, :, 0] *= lightness
    b[:, :, 0] *= lightness
    return symmetric_local_distance(a, b, radius, valid=valid)


def predict_lab(scores, otsu, config, valid):
    threshold = max(config.minimum_lab, config.multiplier * otsu)
    return ((scores > threshold) & valid).astype(np.uint8) * 255


def completed_cases(split, cases=None):
    """Yield verified annotations only, preserving the case's native Image A grid."""
    for case in dataset(split) if cases is None else cases:
        a, b = case.images()
        annotation = load(case, a.shape[:2])
        if annotation.status not in ("complete", "verified_control"):
            continue
        truth, ignore, _ = annotation.masks()
        _, _, regions = annotation.masks(include_boxes=True)
        valid = case.valid_mask(truth.shape)
        ignore[~valid] = 255
        if np.all(ignore):
            raise ValueError(f"{case.name}: no valid pixels remain to score")
        yield case, a, b, truth, ignore, regions, valid, annotation.box_ids


def run_method(a, b, method, valid):
    start = perf_counter()
    if method == "v2":
        mask = detect_lab_v1(a, b, valid_overlap=valid).binary_mask
    elif method == "v3":
        mask = detect_lab_v3(a, b, valid_overlap=valid).binary_mask
    else:
        config = SimpleConfig(1, 1.0, 1.0, 0.0)
        scores = lab_scores(a, b, config.radius, config.lightness, valid)
        raw_otsu, _ = otsu_cutoff(scores[valid], 0.0)
        mask = predict_lab(scores, raw_otsu, config, valid)
    return mask, perf_counter() - start


def aggregate(rows):
    results = []
    for method in METHODS:
        for subset in ("manual", "control"):
            group = [r for r in rows if r["method"] == method and r["subset"] == subset]
            if not group:
                continue
            exact = [r for r in group if r["pixel_metrics_eligible"]]
            counts = {key: sum(r[key] for r in exact) if exact else None for key in COUNT_KEYS}
            total = sum(r["genuine_regions"] for r in group)
            found = sum(r["detected_regions"] for r in group)
            false_positives = sum(r["false_positive_regions"] for r in group)
            row = {"method": method, "subset": subset, "pairs": len(group),
                   "ignored_pixels": sum(r["ignored_pixels"] for r in group), **counts,
                   "genuine_regions": total, "detected_regions": found,
                   "predicted_regions": sum(r["predicted_regions"] for r in group),
                   "false_positive_regions": false_positives, "pixel_scored_pairs": len(exact),
                   "mean_runtime_seconds": mean(r["runtime_seconds"] for r in group)}
            row.update({f"macro_{key}": mean(r[key] for r in exact) if exact else None
                        for key in RATE_KEYS})
            micro = rates(**counts) if exact else {}
            row.update({f"micro_{key}": micro.get(key) for key in RATE_KEYS})
            for key, value in region_rates(found, false_positives, total - found).items():
                scores = [r[key] for r in group if r[key] is not None]
                row[f"macro_{key}"] = mean(scores) if scores else None
                row[f"micro_{key}"] = value
            results.append(row)
    return results


def error_overlay(a, prediction, truth, ignore):
    tinted = a.copy()
    tp, fp, _, fn, ignored = error_classes(prediction, truth, ignore)
    for where, bgr in ((tp, (35, 235, 45)), (fp, (45, 45, 245)),
                       (fn, (245, 125, 30)), (ignored, (170, 170, 170))):
        tinted[where] = np.rint(.35 * a[where] + .65 * np.asarray(bgr)).astype(np.uint8)
    return tinted


def region_overlay(a, prediction, regions, ignore):
    tinted = a.copy()
    for region in regions.values():
        boundary, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(tinted, boundary, -1, (255, 160, 30), 1)
    detected = (prediction != 0) & (ignore == 0)
    tinted[detected] = np.rint(.5 * tinted[detected] + .5 * np.array((35, 35, 255))).astype(np.uint8)
    tinted[ignore != 0] = 150
    return tinted


def make_preview(output, name, a, overlays, *, region_only=False):
    figure = Figure(figsize=(13, 6.8), layout="constrained")
    FigureCanvasAgg(figure)
    legend = ("Blue annotation outline, red prediction, gray ignored" if region_only else
              "Green TP, red FP, blue FN, gray ignored")
    figure.suptitle(f"{name} | {legend} | Image A")
    axes = figure.subplots(1, 1 + len(overlays))
    for axis, (title, pixels) in zip(axes.flat, (("Input A", a), *overlays.items())):
        axis.imshow(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB), interpolation="nearest")
        axis.set_title(title.replace("_", " "), fontsize=10)
        axis.axis("off")
    figure.savefig(output / "evaluation_preview.png", dpi=125)


def make_plot(output, rows):
    rows = [row for row in rows if row["subset"] == "manual"]
    if not rows:
        return
    folder = output / "plots"
    folder.mkdir(exist_ok=True)
    figure = Figure(figsize=(12, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    positions = np.arange(len(rows))
    for i, (label, key) in enumerate((("Pixel F1", "macro_f1"),
                                      ("Region F1", "macro_region_f1"),
                                      ("Region recall", "macro_region_recall"))):
        axes[0].barh(positions + (i - 1) * .25,
                     [float("nan") if row[key] is None else row[key] for row in rows],
                     height=.23, label=label)
    axes[0].legend()
    axes[0].set_xlim(0, 1)
    axes[0].set_title("Macro detection quality")
    axes[1].barh(positions, [1000 * r["mean_runtime_seconds"] for r in rows])
    axes[1].set_title("Mean detector runtime (ms)")
    for axis in axes:
        axis.set_yticks(positions, [r["method"].replace("_", " ") for r in rows])
        axis.invert_yaxis()
    figure.savefig(folder / "baseline_comparison.png", dpi=125)


def evaluate(cases, output, *, preview_pair=None, proposal_root=None, coverage=.10,
             minimum_box_pixels=8, minimum_box_fraction=.01):
    cases = list(cases)
    if not any(not item[0].control for item in cases):
        raise ValueError("At least one completed manual annotation is required before scoring")
    names = {item[0].name for item in cases}
    if preview_pair is not None and preview_pair not in names:
        raise ValueError("The requested preview pair has no completed annotation")
    preview_pair = preview_pair or next(item[0].name for item in cases if not item[0].control)
    rows = []
    for case, a, b, truth, ignore, regions, valid, box_ids in cases:
        visuals = {}
        for method in METHODS:
            mask, runtime = run_method(a, b, method, valid)
            pixels = ({**dict.fromkeys((*COUNT_KEYS, *RATE_KEYS)),
                       "ignored_pixels": int(np.count_nonzero(ignore))}
                      if box_ids else scored_pixels(mask, truth, ignore))
            row = {"pair": case.name, "method": method, "subset": "control" if case.control else "manual",
                   "runtime_seconds": runtime, "pixel_metrics_eligible": not box_ids, **pixels,
                   **matched_regions(mask, regions, ignore, box_ids=box_ids, fraction=coverage,
                                     minimum_box_pixels=minimum_box_pixels,
                                     minimum_box_fraction=minimum_box_fraction)}
            for key in ("proposal_matches", "proposal_count", "proposal_truth_count",
                        "proposal_precision", "proposal_recall", "proposal_f1"):
                row[key] = None
            if not box_ids and proposal_root is not None and (folder := proposal_root / case.name / method).is_dir():
                proposals = [strict_mask(p, truth.shape) for p in sorted(folder.glob("*.png"))]
                row.update(proposal_metrics(proposals, regions, ignore))
            rows.append(row)
            if case.name == preview_pair:
                visuals[method] = (region_overlay(a, mask, regions, ignore) if box_ids else
                                   error_overlay(a, mask, truth, ignore))
        if visuals:
            output.mkdir(parents=True, exist_ok=True)
            make_preview(output, case.name, a, visuals, region_only=bool(box_ids))
    summary = aggregate(rows)
    write_csv(output / "metrics.csv", rows)
    write_csv(output / "baseline_comparison.csv", summary)
    make_plot(output, summary)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "independent"), default="development")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preview-pair")
    parser.add_argument("--proposals", type=Path)
    parser.add_argument("--region-coverage", type=float, default=.10)
    parser.add_argument("--box-min-pixels", type=int, default=8)
    parser.add_argument("--box-min-fraction", type=float, default=.01)
    parser.add_argument("--check", action="store_true", help="List annotation status without scoring")
    args = parser.parse_args()
    try:
        cases = dataset(args.split)
        if args.check:
            for case in cases:
                print(f"{case.name}: {load(case, case.images()[0].shape[:2]).status}")
            if not cases:
                print("No image pairs in this split")
            return
        output = args.output or ROOT / "outputs/evaluation" / args.split
        records = evaluate(completed_cases(args.split), output, preview_pair=args.preview_pair,
                           proposal_root=args.proposals, coverage=args.region_coverage,
                           minimum_box_pixels=args.box_min_pixels, minimum_box_fraction=args.box_min_fraction)
        print(f"Saved {len(records)} method/pair records to {output}")
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

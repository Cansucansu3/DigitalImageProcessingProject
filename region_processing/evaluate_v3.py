"""Run Region Processing on Seray's V3 handoff and evaluate against ground truth.

Usage (from the project folder):
    python region_processing/evaluate_v3.py
    python region_processing/evaluate_v3.py --handoff data/sumeyra_handoff_v3 --output outputs/region_processing_v3

Reads (never modifies):  <handoff>/<pair>/binary_mask.png, valid_overlap.png,
                         preprocessed_b.png, ground_truth/annotation.json
Writes (new folder):     <output>/<pair>/cleaned_mask.png, regions.json, boxes_overlay.png
                         <output>/evaluation_per_pair.csv, evaluation_summary.json

Two region-level evaluations are reported:

1. BOX metric (game metric). Each final box is assigned to the ground-truth
   box it overlaps most, if that overlap is at least 10% of the predicted box.
   - TP  = ground-truth differences that received at least one box
   - FP  = boxes assigned to no difference  +  duplicate boxes
           (a 2nd/3rd box on an already-found difference)
   - FN  = ground-truth differences with no box
   A merged box that covers two differences is assigned to only one of them,
   so over-merging is penalised as a miss.

2. SERAY metric: Seray's unmodified `matched_regions` (evaluation/region_metrics.py)
   applied to the cleaned mask, with her main rule (8 px / 1%). This is directly
   comparable with her evaluation_per_pair.csv for the raw V3 mask.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))

from region_processing.region_processor import extract_regions, DEFAULT_PARAMS  # noqa: E402
try:   # inside the team repository: Seray's evaluation package
    from evaluation.region_metrics import matched_regions                     # noqa: E402
except ImportError:   # standalone copy of this module
    from region_processing.team_evaluation.region_metrics import matched_regions  # noqa: E402


def default_handoff():
    """Local copy (data/...) if present, otherwise the team repository location."""
    for path in (PROJECT / "data" / "sumeyra_handoff_v3", PROJECT / "outputs" / "sumeyra_handoff_v3"):
        if path.exists():
            return path
    return PROJECT / "outputs" / "sumeyra_handoff_v3"

FOCUS_PAIRS = ("01-bird", "04-big-ben", "06-dollhouse", "07-beach")


# ---------------- loading ----------------

def read_mask(path, shape=None):
    values = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if values is None:
        raise FileNotFoundError(path)
    if values.ndim == 3:
        values = values[:, :, 0]
    if shape is not None and values.shape != shape:
        raise ValueError(f"{path}: shape {values.shape}, expected {shape}")
    return values


def load_pair(folder):
    folder = Path(folder)
    mask = read_mask(folder / "binary_mask.png")
    valid_path = folder / "valid_overlap.png"
    valid = read_mask(valid_path, mask.shape) if valid_path.exists() else np.full(mask.shape, 255, np.uint8)
    annotation = json.loads((folder / "ground_truth" / "annotation.json").read_text(encoding="utf-8-sig"))
    truth = {}
    for action in annotation["actions"]:
        if action["layer"] != "difference" or action["kind"] != "box":
            raise ValueError(f"{folder.name}: only box annotations are supported")
        (x0, y0), (x1, y1) = action["points"]
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        truth[action["region"]] = (x0, y0, x1 - x0 + 1, y1 - y0 + 1)   # inclusive -> (x, y, w, h)
    control = annotation["status"] == "verified_control"
    return mask, valid, truth, control


# ---------------- metrics ----------------

def rates(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    return precision, recall, f1


def _intersection(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0)


def box_metrics(pred_boxes, truth, min_fraction=0.10):
    assigned = {}      # truth id -> list of predicted box indexes
    unmatched = []
    for i, p in enumerate(pred_boxes):
        best, best_overlap = None, 0
        for name in sorted(truth):
            overlap = _intersection(p, truth[name])
            if overlap > best_overlap:
                best, best_overlap = name, overlap
        if best is not None and best_overlap >= min_fraction * p[2] * p[3]:
            assigned.setdefault(best, []).append(i)
        else:
            unmatched.append(i)
    tp = len(assigned)
    duplicates = sum(len(v) - 1 for v in assigned.values())
    fp = len(unmatched) + duplicates
    missed = sorted(set(truth) - set(assigned))
    precision, recall, f1 = rates(tp, fp, len(missed))
    return {"boxes": len(pred_boxes), "tp": tp, "fp_unmatched": len(unmatched),
            "fp_duplicates": duplicates, "fn": len(missed), "missed": missed,
            "box_precision": precision, "box_recall": recall, "box_f1": f1}


def seray_metrics(mask, valid, truth):
    shape = mask.shape
    regions = {}
    for name, (x, y, w, h) in truth.items():
        m = np.zeros(shape, np.uint8)
        m[y:y + h, x:x + w] = 255
        regions[name] = m
    ignore = np.where(valid > 0, 0, 255).astype(np.uint8)
    r = matched_regions(mask, regions, ignore, box_ids=set(truth), fraction=0.10,
                        minimum_box_pixels=8, minimum_box_fraction=0.01)
    return {"seray_fragments": r["predicted_regions"], "seray_unsupported": r["false_positive_regions"],
            "seray_hits": r["detected_regions"], "seray_missed": r["missed_regions"],
            "seray_precision": r["region_precision"], "seray_recall": r["region_recall"],
            "seray_f1": r["region_f1"]}


# ---------------- running ----------------

def evaluate_pair(folder, params, output=None):
    mask, valid, truth, control = load_pair(folder)
    result = extract_regions(mask, valid, **params)
    row = {"pair": Path(folder).name, "control": control, "genuine_regions": len(truth)}
    row.update(box_metrics(result["boxes"], truth))
    row.update(seray_metrics(result["cleaned_mask"], valid, truth))
    raw = seray_metrics(mask, valid, truth)
    row["raw_v3_fragments"] = raw["seray_fragments"]
    row["raw_v3_unsupported"] = raw["seray_unsupported"]
    row["raw_v3_hits"] = raw["seray_hits"]

    if output is not None:
        out = Path(output) / Path(folder).name
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "cleaned_mask.png"), result["cleaned_mask"])
        payload = {"pair": row["pair"], "coordinates": "Image A pixels, (x, y, width, height), "
                   "x/y = top-left, end exclusive", "parameters": params,
                   "boxes": [list(b) for b in result["boxes"]], "regions": result["regions"]}
        (out / "regions.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        picture = cv2.imread(str(Path(folder) / "preprocessed_b.png"))
        if picture is not None:
            for name, (x, y, w, h) in truth.items():         # ground truth: blue
                cv2.rectangle(picture, (x, y), (x + w - 1, y + h - 1), (255, 128, 0), 1)
            for r in result["regions"]:                       # predictions: red
                cv2.rectangle(picture, (r["x"], r["y"]),
                              (r["x"] + r["width"] - 1, r["y"] + r["height"] - 1), (0, 0, 255), 2)
                cv2.putText(picture, str(r["id"]), (r["x"], max(r["y"] - 3, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            cv2.imwrite(str(out / "boxes_overlay.png"), picture)
    return row


def summarize(rows):
    manual = [r for r in rows if not r["control"]]
    tp = sum(r["tp"] for r in manual)
    fp = sum(r["fp_unmatched"] + r["fp_duplicates"] for r in manual)
    fn = sum(r["fn"] for r in manual)
    precision, recall, f1 = rates(tp, fp, fn)
    controls_clean = all(r["boxes"] == 0 for r in rows if r["control"])
    return {"pairs": len(manual), "genuine_regions": tp + fn, "found": tp,
            "false_positive_boxes": fp,
            "duplicate_boxes": sum(r["fp_duplicates"] for r in manual),
            "micro_box_precision": precision, "micro_box_recall": recall, "micro_box_f1": f1,
            "macro_box_f1": float(np.mean([r["box_f1"] for r in manual])),
            "seray_hits": sum(r["seray_hits"] for r in manual),
            "seray_unsupported": sum(r["seray_unsupported"] for r in manual),
            "raw_v3_hits": sum(r["raw_v3_hits"] for r in manual),
            "raw_v3_unsupported": sum(r["raw_v3_unsupported"] for r in manual),
            "macro_seray_f1": float(np.mean([r["seray_f1"] for r in manual])),
            "identical_control_has_no_boxes": controls_clean}


def pair_folders(handoff):
    return sorted(p for p in Path(handoff).iterdir()
                  if p.is_dir() and (p / "binary_mask.png").exists())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--handoff", default=default_handoff(), type=Path)
    parser.add_argument("--output", default=PROJECT / "outputs" / "region_processing_v3", type=Path)
    args = parser.parse_args()

    if args.output.resolve() == args.handoff.resolve() or args.handoff.resolve() in args.output.resolve().parents:
        parser.error("Output must not be inside Seray's handoff folder")

    params = dict(DEFAULT_PARAMS)
    rows = [evaluate_pair(folder, params, args.output) for folder in pair_folders(args.handoff)]
    summary = summarize(rows)
    summary["parameters"] = params

    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.output / "evaluation_per_pair.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"{'pair':20s} {'GT':>3s} {'boxes':>5s} {'TP':>3s} {'FP':>3s} {'dup':>3s} {'FN':>3s} "
          f"{'P':>5s} {'R':>5s} {'F1':>5s} | raw V3 frag/unsup -> cleaned frag/unsup  missed")
    for r in rows:
        mark = " *" if r["pair"] in FOCUS_PAIRS else ""
        recall = "  -  " if r["box_recall"] is None else f"{r['box_recall']:.2f}"
        print(f"{r['pair'] + mark:20s} {r['genuine_regions']:3d} {r['boxes']:5d} {r['tp']:3d} "
              f"{r['fp_unmatched']:3d} {r['fp_duplicates']:3d} {r['fn']:3d} "
              f"{r['box_precision']:5.2f} {recall} {r['box_f1']:5.2f} | "
              f"{r['raw_v3_fragments']:4d}/{r['raw_v3_unsupported']:<4d} -> "
              f"{r['seray_fragments']:4d}/{r['seray_unsupported']:<4d} {r['missed'] or ''}")
    print("\nSUMMARY (7 annotated pairs, identical control excluded):")
    print(f"  found {summary['found']}/{summary['genuine_regions']} differences, "
          f"{summary['false_positive_boxes']} false-positive boxes "
          f"({summary['duplicate_boxes']} duplicates)")
    print(f"  box precision {summary['micro_box_precision']:.3f}  recall {summary['micro_box_recall']:.3f}  "
          f"F1 {summary['micro_box_f1']:.3f}  (macro F1 {summary['macro_box_f1']:.3f})")
    print(f"  Seray metric: raw V3 {summary['raw_v3_hits']} hits / {summary['raw_v3_unsupported']} unsupported "
          f"-> cleaned {summary['seray_hits']} hits / {summary['seray_unsupported']} unsupported")
    print(f"  identical control has no boxes: {summary['identical_control_has_no_boxes']}")

    # Same evaluation with the game's difficulty setting (app.py passes min_area)
    print("\nGAME DIFFICULTY (min_region_area passed by app.py):")
    difficulty = {}
    for label, area in (("hard", 60), ("medium", 200), ("easy", 500)):
        game_rows = [evaluate_pair(folder, dict(params, min_region_area=area))
                     for folder in pair_folders(args.handoff)]
        s = summarize(game_rows)
        difficulty[label] = {"min_region_area": area, **{k: s[k] for k in (
            "found", "genuine_regions", "false_positive_boxes", "micro_box_precision",
            "micro_box_recall", "micro_box_f1")}}
        print(f"  {label:6s} (>= {area:3d} px): found {s['found']}/{s['genuine_regions']}, "
              f"{s['false_positive_boxes']} FP boxes, F1 {s['micro_box_f1']:.3f}")
    summary["game_difficulty"] = difficulty
    (args.output / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()

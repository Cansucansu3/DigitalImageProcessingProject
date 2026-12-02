"""Deterministic development-only grid search and leave-one-pair-out validation."""
import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .annotation_data import dataset
from .metrics import scored_pixels
from .phase2 import SimpleConfig, V1, completed_cases, lab_scores, predict_lab
from .region_metrics import matched_regions
from .simple_detection import ROOT, otsu_cutoff, write_csv

RADII = (0, 1, 2, 3)
LIGHTNESS = (0.25, 0.5, 0.75, 1.0)
MULTIPLIERS = (0.9, 1.0, 1.15, 1.30, 1.50)
FLOORS = (5, 7.5, 10, 12.5, 15)
GRID = tuple(SimpleConfig(*values) for values in product(RADII, LIGHTNESS, MULTIPLIERS, FLOORS))


def optional_mean(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return mean(values) if values else None


def choose(configuration_rows, training_pairs):
    """Rank shared configurations exclusively with the named training pairs."""
    names = tuple(sorted(training_pairs))
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected distinct training pair names")
    summaries = []
    for config, rows in configuration_rows.items():
        training = [rows[name] for name in names]
        region_rates = [row["region_recall"] for row in training if row["region_recall"] is not None]
        if not region_rates:
            raise ValueError("At least one genuine valid region must appear in training")
        f1 = optional_mean(training, "f1")
        iou = optional_mean(training, "iou")
        recall = mean(region_rates)
        summaries.append({
            **asdict(config), "macro_f1": f1, "macro_iou": iou, "macro_region_recall": recall,
            "macro_region_precision": optional_mean(training, "region_precision"),
            "objective": mean(row["region_f1"] for row in training),
        })
    ordered = sorted(summaries, key=lambda row: (
        -row["objective"], -row["macro_region_recall"], -(row["macro_iou"] or 0),
        SimpleConfig(*(row[key] for key in asdict(V1))) != V1,
        row["radius"], -row["lightness"], row["multiplier"], row["minimum_lab"],
    ))
    best = SimpleConfig(*(ordered[0][key] for key in asdict(V1)))
    return best, ordered


def score_grid(cases):
    records = {config: {} for config in GRID}
    # Inputs are the saved V2 preprocessing cache. Each LAB map and its
    # valid-only Otsu cutoff serve all 25 multiplier/floor combinations.
    for case, a, b, truth, ignore, regions, valid, box_ids in cases:
        for radius, lightness in product(RADII, LIGHTNESS):
            scores = lab_scores(a, b, radius, lightness, valid)
            otsu, _ = otsu_cutoff(scores[valid], 0.0)
            for multiplier, minimum in product(MULTIPLIERS, FLOORS):
                config = SimpleConfig(radius, lightness, multiplier, minimum)
                mask = predict_lab(scores, otsu, config, valid)
                pixels = {} if box_ids else scored_pixels(mask, truth, ignore)
                region = matched_regions(mask, regions, ignore, box_ids=box_ids)
                records[config][case.name] = {key: pixels.get(key) for key in ("f1", "iou")}
                records[config][case.name].update(
                    {key: region[key] for key in ("region_recall", "region_precision", "region_f1",
                                                 "genuine_regions", "detected_regions",
                                                 "false_positive_regions", "missed_regions")})
    return records


def leave_one_pair_out(records, names):
    folds = []
    for held_out in sorted(names):
        training = sorted(set(names) - {held_out})
        config, _ = choose(records, training)
        folds.append({"held_out_pair": held_out, "training_pairs": "|".join(training),
                      **asdict(config), **records[config][held_out]})
    return folds


def optimize(cases, output):
    names = [item[0].name for item in cases]
    if len(names) < 3 or len(set(names)) != len(names):
        raise ValueError("Optimization needs at least three distinct development pairs")
    positive_pairs = sum(any(np.any((mask != 0) & (ignore == 0)) for mask in regions.values())
                         for _, _, _, _, ignore, regions, _, _ in cases)
    if positive_pairs < 2:
        raise ValueError("At least two development pairs need genuine, non-ignored regions")
    records = score_grid(cases)
    folds = leave_one_pair_out(records, names)
    best, rankings = choose(records, names)
    recalls = [row["region_recall"] for row in folds if row["region_recall"] is not None]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "optimization_summary.csv", rankings)
    write_csv(output / "leave_one_pair_out.csv", folds)
    (output / "preliminary_config.json").write_text(json.dumps({
        "status": "preliminary_development_only_on_cached_v2_preprocessing",
        "config": asdict(best),
        "development_pairs": sorted(names),
        "objective": "development macro region F1",
        "selection_ties": "higher region recall, higher macro IoU, V1, then deterministic parameter order",
        "leave_one_pair_out_macro_f1": optional_mean(folds, "f1"),
        "leave_one_pair_out_macro_iou": optional_mean(folds, "iou"),
        "leave_one_pair_out_macro_region_f1": optional_mean(folds, "region_f1"),
        "leave_one_pair_out_macro_region_recall": mean(recalls),
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/optimization")
    args = parser.parse_args()
    try:
        expected = [case for case in dataset("development") if not case.control]
        cases = list(completed_cases("development", cases=expected))
        present = {item[0].name for item in cases}
        missing = [case.name for case in expected if case.name not in present]
        if missing:
            raise ValueError("Complete manual annotations before optimization: " + ", ".join(missing))
        optimize(cases, args.output)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

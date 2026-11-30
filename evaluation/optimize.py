"""Optional Optuna search on explicitly supplied validation annotations."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import mean

import cv2

from difference_detection import DifferenceConfig, detect_differences
from difference_detection.config import FEATURES
from difference_detection.image_io import read_image
from .benchmark import ImagePair, read_manifest
from .metrics import pixel_metrics


def optimize(validation_pairs: list[ImagePair], *, trials: int = 40, seed: int = 0) -> DifferenceConfig:
    """Maximize per-pair macro F1 on labeled validation pairs."""
    distinct = {frozenset((p.image_a.resolve(), p.image_b.resolve())) for p in validation_pairs}
    if len(distinct) < 2 or any(p.ground_truth is None for p in validation_pairs):
        raise ValueError("Provide at least two distinct validation pairs and a mask for every pair")
    if trials < 1:
        raise ValueError("trials must be positive")
    try:
        import optuna
    except ImportError as error:
        raise RuntimeError("Install optional dependency optuna to enable optimization") from error

    dataset = [(read_image(p.image_a), read_image(p.image_b),
                read_image(p.ground_truth, cv2.IMREAD_UNCHANGED)) for p in validation_pairs]
    base = DifferenceConfig()
    # Validate the annotations before starting any trials.
    for a, b, truth in dataset:
        pixel_metrics(detect_differences(a, b, base).binary_mask, truth)
    if not any(truth.any() for _, _, truth in dataset):
        raise ValueError("Validation requires at least one annotation with changed pixels")

    def trial_config(trial):
        return replace(
            base, hysteresis_basis="local",
            feature_weights=tuple(trial.suggest_float(f"weight_{name}", 0.1, 1.0) for name in FEATURES),
            feature_scales=tuple(scale * trial.suggest_float(f"scale_{name}", 0.7, 1.4)
                                 for name, scale in zip(FEATURES, base.feature_scales)),
            lab_weights=(trial.suggest_float("lab_lightness", 0.25, 0.7),
                         trial.suggest_float("lab_a", 0.7, 1.3), 1.0),
            hybrid_max_fraction=trial.suggest_float("max_fraction", 0.35, 0.85),
            mad_multiplier=trial.suggest_float("mad_multiplier", 2.5, 7.0),
            minimum_threshold=trial.suggest_float("minimum_threshold", 0.12, 0.40),
            hysteresis_low_ratio=trial.suggest_float("low_ratio", 0.45, 0.85),
            local_window=trial.suggest_int("local_window", 7, 23, step=4),
            threshold_window=trial.suggest_int("threshold_window", 15, 47, step=8),
        )

    def objective(trial):
        config = trial_config(trial)
        return mean(pixel_metrics(detect_differences(a, b, config).binary_mask, truth)["f1"]
                    for a, b, truth in dataset)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return trial_config(optuna.trial.FixedTrial(study.best_params))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation_manifest", type=Path)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = optimize(read_manifest(args.validation_manifest), trials=args.trials, seed=args.seed)
    args.output.write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()


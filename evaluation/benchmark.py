"""Evaluate manually supplied pairs with optional binary annotations."""
import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path

import cv2

from difference_detection import DifferenceConfig, detect_differences
from difference_detection.baselines import baseline_detections
from difference_detection.image_io import read_image
from .metrics import pixel_metrics


@dataclass(frozen=True)
class ImagePair:
    image_a: Path
    image_b: Path
    ground_truth: Path | None = None


def read_manifest(path: Path) -> list[ImagePair]:
    """Read manifest paths relative to the manifest file."""
    entries = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest must contain a nonempty list of image pairs")
    return [ImagePair(path.parent / entry["image_a"], path.parent / entry["image_b"],
                      path.parent / entry["ground_truth"] if entry.get("ground_truth") else None)
            for entry in entries]


def benchmark(
    pairs: Sequence[ImagePair], configs: Mapping[str, DifferenceConfig] | None = None,
    *, baselines: bool = True,
) -> list[dict]:
    """Return per-pair records, omitting accuracy metrics for unlabeled pairs."""
    configs = {"detector": DifferenceConfig()} if configs is None else configs
    rows = []
    for pair in pairs:
        a, b = read_image(pair.image_a), read_image(pair.image_b)
        truth = read_image(pair.ground_truth, cv2.IMREAD_UNCHANGED) if pair.ground_truth is not None else None
        runs = {f"baseline/{name}": value for name, value in baseline_detections(a, b).items()} if baselines else {}
        for name, config in configs.items():
            result = detect_differences(a, b, config)
            runs[f"detector/{name}"] = (result.binary_mask, result.diagnostics["runtime_seconds"])
        for name, (mask, runtime) in runs.items():
            row = {"image_a": str(pair.image_a), "image_b": str(pair.image_b),
                   "method": name, "runtime_seconds": runtime}
            if truth is not None:
                row.update(pixel_metrics(mask, truth))
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--config", type=Path, help="JSON object of DifferenceConfig overrides")
    parser.add_argument("--no-baselines", action="store_true")
    args = parser.parse_args()
    reference = DifferenceConfig()
    if args.config:
        overrides = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if not isinstance(overrides, dict):
            parser.error("Config JSON must contain an object")
        reference = DifferenceConfig(**overrides)
    configs = {"configured": reference} if args.config else None
    if args.ablation:
        from .ablation import comparison_configs
        configs = comparison_configs(reference)
    report = json.dumps(benchmark(read_manifest(args.manifest), configs,
                                  baselines=not args.no_baselines), indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()



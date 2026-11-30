"""Run the detector against a user-supplied image pair."""
import argparse
import json
from pathlib import Path
import sys

# Support direct script execution from an uninstalled checkout.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from difference_detection import DifferenceConfig, detect_differences
from difference_detection.baselines import baseline_detections
from difference_detection.image_io import read_image
from difference_detection.visualization import save_debug


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-a", required=True, type=Path)
    parser.add_argument("--image-b", required=True, type=Path)
    parser.add_argument("--output-dir", default=Path("outputs"), type=Path)
    parser.add_argument("--config", type=Path, help="JSON object of DifferenceConfig overrides")
    parser.add_argument("--fusion", choices=("mean", "max", "hybrid"))
    parser.add_argument("--threshold", choices=("otsu", "mad", "local", "hysteresis"))
    parser.add_argument("--baselines", action="store_true")
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument("--no-maps", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    try:
        overrides = json.loads(args.config.read_text(encoding="utf-8-sig")) if args.config else {}
        if not isinstance(overrides, dict):
            raise ValueError("Config JSON must contain an object")
        if args.fusion:
            overrides["fusion"] = args.fusion
        if args.threshold:
            overrides["threshold_method"] = args.threshold
        a, b = read_image(args.image_a), read_image(args.image_b)
        result = detect_differences(a, b, DifferenceConfig(**overrides))
        baselines = baseline_detections(a, b) if args.baselines else {}
        save_debug(a, b, result, args.output_dir, baseline_masks={
            name: mask for name, (mask, _) in baselines.items()
        }, figure=not args.no_figure, show=args.show, save_maps=not args.no_maps)
    except (OSError, TypeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    print(f"Saved results to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()


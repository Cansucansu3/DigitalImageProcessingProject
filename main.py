"""Command-line entry point for the integrated preprocessing + V1 detector."""
import argparse
from pathlib import Path

from integration.pipeline import run_batch, run_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image-a", type=Path)
    mode.add_argument("--batch", type=Path, help="directory of pair folders with image_a.png/image_b.png")
    parser.add_argument("--image-b", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/integration"))
    parser.add_argument("--filter", choices=("gaussian", "median", "bilateral"), default="gaussian")
    args = parser.parse_args()
    if args.image_a is not None:
        if args.image_b is None:
            parser.error("--image-b is required with --image-a")
        run_paths(args.image_a, args.image_b, args.output_dir, filter_method=args.filter)
    else:
        if args.image_b is not None:
            parser.error("--image-b cannot be used with --batch")
        run_batch(args.batch, args.output_dir, filter_method=args.filter)
    print(f"Saved integration results to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

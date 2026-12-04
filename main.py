"""Historical V1 export CLI. For the final V3 game run: python -m streamlit run app.py."""
import argparse
from pathlib import Path

from dip_project.alignment import AlignmentError
from integration.pipeline import run_batch, run_paths
from integration.release import ROOT, generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image-a", type=Path)
    mode.add_argument("--batch", type=Path, help="directory of pair folders with image_a.png and image_b.png")
    mode.add_argument("--release", action="store_true", help="audit and run the shared dataset")
    parser.add_argument("--image-b", type=Path)
    parser.add_argument("--allow-unequal", action="store_true", help="allow native-size registration into A")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / ("outputs" if args.release else "outputs/integration")
    try:
        if args.release:
            if args.image_b is not None or args.allow_unequal:
                parser.error("Release mode takes input pairs and native sizes from the dataset manifest")
            generate(ROOT, output)
        elif args.image_a is not None:
            if args.image_b is None:
                parser.error("--image-b is required with --image-a")
            run_paths(args.image_a, args.image_b, output, allow_unequal=args.allow_unequal)
        else:
            if args.image_b is not None:
                parser.error("--image-b cannot be used with --batch")
            summaries = run_batch(args.batch, output, allow_unequal=args.allow_unequal)
            failures = [row for row in summaries if row["status"] != "ok"]
            for row in failures:
                print(f"{row['pair']}: {row['error']}")
            if failures or not summaries:
                parser.exit(1, f"Batch has failures or no pairs. See {output / 'batch_summary.json'}\n")
    except (AlignmentError, ValueError, OSError, TypeError) as error:
        parser.exit(2, f"{error}\n")
    print(f"Saved integration results to {output.resolve()}")


if __name__ == "__main__":
    main()

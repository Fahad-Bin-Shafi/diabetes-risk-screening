"""Command line interface."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import __version__, data, train
from .predict import Screener
from .schema import DataError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="screening", description="Diabetes risk screening.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    sub = commands.add_parser("download", help="Fetch the CDC health indicators dataset.")
    sub.add_argument("--dir", type=Path, default=Path("data"))

    sub = commands.add_parser("train", help="Train and evaluate a model.")
    sub.add_argument("--input", type=Path, default=Path("data") / data.FILE_NAME)
    sub.add_argument("--synthetic", type=int, metavar="ROWS", help="use generated data")
    sub.add_argument("--output", type=Path, default=Path("artifacts"))
    sub.add_argument("--target-sensitivity", type=float, default=0.8)
    sub.add_argument("--quick", action="store_true", help="fast, less precise run")

    sub = commands.add_parser("score", help="Score survey answers in a CSV file.")
    sub.add_argument("input", type=Path)
    sub.add_argument("--model", type=Path, default=Path("artifacts") / train.MODEL_FILE)
    sub.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "download":
            path = data.download(args.dir)
            print(f"Dataset ready: {path}\nSHA-256: {data.sha256(path)}")
            print(f"{data.DATASET_SOURCE}\n{data.DATASET_PAGE}")
        elif args.command == "train":
            if not 0.5 <= args.target_sensitivity < 1:
                raise DataError("--target-sensitivity must be at least 0.5 and below 1")
            if args.synthetic:
                frame = data.synthetic(args.synthetic)
                source = "Generated sample data (not real people)"
            else:
                frame = data.load(args.input)
                source = data.DATASET_SOURCE
            quick = {"folds": 3, "trees": 30, "bootstrap_rounds": 40,
                     "importance_repeats": 1} if args.quick else {}
            settings = train.Settings(target_sensitivity=args.target_sensitivity, **quick)
            results = train.train(frame, args.output, settings, source, log=print)
            test = results["test"]
            print(f"\nSelected: {results['selected']}")
            print(f"ROC-AUC {test['roc_auc']:.3f}  PR-AUC {test['pr_auc']:.3f}  "
                  f"Brier {test['brier']:.4f}")
            print(f"Threshold {results['threshold']:.3f}: sensitivity "
                  f"{test['sensitivity']:.1%}, specificity {test['specificity']:.1%}, "
                  f"referred {test['referral_rate']:.1%}")
            print(f"Model card: {args.output / 'model_card.md'}")
        else:
            frame = pd.read_csv(args.input)
            result = pd.concat([frame, Screener(args.model).score(frame)], axis=1)
            if args.output:
                result.to_csv(args.output, index=False)
                print(f"Wrote {len(result)} row(s) to {args.output}")
            else:
                print(result[["probability", "refer_for_test"]].to_string())
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

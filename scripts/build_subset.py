from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.subset_builder import SubsetBuildConfig, build_stratified_subset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build stratified MTG-Jamendo subset.")
    parser.add_argument("--input_csv", type=Path, required=True, help="Full metadata CSV path.")
    parser.add_argument("--output_csv", type=Path, required=True, help="Subset metadata CSV path.")
    parser.add_argument("--subset_size", type=int, default=10_000)
    parser.add_argument("--min_samples_per_tag", type=int, default=20)
    parser.add_argument("--random_seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input_csv)
    cfg = SubsetBuildConfig(
        subset_size=args.subset_size,
        random_seed=args.random_seed,
        min_samples_per_tag=args.min_samples_per_tag,
    )
    subset_df = build_stratified_subset(df, cfg=cfg, tags_col="genre_tags")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    subset_df.to_csv(args.output_csv, index=False)
    print(f"Saved subset: {args.output_csv} ({len(subset_df)} tracks)")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

EXTS = [".mp3", ".m4a", ".webm", ".wav", ".ogg", ".opus", ".flac"]


def has_audio(path_str: str) -> bool:
    p = Path(path_str)
    if p.exists():
        return True
    return any(p.with_suffix(ext).exists() for ext in EXTS)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Filter subset CSV to rows where audio file exists; save for benchmarks."
    )
    p.add_argument("--subset_csv", type=Path, required=True, help="Full subset CSV (e.g. mtg_subset_10k.csv).")
    p.add_argument(
        "--output_csv",
        type=Path,
        default=Path("data/mtg_subset_downloaded.csv"),
        help="Output CSV with only rows that have local audio.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.subset_csv)
    mask = df["audio_path"].astype(str).apply(has_audio)
    out = df[mask].copy()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)
    print(f"Saved {len(out)} rows with local audio -> {args.output_csv}")


if __name__ == "__main__":
    main()

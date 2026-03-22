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
    parser = argparse.ArgumentParser(description="Count downloaded audio files for subset CSV.")
    parser.add_argument("--subset_csv", type=Path, required=True)
    parser.add_argument(
        "--output_csv",
        type=Path,
        default=None,
        help="If set, write rows with existing audio to this CSV (same as refresh_downloaded_subset).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.subset_csv)
    mask = df["audio_path"].astype(str).apply(has_audio)
    downloaded = int(mask.sum())
    total = int(len(df))
    pct = (downloaded / total * 100.0) if total else 0.0
    print(f"Downloaded: {downloaded}/{total} ({pct:.2f}%)")
    if args.output_csv is not None:
        out = df[mask].copy()
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.output_csv, index=False)
        print(f"Wrote {len(out)} rows -> {args.output_csv}")


if __name__ == "__main__":
    main()

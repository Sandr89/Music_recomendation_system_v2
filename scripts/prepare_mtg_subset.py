from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.subset_builder import SubsetBuildConfig, build_stratified_subset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare MTG-Jamendo stratified subset CSV (~10k).")
    parser.add_argument("--genre_tsv", type=Path, required=True, help="Path to autotagging_genre.tsv")
    parser.add_argument("--meta_tsv", type=Path, required=True, help="Path to raw.meta.tsv")
    parser.add_argument("--output_csv", type=Path, default=Path("data/mtg_subset_10k.csv"))
    parser.add_argument("--audio_dir", type=Path, default=Path("data/audio"))
    parser.add_argument("--subset_size", type=int, default=10_000)
    parser.add_argument("--min_samples_per_tag", type=int, default=20)
    parser.add_argument("--random_seed", type=int, default=42)
    return parser.parse_args()


def _extract_genre_tags(raw_tag_blob: str) -> str:
    if not isinstance(raw_tag_blob, str):
        return ""
    tags = []
    for tok in raw_tag_blob.split("\t"):
        tok = tok.strip()
        if tok.startswith("genre---"):
            tags.append(tok.replace("genre---", "").strip())
    return ";".join(sorted(set(t for t in tags if t)))


def _read_genre_tsv(path: Path) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        if header is None:
            return pd.DataFrame(columns=["track_id", "raw_tags"])
        for row in reader:
            if len(row) < 6:
                continue
            track_id = row[0]
            raw_tags = "\t".join(row[5:])  # tags may contain multiple tab-separated columns
            rows.append({"track_id": track_id, "raw_tags": raw_tags})
    return pd.DataFrame(rows)


def _read_meta_tsv(path: Path) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        _ = next(reader, None)  # header
        for row in reader:
            if len(row) < 2:
                continue
            track_id = row[0]
            track_url = row[-1]
            rows.append({"track_id": track_id, "track_url": track_url})
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    tmp = _read_genre_tsv(args.genre_tsv)
    meta_df = _read_meta_tsv(args.meta_tsv)

    tmp["genre_tags"] = tmp["raw_tags"].astype(str).apply(_extract_genre_tags)
    tmp = tmp[tmp["genre_tags"].str.len() > 0].copy()

    merged = tmp.merge(meta_df[["track_id", "track_url"]], on="track_id", how="left")
    merged["track_id"] = merged["track_id"].astype(str)
    merged["audio_path"] = merged["track_id"].apply(lambda x: str(args.audio_dir / f"{x}.mp3"))

    cfg = SubsetBuildConfig(
        subset_size=args.subset_size,
        random_seed=args.random_seed,
        min_samples_per_tag=args.min_samples_per_tag,
    )
    subset = build_stratified_subset(merged[["track_id", "audio_path", "genre_tags", "track_url"]], cfg=cfg, tags_col="genre_tags")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(args.output_csv, index=False)
    print(f"Saved subset CSV: {args.output_csv} ({len(subset)} tracks)")


if __name__ == "__main__":
    main()

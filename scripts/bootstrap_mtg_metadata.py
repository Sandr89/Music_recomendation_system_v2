from __future__ import annotations

import argparse
from pathlib import Path
import urllib.request


BASE_RAW = "https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data"
FILES = {
    "autotagging_genre.tsv": f"{BASE_RAW}/autotagging_genre.tsv",
    "raw.meta.tsv": f"{BASE_RAW}/raw.meta.tsv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download MTG-Jamendo metadata TSV files.")
    parser.add_argument("--output_dir", type=Path, default=Path("data/mtg_metadata"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in FILES.items():
        out = args.output_dir / fname
        print(f"Downloading {fname} ...")
        urllib.request.urlretrieve(url, out)
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()

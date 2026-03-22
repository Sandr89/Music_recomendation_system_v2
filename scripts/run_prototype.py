from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run music recommendation prototype experiments.")
    parser.add_argument("--metadata_csv", type=Path, required=True, help="Path to metadata CSV.")
    parser.add_argument(
        "--encoder",
        type=str,
        default="mert",
        choices=["mert", "mert-real", "clap", "panns", "vggish"],
        help="Audio encoder name.",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="concat",
        choices=["concat", "weighted", "audio-only", "genre-only"],
        help="Fusion strategy.",
    )
    parser.add_argument(
        "--genre_classifier",
        type=str,
        default="hash",
        choices=["hash", "clap-zero-shot"],
        help="Genre classifier backend.",
    )
    parser.add_argument("--top_k", type=int, default=10, help="Number of recommendations per query.")
    parser.add_argument("--output_json", type=Path, default=Path("artifacts/metrics.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.metadata_csv)
    result = run_experiment(
        metadata_df=df,
        encoder_name=args.encoder,
        strategy=args.strategy,
        genre_classifier_name=args.genre_classifier,
        top_k=args.top_k,
    )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "encoder": result.encoder,
        "genre_classifier": result.genre_classifier,
        "strategy": result.strategy,
        "metrics": result.metrics,
    }
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

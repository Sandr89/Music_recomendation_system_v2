from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark genre classifiers for stage 1.2.")
    parser.add_argument("--metadata_csv", type=Path, required=True, help="Path to metadata CSV.")
    parser.add_argument("--encoder", type=str, default="mert", choices=["mert", "mert-real", "clap", "panns", "vggish"])
    parser.add_argument(
        "--genre_classifiers",
        type=str,
        nargs="+",
        default=["hash", "clap-zero-shot"],
        choices=["hash", "clap-zero-shot"],
    )
    parser.add_argument("--strategy", type=str, default="concat", choices=["concat", "weighted", "audio-only", "genre-only"])
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--sample_size", type=int, default=0)
    parser.add_argument("--output_json", type=Path, default=Path("artifacts/genre_classifier_benchmark.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.metadata_csv)
    if args.sample_size and args.sample_size > 0:
        df = df.head(args.sample_size).copy()

    rows = []
    for clf_name in args.genre_classifiers:
        start = perf_counter()
        result = run_experiment(
            metadata_df=df,
            encoder_name=args.encoder,
            strategy=args.strategy,
            genre_classifier_name=clf_name,
            top_k=args.top_k,
        )
        elapsed = perf_counter() - start
        rows.append(
            {
                "encoder": result.encoder,
                "genre_classifier": result.genre_classifier,
                "strategy": result.strategy,
                "n_tracks": len(df),
                "elapsed_sec": elapsed,
                "sec_per_track": elapsed / max(len(df), 1),
                "metrics": result.metrics,
            }
        )
        print(f"[{clf_name}] done in {elapsed:.2f}s")

    payload = {"results": rows}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommend_upload import recommend_for_uploaded_audio


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Recommend tracks for an audio file using a built FAISS index.")
    p.add_argument("--index_dir", type=Path, required=True, help="FAISS index directory (index.faiss + index_meta.json).")
    p.add_argument("--audio_path", type=str, required=True, help="Path to query audio file.")
    p.add_argument("--track_id", type=str, default="query", help="Synthetic track id for query vector.")
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--output_json", type=Path, default=Path("artifacts/faiss_recommendations.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()

    result = recommend_for_uploaded_audio(
        audio_path=args.audio_path,
        index_dir=args.index_dir,
        top_k=args.top_k,
        query_track_id=str(args.track_id),
    )
    recs = [r.track_id for r in result.recommendations]

    payload = {
        "query_audio_path": str(args.audio_path),
        "top_k": args.top_k,
        "recommendations": recs,
        "scores": [r.score for r in result.recommendations],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()


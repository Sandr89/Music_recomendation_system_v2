from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import faiss
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion import load_weighted_pca_bundle
from src.pipeline import compute_track_vectors


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Query a FAISS index (top-K retrieval).")
    p.add_argument("--index_dir", type=Path, required=True)
    p.add_argument("--metadata_csv", type=Path, required=True)
    p.add_argument("--query_track_id", type=str, required=True)
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--output_json", type=Path, default=Path("artifacts/faiss_query.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()

    meta = json.loads((args.index_dir / "index_meta.json").read_text(encoding="utf-8"))
    track_ids: list[str] = [str(t) for t in meta["track_ids"]]
    genre_labels: list[str] = [str(t) for t in meta.get("genre_labels", [])]

    index = faiss.read_index(str(args.index_dir / "index.faiss"))

    df = pd.read_csv(args.metadata_csv)
    query_row = df[df["track_id"].astype(str) == str(args.query_track_id)]
    if query_row.empty:
        raise ValueError(f"query_track_id={args.query_track_id} not found in metadata_csv")
    query_row = query_row.iloc[[0]].copy()

    weighted_pcas = None
    weighted_alpha = float(meta.get("weighted_alpha", 0.9))
    if str(meta["strategy"]) == "weighted":
        bundle = load_weighted_pca_bundle(args.index_dir)
        if bundle is None:
            raise FileNotFoundError(
                f"weighted index requires {args.index_dir / 'weighted_fusion_pca.joblib'}; rebuild the weighted index."
            )
        pca_a, pca_g, weighted_alpha = bundle
        weighted_pcas = (pca_a, pca_g)

    # Build unified vector with the same encoder/classifier/genre-label set as offline indexing.
    vectors, _, _ = compute_track_vectors(
        metadata_df=query_row,
        encoder_name=meta["encoder"],
        strategy=meta["strategy"],
        genre_classifier_name=meta["genre_classifier"],
        genre_labels=genre_labels,
        weighted_pcas=weighted_pcas,
        weighted_alpha=weighted_alpha,
    )

    vectors = vectors.astype(np.float32)
    _, indices = index.search(vectors, args.top_k + 1)

    recs: list[str] = []
    for j in indices[0]:
        cand_tid = track_ids[int(j)]
        if cand_tid == str(args.query_track_id):
            continue
        recs.append(str(cand_tid))
        if len(recs) >= args.top_k:
            break

    payload = {"query_track_id": str(args.query_track_id), "top_k": args.top_k, "recommendations": recs}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()


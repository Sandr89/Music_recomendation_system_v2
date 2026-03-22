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

from src.evaluation import evaluate_recommendations
from src.models.audio_encoders import build_encoder


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def _resolve_audio_path(audio_path: str) -> str:
    p = Path(str(audio_path))
    if p.is_absolute():
        return str(p)
    return str(PROJECT_ROOT / p)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a FAISS index with offline metrics.")
    p.add_argument(
        "--index_dir",
        type=Path,
        required=True,
        help="Directory with index.faiss, vectors.npy, index_meta.json.",
    )
    p.add_argument(
        "--metadata_csv",
        type=Path,
        required=True,
        help="Must contain track_id + genre_tags for the same subset.",
    )
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument(
        "--output_json", type=Path, default=Path("artifacts/faiss_metrics.json")
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    meta_path = args.index_dir / "index_meta.json"
    index_path = args.index_dir / "index.faiss"
    vectors_path = args.index_dir / "vectors.npy"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    track_ids: list[str] = [str(t) for t in meta["track_ids"]]

    index = faiss.read_index(str(index_path))
    vectors = np.load(vectors_path)

    # Request top_k+1 because nearest neighbor is typically the query track itself.
    scores, indices = index.search(vectors, args.top_k + 1)

    recommendations: dict[str, list[str]] = {}
    for i, query_tid in enumerate(track_ids):
        recs: list[str] = []
        for j in indices[i]:
            cand_tid = track_ids[int(j)]
            if cand_tid == str(query_tid):
                continue
            recs.append(str(cand_tid))
            if len(recs) >= args.top_k:
                break
        recommendations[str(query_tid)] = recs

    metadata_df = pd.read_csv(args.metadata_csv)
    # Compute metrics relative to the same candidate set as the index.
    metadata_df = metadata_df[
        metadata_df["track_id"].astype(str).isin({str(t) for t in track_ids})
    ].copy()

    # Audio embedding similarity metrics (based on encoder output),
    # to estimate how similar recommendations are "by sound".
    encoder = build_encoder(meta["encoder"])
    df_by_id = metadata_df.copy()
    df_by_id["track_id"] = df_by_id["track_id"].astype(str)
    df_by_id = df_by_id.set_index("track_id", drop=False)

    audio_paths_in_index_order: list[str] = []
    for tid in track_ids:
        tid = str(tid)
        if tid in df_by_id.index:
            audio_paths_in_index_order.append(
                _resolve_audio_path(str(df_by_id.loc[tid, "audio_path"]))
            )
        else:
            audio_paths_in_index_order.append(_resolve_audio_path(""))

    audio_emb = encoder.encode(audio_paths_in_index_order).astype(np.float32)
    audio_emb = _l2_normalize(audio_emb)
    id_to_idx = {str(tid): i for i, tid in enumerate(track_ids)}

    metrics = evaluate_recommendations(
        recommendations=recommendations,
        metadata_df=metadata_df,
        k_values=(5, 10),
    )

    for k in (5, 10):
        mean_sims: list[float] = []
        for query_tid, rec_ids in recommendations.items():
            q_idx = id_to_idx.get(str(query_tid))
            if q_idx is None:
                continue
            rec_ids = rec_ids[:k]
            if not rec_ids:
                continue

            sims: list[float] = []
            for rid in rec_ids:
                r_idx = id_to_idx.get(str(rid))
                if r_idx is None:
                    continue
                sims.append(float(np.dot(audio_emb[q_idx], audio_emb[r_idx])))

            if sims:
                mean_sims.append(float(np.mean(sims)))

        metrics[f"AudioCosineMean@{k}"] = float(np.mean(mean_sims)) if mean_sims else 0.0

    payload = {"index_dir": str(args.index_dir), "metrics": metrics}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()


from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import faiss
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion import l2_normalize
from src.models.audio_encoders import build_encoder
from src.models.genre_classifier import build_genre_classifier


def _parse_tag_set(genre_tags_cell: str) -> set[str]:
    if not isinstance(genre_tags_cell, str) or not genre_tags_cell.strip():
        return set()
    return {t.strip() for t in genre_tags_cell.split(";") if t.strip()}


def _compute_total_relevant(tag_sets: list[set[str]]) -> np.ndarray:
    """
    total_relevant[i] = number of candidates j!=i with overlap(tag_i, tag_j) > 0.
    This is constant across alpha; precompute once for recall.
    """
    n = len(tag_sets)
    total = np.zeros(n, dtype=np.int32)
    for i in range(n):
        ti = tag_sets[i]
        if not ti:
            continue
        cnt = 0
        for j in range(n):
            if j == i:
                continue
            if ti.intersection(tag_sets[j]):
                cnt += 1
        total[i] = cnt
    return total


def _precision_at(rel: list[int], k: int) -> float:
    return float(sum(rel[:k]) / max(k, 1))


def _recall_at(rel: list[int], total_relevant: int, k: int) -> float:
    denom = max(total_relevant, 1)
    return float(sum(rel[:k]) / denom)


def _mrr(rel: list[int]) -> float:
    for idx, r in enumerate(rel, start=1):
        if r:
            return 1.0 / idx
    return 0.0


def main() -> None:
    p = argparse.ArgumentParser(description="Mini alpha sweep for weighted fusion.")
    p.add_argument("--metadata_csv", type=Path, required=True)
    p.add_argument("--encoder", type=str, default="mert-real", choices=["mert-real", "mert", "clap", "panns", "vggish"])
    p.add_argument("--genre_classifier", type=str, default="clap-zero-shot", choices=["hash", "clap-zero-shot"])
    p.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8, 0.9])
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--output_json", type=Path, default=Path("artifacts/alpha_sweep_weighted_fusion.json"))
    args = p.parse_args()

    df = pd.read_csv(args.metadata_csv)
    # Ensure stable ordering: FAISS search + metrics are aligned with row order.
    df["track_id"] = df["track_id"].astype(str)

    track_ids = df["track_id"].astype(str).tolist()
    audio_paths = df["audio_path"].astype(str).tolist()

    tag_sets = [_parse_tag_set(x) for x in df["genre_tags"].fillna("").astype(str).tolist()]
    total_relevant = _compute_total_relevant(tag_sets)

    genre_labels = sorted({t for s in tag_sets for t in s})

    encoder = build_encoder(args.encoder)
    classifier = build_genre_classifier(classifier_name=args.genre_classifier, genre_labels=genre_labels)

    audio_emb = encoder.encode(audio_paths).astype(np.float32)
    genre_probs = classifier.predict_proba(audio_paths).astype(np.float32)

    # Weighted fusion in this project:
    # - normalize audio/genre vectors
    # - PCA projections to shared dim
    # - merged = alpha*a_proj + (1-alpha)*g_proj
    # - final L2 normalize
    a = l2_normalize(audio_emb)
    g = l2_normalize(genre_probs)
    target_dim = min(a.shape[1], g.shape[1], 256)
    a_proj = PCA(n_components=target_dim, random_state=42).fit_transform(a)
    g_proj = PCA(n_components=target_dim, random_state=42).fit_transform(g)

    metrics_by_alpha: dict[str, dict[str, float]] = {}
    n = len(track_ids)

    for alpha in args.alphas:
        merged = (alpha * a_proj + (1.0 - alpha) * g_proj).astype(np.float32)
        vectors = l2_normalize(merged).astype(np.float32)

        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        _, indices = index.search(vectors, args.top_k + 1)

        precisions_5 = []
        precisions_10 = []
        recalls_5 = []
        recalls_10 = []
        mrrs = []
        genre_consistency = []

        for i in range(n):
            query_tags = tag_sets[i]
            rec_candidate_indices = [j for j in indices[i].tolist() if j != i][: args.top_k]
            rec_relevance: list[int] = []
            overlap_scores: list[float] = []

            for j in rec_candidate_indices:
                cand_tags = tag_sets[j]
                rel = 1 if query_tags.intersection(cand_tags) else 0
                rec_relevance.append(rel)
                if query_tags:
                    overlap_scores.append(len(query_tags.intersection(cand_tags)) / len(query_tags))
                else:
                    overlap_scores.append(0.0)

            precisions_5.append(_precision_at(rec_relevance, 5))
            precisions_10.append(_precision_at(rec_relevance, 10))
            recalls_5.append(_recall_at(rec_relevance, int(total_relevant[i]), 5))
            recalls_10.append(_recall_at(rec_relevance, int(total_relevant[i]), 10))
            mrrs.append(_mrr(rec_relevance))
            genre_consistency.append(float(np.mean(overlap_scores)) if overlap_scores else 0.0)

        metrics_by_alpha[str(alpha)] = {
            "Precision@5": float(np.mean(precisions_5)),
            "Precision@10": float(np.mean(precisions_10)),
            "Recall@5": float(np.mean(recalls_5)),
            "Recall@10": float(np.mean(recalls_10)),
            "MRR": float(np.mean(mrrs)),
            "GenreConsistency": float(np.mean(genre_consistency)),
        }

        print(f"[alpha={alpha:.2f}] Precision@10={metrics_by_alpha[str(alpha)]['Precision@10']:.5f} Recall@10={metrics_by_alpha[str(alpha)]['Recall@10']:.5f}")

    payload = {
        "metadata_csv": str(args.metadata_csv.resolve()),
        "encoder": args.encoder,
        "genre_classifier": args.genre_classifier,
        "alphas": list(map(float, args.alphas)),
        "top_k": args.top_k,
        "metrics_by_alpha": metrics_by_alpha,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()


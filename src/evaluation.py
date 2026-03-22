from __future__ import annotations

import numpy as np
import pandas as pd


def _to_tag_set(tag_str: str) -> set[str]:
    if not isinstance(tag_str, str) or not tag_str.strip():
        return set()
    return {t.strip() for t in tag_str.split(";") if t.strip()}


def relevance_by_genre_overlap(query_tags: set[str], candidate_tags: set[str]) -> int:
    return int(len(query_tags.intersection(candidate_tags)) > 0)


def precision_at_k(relevance: list[int], k: int) -> float:
    rel = relevance[:k]
    return float(sum(rel) / max(k, 1))


def recall_at_k(relevance: list[int], total_relevant: int, k: int) -> float:
    rel = sum(relevance[:k])
    return float(rel / max(total_relevant, 1))


def reciprocal_rank(relevance: list[int]) -> float:
    for idx, rel in enumerate(relevance, start=1):
        if rel:
            return 1.0 / idx
    return 0.0


def evaluate_recommendations(
    recommendations: dict[str, list[str]],
    metadata_df: pd.DataFrame,
    k_values: tuple[int, ...] = (5, 10),
) -> dict[str, float]:
    tags_map = {
        str(row.track_id): _to_tag_set(row.genre_tags)
        for row in metadata_df[["track_id", "genre_tags"]].itertuples(index=False)
    }

    metrics_acc = {f"Precision@{k}": [] for k in k_values}
    metrics_acc.update({f"Recall@{k}": [] for k in k_values})
    metrics_acc["MRR"] = []
    metrics_acc["GenreConsistency"] = []

    for query_id, rec_ids in recommendations.items():
        query_tags = tags_map.get(str(query_id), set())
        rec_relevance = []
        overlap_scores = []
        for rec_id in rec_ids:
            candidate_tags = tags_map.get(str(rec_id), set())
            rec_relevance.append(relevance_by_genre_overlap(query_tags, candidate_tags))
            if query_tags:
                overlap_scores.append(len(query_tags.intersection(candidate_tags)) / len(query_tags))
            else:
                overlap_scores.append(0.0)

        total_relevant = sum(
            relevance_by_genre_overlap(query_tags, tags)
            for tid, tags in tags_map.items()
            if tid != str(query_id)
        )

        for k in k_values:
            metrics_acc[f"Precision@{k}"].append(precision_at_k(rec_relevance, k))
            metrics_acc[f"Recall@{k}"].append(recall_at_k(rec_relevance, total_relevant, k))

        metrics_acc["MRR"].append(reciprocal_rank(rec_relevance))
        metrics_acc["GenreConsistency"].append(float(np.mean(overlap_scores)) if overlap_scores else 0.0)

    return {metric: float(np.mean(values)) for metric, values in metrics_acc.items()}

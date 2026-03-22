from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .evaluation import evaluate_recommendations
from sklearn.decomposition import PCA

from .fusion import audio_only, concat_fusion, genre_only, weighted_fusion
from .models.audio_encoders import build_encoder
from .models.genre_classifier import build_genre_classifier
from .retrieval import CosineRetriever


@dataclass(frozen=True)
class PipelineResult:
    strategy: str
    encoder: str
    genre_classifier: str
    metrics: dict[str, float]


def _build_unified_vectors(
    strategy: str,
    audio_emb,
    genre_probs,
    *,
    weighted_pcas: tuple[PCA, PCA] | None = None,
    weighted_alpha: float = 0.9,
):
    if strategy == "concat":
        return concat_fusion(audio_emb, genre_probs)
    if strategy == "weighted":
        if weighted_pcas is not None:
            return weighted_fusion(
                audio_emb,
                genre_probs,
                alpha=weighted_alpha,
                pca_audio=weighted_pcas[0],
                pca_genre=weighted_pcas[1],
            )
        return weighted_fusion(audio_emb, genre_probs, alpha=weighted_alpha)
    if strategy == "audio-only":
        return audio_only(audio_emb)
    if strategy == "genre-only":
        return genre_only(genre_probs)
    raise ValueError(f"Unknown strategy: {strategy}")


def compute_track_vectors(
    metadata_df: pd.DataFrame,
    encoder_name: str,
    strategy: str,
    genre_classifier_name: str = "hash",
    genre_labels: list[str] | None = None,
    return_genre_probs: bool = False,
    weighted_pcas: tuple[PCA, PCA] | None = None,
    weighted_alpha: float = 0.9,
) -> (
    tuple[np.ndarray, list[str], str]
    | tuple[np.ndarray, list[str], str, np.ndarray]
):
    """
    Build unified embedding matrix [n_tracks, dim] and parallel track_id list.
    Used by run_experiment and offline FAISS indexing.

    If ``return_genre_probs`` is True, also returns genre soft-label matrix
    ``[n_tracks, n_labels]`` (same order as ``genre_labels``).
    """
    audio_paths = metadata_df["audio_path"].astype(str).tolist()
    track_ids = metadata_df["track_id"].astype(str).tolist()

    encoder = build_encoder(encoder_name)
    if genre_labels is None:
        genre_labels = sorted(
            {
                tag.strip()
                for tags in metadata_df["genre_tags"].fillna("").astype(str).tolist()
                for tag in tags.split(";")
                if tag.strip()
            }
        )

    classifier = build_genre_classifier(
        classifier_name=genre_classifier_name, genre_labels=genre_labels
    )

    audio_emb = encoder.encode(audio_paths)
    genre_probs = classifier.predict_proba(audio_paths)
    vectors = _build_unified_vectors(
        strategy=strategy,
        audio_emb=audio_emb,
        genre_probs=genre_probs,
        weighted_pcas=weighted_pcas,
        weighted_alpha=weighted_alpha,
    )
    base = (vectors.astype(np.float32), track_ids, classifier.name)
    if return_genre_probs:
        return base + (genre_probs.astype(np.float32),)
    return base


def run_experiment(
    metadata_df: pd.DataFrame,
    encoder_name: str,
    strategy: str,
    genre_classifier_name: str = "hash",
    top_k: int = 10,
) -> PipelineResult:
    vectors, track_ids, clf_name = compute_track_vectors(
        metadata_df=metadata_df,
        encoder_name=encoder_name,
        strategy=strategy,
        genre_classifier_name=genre_classifier_name,
    )

    retriever = CosineRetriever()
    retriever.fit(vectors)

    recommendations: dict[str, list[str]] = {}
    for i, tid in enumerate(track_ids):
        idxs, _ = retriever.query(vectors[i], top_k + 1)
        # +1 because the first hit is usually the same track.
        rec_ids = [track_ids[j] for j in idxs if track_ids[j] != tid][:top_k]
        recommendations[tid] = rec_ids

    metrics = evaluate_recommendations(recommendations=recommendations, metadata_df=metadata_df, k_values=(5, 10))
    return PipelineResult(
        strategy=strategy,
        encoder=encoder_name,
        genre_classifier=clf_name,
        metrics=metrics,
    )

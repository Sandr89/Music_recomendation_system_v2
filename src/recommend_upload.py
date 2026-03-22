"""
Recommend tracks from a FAISS index for an arbitrary uploaded audio file.

Used by ``scripts/recommend_from_audio.py`` and the Gradio localhost UI.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd

from .fusion import load_weighted_pca_bundle
from .pipeline import compute_track_vectors


@dataclass(frozen=True)
class QueryAnalysis:
    """Signals shown in the UI after processing the user's track."""

    encoder_name: str
    genre_classifier_name: str
    fusion_strategy: str
    embedding_dim: int
    top_genres: list[tuple[str, float]]


@dataclass(frozen=True)
class RecommendedTrack:
    rank: int
    track_id: str
    audio_path: Path
    score: float
    genre_tags: str


@dataclass(frozen=True)
class RecommendationResult:
    query_analysis: QueryAnalysis
    recommendations: list[RecommendedTrack]
    warnings: list[str]


def _resolve_project_root(project_root: Path | None) -> Path:
    if project_root is not None:
        return project_root.resolve()
    return Path(__file__).resolve().parents[1]


def load_index_meta(index_dir: Path) -> dict[str, Any]:
    meta_path = index_dir / "index_meta.json"
    return json.loads(meta_path.read_text(encoding="utf-8"))


def resolve_metadata_csv(meta: dict[str, Any], project_root: Path, override: Path | None) -> Path:
    if override is not None:
        p = Path(override)
        return (project_root / p).resolve() if not p.is_absolute() else p.resolve()
    p = Path(str(meta["metadata_csv"]))
    if p.exists():
        return p.resolve()
    fallback = project_root / "data" / "mtg_subset_downloaded.csv"
    if fallback.exists():
        return fallback.resolve()
    raise FileNotFoundError(
        f"metadata_csv from index meta not found: {p}. "
        f"Pass metadata_csv explicitly or place data at {fallback}."
    )


def resolve_track_audio_path(raw: str, project_root: Path) -> Path:
    """Resolve CSV ``audio_path`` to an existing file when possible."""
    p = Path(raw)
    if p.is_file():
        return p.resolve()
    cand = (project_root / p).resolve()
    if cand.is_file():
        return cand
    # Same stem, other extension (Jamendo often .mp3 / .m4a)
    if cand.parent.exists():
        for ext in (".mp3", ".m4a", ".webm", ".ogg", ".opus", ".wav", ".flac"):
            alt = cand.with_suffix(ext)
            if alt.is_file():
                return alt.resolve()
    return cand


def _top_genres(
    genre_labels: list[str], probs: np.ndarray, max_items: int = 8, min_prob: float = 0.02
) -> list[tuple[str, float]]:
    order = np.argsort(-probs)
    out: list[tuple[str, float]] = []
    for i in order[: max_items * 2]:
        p = float(probs[int(i)])
        if p < min_prob and out:
            break
        out.append((genre_labels[int(i)], p))
        if len(out) >= max_items:
            break
    return out


def recommend_for_uploaded_audio(
    audio_path: str | Path,
    index_dir: str | Path,
    *,
    metadata_csv: Path | None = None,
    project_root: Path | None = None,
    top_k: int = 5,
    query_track_id: str = "__user_upload__",
) -> RecommendationResult:
    """
    Encode ``audio_path`` with the same encoder/classifier/fusion as ``index_dir``,
    search FAISS, return top-K dataset tracks with similarity scores.
    """
    project_root = _resolve_project_root(project_root)
    index_dir = Path(index_dir).resolve()
    audio_path = Path(audio_path).resolve()

    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    meta = load_index_meta(index_dir)
    genre_labels: list[str] = [str(x) for x in meta.get("genre_labels", [])]
    track_ids: list[str] = [str(t) for t in meta["track_ids"]]

    meta_csv = resolve_metadata_csv(meta, project_root, metadata_csv)
    df = pd.read_csv(meta_csv)
    id_to_row = {str(r["track_id"]): r for _, r in df.iterrows()}

    index = faiss.read_index(str(index_dir / "index.faiss"))

    query_df = pd.DataFrame(
        [
            {
                "track_id": str(query_track_id),
                "audio_path": str(audio_path),
                "genre_tags": "",
            }
        ]
    )

    weighted_pcas = None
    weighted_alpha = float(meta.get("weighted_alpha", 0.9))
    if str(meta["strategy"]) == "weighted":
        bundle = load_weighted_pca_bundle(index_dir)
        if bundle is None:
            raise FileNotFoundError(
                f"Для strategy=weighted потрібен файл {index_dir / 'weighted_fusion_pca.joblib'} "
                "(PCA, навчені на всьому корпусі при збірці індексу). "
                "Перезбери індекс: python scripts/build_faiss_indices.py --metadata_csv ... --strategies weighted ..."
            )
        pca_a, pca_g, weighted_alpha = bundle
        weighted_pcas = (pca_a, pca_g)

    out = compute_track_vectors(
        metadata_df=query_df,
        encoder_name=meta["encoder"],
        strategy=meta["strategy"],
        genre_classifier_name=meta["genre_classifier"],
        genre_labels=genre_labels,
        return_genre_probs=True,
        weighted_pcas=weighted_pcas,
        weighted_alpha=weighted_alpha,
    )
    vectors, _, clf_name, genre_probs = out
    vectors = vectors.astype("float32")
    gprow = genre_probs[0]

    search_k = min(top_k + 4, len(track_ids))
    scores, indices = index.search(vectors, search_k)

    warnings: list[str] = []
    recommendations: list[RecommendedTrack] = []
    rank = 0
    for j, sc in zip(indices[0], scores[0]):
        cand_tid = track_ids[int(j)]
        if cand_tid == str(query_track_id):
            continue
        row = id_to_row.get(cand_tid)
        if row is None:
            warnings.append(f"track_id={cand_tid} не знайдено в metadata CSV ({meta_csv})")
            raw_path = ""
            genre_tags = ""
        else:
            raw_path = str(row["audio_path"])
            genre_tags = str(row.get("genre_tags", "") or "") if "genre_tags" in row.index else ""

        resolved = resolve_track_audio_path(raw_path, project_root) if raw_path else Path()
        if raw_path and not resolved.is_file():
            warnings.append(f"Файл не знайдено для track_id={cand_tid}: {raw_path}")

        rank += 1
        recommendations.append(
            RecommendedTrack(
                rank=rank,
                track_id=cand_tid,
                audio_path=resolved,
                score=float(sc),
                genre_tags=genre_tags,
            )
        )
        if len(recommendations) >= top_k:
            break

    analysis = QueryAnalysis(
        encoder_name=str(meta["encoder"]),
        genre_classifier_name=str(clf_name),
        fusion_strategy=str(meta["strategy"]),
        embedding_dim=int(vectors.shape[1]),
        top_genres=_top_genres(genre_labels, gprow),
    )

    return RecommendationResult(
        query_analysis=analysis,
        recommendations=recommendations,
        warnings=warnings,
    )

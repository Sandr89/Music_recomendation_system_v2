from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

WEIGHTED_PCA_FILENAME = "weighted_fusion_pca.joblib"


def l2_normalize(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / denom


def weighted_target_dim(audio_emb: np.ndarray, genre_probs: np.ndarray) -> int:
    """Shared projection dimension for weighted fusion (must match saved PCA models)."""
    a = audio_emb.astype(np.float32)
    g = genre_probs.astype(np.float32)
    return int(min(a.shape[1], g.shape[1], 256))


def fit_weighted_pca_models(audio_emb: np.ndarray, genre_probs: np.ndarray) -> tuple[PCA, PCA]:
    """
    Fit PCA projectors on a **training batch** (needs n >= 2).
    Save with :func:`save_weighted_pca_bundle` next to ``index.faiss``.
    """
    a = l2_normalize(audio_emb.astype(np.float32))
    g = l2_normalize(genre_probs.astype(np.float32))
    if a.shape[0] < 2:
        raise ValueError("fit_weighted_pca_models requires at least 2 tracks.")
    target_dim = weighted_target_dim(audio_emb, genre_probs)
    pca_a = PCA(n_components=target_dim, random_state=42).fit(a)
    pca_g = PCA(n_components=target_dim, random_state=42).fit(g)
    return pca_a, pca_g


def weighted_fusion(
    audio_emb: np.ndarray,
    genre_probs: np.ndarray,
    alpha: float = 0.8,
    *,
    pca_audio: PCA | None = None,
    pca_genre: PCA | None = None,
) -> np.ndarray:
    """
    Weighted mix of PCA-projected audio and genre rows.

    - **Training / batch (n >= 2)**: omit ``pca_*`` to fit PCA on this batch (index build).
    - **Query (n == 1)**: pass PCA models fitted on the training corpus (from
      :func:`load_weighted_pca_bundle`), otherwise sklearn cannot fit PCA.
    """
    a = l2_normalize(audio_emb.astype(np.float32))
    g = l2_normalize(genre_probs.astype(np.float32))
    target_dim = weighted_target_dim(audio_emb, genre_probs)

    if pca_audio is not None and pca_genre is not None:
        a_proj = pca_audio.transform(a)
        g_proj = pca_genre.transform(g)
    elif a.shape[0] >= 2:
        pca_a = PCA(n_components=target_dim, random_state=42).fit(a)
        pca_g = PCA(n_components=target_dim, random_state=42).fit(g)
        a_proj = pca_a.transform(a)
        g_proj = pca_g.transform(g)
    else:
        raise ValueError(
            "weighted_fusion with a single row requires pretrained PCA models "
            f"(see {WEIGHTED_PCA_FILENAME} next to the FAISS index). "
            "Rebuild the weighted index with a current build script."
        )
    merged = alpha * a_proj + (1.0 - alpha) * g_proj
    return l2_normalize(merged.astype(np.float32))


def save_weighted_pca_bundle(
    index_dir: Path,
    pca_audio: PCA,
    pca_genre: PCA,
    weighted_alpha: float,
) -> Path:
    import joblib

    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    out = index_dir / WEIGHTED_PCA_FILENAME
    joblib.dump(
        {
            "pca_audio": pca_audio,
            "pca_genre": pca_genre,
            "weighted_alpha": float(weighted_alpha),
        },
        out,
    )
    return out


def load_weighted_pca_bundle(index_dir: Path | str) -> tuple[PCA, PCA, float] | None:
    """Return ``(pca_audio, pca_genre, weighted_alpha)`` if the bundle exists."""
    import joblib

    path = Path(index_dir) / WEIGHTED_PCA_FILENAME
    if not path.is_file():
        return None
    blob = joblib.load(path)
    return blob["pca_audio"], blob["pca_genre"], float(blob.get("weighted_alpha", 0.9))


def concat_fusion(audio_emb: np.ndarray, genre_probs: np.ndarray) -> np.ndarray:
    merged = np.concatenate([audio_emb, genre_probs], axis=1)
    return l2_normalize(merged.astype(np.float32))


def audio_only(audio_emb: np.ndarray) -> np.ndarray:
    return l2_normalize(audio_emb.astype(np.float32))


def genre_only(genre_probs: np.ndarray) -> np.ndarray:
    return l2_normalize(genre_probs.astype(np.float32))

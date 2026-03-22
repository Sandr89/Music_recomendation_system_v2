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

from src.fusion import fit_weighted_pca_models, save_weighted_pca_bundle, weighted_fusion
from src.models.audio_encoders import build_encoder
from src.models.genre_classifier import build_genre_classifier
from src.pipeline import compute_track_vectors


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build FAISS index from metadata CSV (stage 2 offline).")
    p.add_argument("--metadata_csv", type=Path, required=True, help="e.g. data/mtg_subset_downloaded.csv")
    p.add_argument("--encoder", type=str, default="mert-real")
    p.add_argument("--genre_classifier", type=str, default="hash", choices=["hash", "clap-zero-shot"])
    p.add_argument("--strategy", type=str, default="concat", choices=["concat", "weighted", "audio-only", "genre-only"])
    p.add_argument(
        "--weighted_alpha",
        type=float,
        default=0.9,
        help="Alpha for weighted fusion (audio weight). Used when strategy=weighted.",
    )
    p.add_argument("--sample_size", type=int, default=0, help="Optional row limit for faster index build.")
    p.add_argument("--output_dir", type=Path, default=Path("artifacts/faiss"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.metadata_csv)
    if args.sample_size and args.sample_size > 0:
        df = df.head(args.sample_size).copy()

    genre_labels = sorted(
        {
            tag.strip()
            for tags in df["genre_tags"].fillna("").astype(str).tolist()
            for tag in tags.split(";")
            if tag.strip()
        }
    )
    if args.strategy == "weighted":
        encoder = build_encoder(args.encoder)
        classifier = build_genre_classifier(classifier_name=args.genre_classifier, genre_labels=genre_labels)
        audio_emb = encoder.encode(df["audio_path"].astype(str).tolist())
        genre_probs = classifier.predict_proba(df["audio_path"].astype(str).tolist())
        pca_a, pca_g = fit_weighted_pca_models(audio_emb, genre_probs)
        vectors = weighted_fusion(
            audio_emb,
            genre_probs,
            alpha=args.weighted_alpha,
            pca_audio=pca_a,
            pca_genre=pca_g,
        )
        track_ids = df["track_id"].astype(str).tolist()
        clf_name = classifier.name
    else:
        vectors, track_ids, clf_name = compute_track_vectors(
            metadata_df=df,
            encoder_name=args.encoder,
            strategy=args.strategy,
            genre_classifier_name=args.genre_classifier,
            genre_labels=genre_labels,
        )
    # Vectors are L2-normalized in fusion; use inner product = cosine similarity
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.output_dir / "index.faiss"
    meta_path = args.output_dir / "index_meta.json"
    np.save(args.output_dir / "vectors.npy", vectors)

    faiss.write_index(index, str(index_path))
    meta = {
        "n_vectors": int(vectors.shape[0]),
        "dim": int(dim),
        "encoder": args.encoder,
        "genre_classifier": clf_name,
        "strategy": args.strategy,
        "track_ids": track_ids,
        "genre_labels": genre_labels,
        "metadata_csv": str(args.metadata_csv.resolve()),
    }
    if args.strategy == "weighted":
        meta["weighted_alpha"] = float(args.weighted_alpha)
        save_weighted_pca_bundle(args.output_dir, pca_a, pca_g, args.weighted_alpha)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {index_path} ({vectors.shape[0]} x {dim}), meta -> {meta_path}")


if __name__ == "__main__":
    main()

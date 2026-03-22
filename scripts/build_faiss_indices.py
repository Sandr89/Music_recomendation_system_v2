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

from src.fusion import (
    audio_only,
    concat_fusion,
    fit_weighted_pca_models,
    genre_only,
    save_weighted_pca_bundle,
    weighted_fusion,
)
from src.models.audio_encoders import build_encoder
from src.models.genre_classifier import build_genre_classifier


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build FAISS indices for multiple fusion strategies.")
    p.add_argument("--metadata_csv", type=Path, required=True)
    p.add_argument(
        "--strategies",
        type=str,
        nargs="+",
        default=["audio-only", "genre-only", "concat", "weighted"],
        choices=["concat", "weighted", "audio-only", "genre-only"],
    )
    p.add_argument("--encoder", type=str, default="mert-real")
    p.add_argument("--genre_classifier", type=str, default="clap-zero-shot", choices=["hash", "clap-zero-shot"])
    p.add_argument(
        "--weighted_alpha",
        type=float,
        default=0.9,
        help="Alpha for weighted fusion (audio weight). Used when strategy=weighted.",
    )
    p.add_argument("--sample_size", type=int, default=0, help="Optional row limit for faster experiments.")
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

    audio_paths = df["audio_path"].astype(str).tolist()
    track_ids = df["track_id"].astype(str).tolist()

    encoder = build_encoder(args.encoder)
    classifier = build_genre_classifier(classifier_name=args.genre_classifier, genre_labels=genre_labels)

    audio_emb = encoder.encode(audio_paths)
    genre_probs = classifier.predict_proba(audio_paths)

    for strat in args.strategies:
        if strat == "audio-only":
            vectors = audio_only(audio_emb)
        elif strat == "genre-only":
            vectors = genre_only(genre_probs)
        elif strat == "concat":
            vectors = concat_fusion(audio_emb, genre_probs)
        elif strat == "weighted":
            pca_a, pca_g = fit_weighted_pca_models(audio_emb, genre_probs)
            vectors = weighted_fusion(
                audio_emb,
                genre_probs,
                alpha=args.weighted_alpha,
                pca_audio=pca_a,
                pca_genre=pca_g,
            )
        else:
            raise ValueError(f"Unknown strategy: {strat}")

        vectors = vectors.astype(np.float32)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        strat_dir = args.output_dir / strat
        strat_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(strat_dir / "index.faiss"))
        np.save(strat_dir / "vectors.npy", vectors)

        meta = {
            "n_vectors": int(vectors.shape[0]),
            "dim": int(vectors.shape[1]),
            "encoder": args.encoder,
            "genre_classifier": classifier.name,
            "strategy": strat,
            "genre_labels": genre_labels,
            "track_ids": track_ids,
            "metadata_csv": str(args.metadata_csv.resolve()),
        }
        if strat == "weighted":
            meta["weighted_alpha"] = float(args.weighted_alpha)
            save_weighted_pca_bundle(strat_dir, pca_a, pca_g, args.weighted_alpha)
        (strat_dir / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[{strat}] wrote index for {vectors.shape[0]} tracks")


if __name__ == "__main__":
    main()


# Music similarity recommender (prototype)

Research prototype for content-based music similarity: given a query track, retrieve nearest neighbors from a local catalog using fused audio and genre representations. Intended for offline experiments and local demos, not production deployment.

## Overview

Audio is encoded into embeddings; genre-like soft scores are produced with a zero-shot text–audio model. Embeddings are combined via configurable fusion (`concat`, `weighted`, or audio-only / genre-only), indexed with **FAISS** (inner product on L2-normalized vectors), and queried for top‑K neighbors. Evaluation uses tag-based metrics and optional embedding-similarity statistics.

## Components

| Piece | Role |
|--------|------|
| **MERT** (`mert-real`) | Audio embeddings from waveforms |
| **CLAP (zero-shot)** | Soft genre scores from text prompts vs. audio |
| **Fusion** | `concat`, `weighted`, `audio-only`, `genre-only` |
| **FAISS** | Offline similarity search |
| **Gradio** | Web UI: upload audio, show top‑K matches with playback |

Default dataset workflow targets **MTG-Jamendo** metadata and audio prepared via included scripts. CSV layout and data preparation are summarized in [`data/README.md`](data/README.md).

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Unix: source .venv/bin/activate
pip install -r requirements.txt
```

Loading in the pipeline uses **librosa** for MP3 and similar formats (avoids a separate TorchCodec dependency with recent TorchAudio builds).

## Example commands

Metrics run (requires a metadata CSV with `track_id`, `audio_path`, `genre_tags`):

```bash
python scripts/run_prototype.py --metadata_csv data/mtg_subset_downloaded.csv --encoder mert-real --genre_classifier clap-zero-shot --strategy weighted --top_k 10
```

Build FAISS indices for several fusion strategies:

```bash
python scripts/build_faiss_indices.py --metadata_csv data/mtg_subset_downloaded.csv --encoder mert-real --genre_classifier clap-zero-shot --output_dir artifacts/faiss_final --strategies audio-only genre-only concat weighted
```

The **`weighted`** strategy writes `weighted_fusion_pca.joblib` next to the index; it is required for single-file queries (Gradio and `recommend_from_audio.py`) so projections match the training corpus.

Local web demo:

```bash
python scripts/gradio_app.py --index_dir artifacts/faiss_final/weighted --server_port 7860
```

Additional entry points under `scripts/` include `benchmark_encoders.py`, `benchmark_genre_classifiers.py`, `evaluate_faiss_index.py`, `query_faiss.py`, and `recommend_from_audio.py`.

## Repository layout

```
src/       # Pipeline, fusion, models, evaluation
scripts/   # CLI: data prep, indexing, Gradio, benchmarks
data/      # Local datasets (see data/README.md; large files gitignored)
```

Large artifacts (audio, FAISS files, generated metrics) are excluded via `.gitignore` and must be produced after cloning.

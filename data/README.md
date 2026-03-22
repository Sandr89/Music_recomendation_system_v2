# Data directory

Content here is **local** and mostly **not** tracked in Git (see root `.gitignore`). Typical layout after running the bootstrap scripts:

- `mtg_metadata/` — official MTG-Jamendo TSV exports
- `mtg_subset_10k.csv`, `mtg_subset_downloaded.csv` — subset manifests
- `audio/` — downloaded audio files

The repository includes **`sample_metadata.csv`** as a minimal schema example (`track_id`, `audio_path`, `genre_tags`).

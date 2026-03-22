from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SubsetBuildConfig:
    subset_size: int
    random_seed: int
    min_samples_per_tag: int


def _explode_tags(df: pd.DataFrame, tags_col: str) -> pd.DataFrame:
    tmp = df.copy()
    tmp[tags_col] = tmp[tags_col].fillna("").apply(
        lambda x: [t.strip() for t in str(x).split(";") if t.strip()]
    )
    return tmp.explode(tags_col)


def build_stratified_subset(
    metadata_df: pd.DataFrame,
    cfg: SubsetBuildConfig,
    tags_col: str = "genre_tags",
) -> pd.DataFrame:
    """
    Build a diverse ~10k subset using multi-label genre tags.

    Expected metadata columns:
    - track_id
    - audio_path
    - genre_tags (semicolon-separated)
    """
    required_cols = {"track_id", "audio_path", tags_col}
    missing = required_cols.difference(metadata_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    exploded = _explode_tags(metadata_df, tags_col)
    counts = exploded[tags_col].value_counts()
    valid_tags = set(counts[counts >= cfg.min_samples_per_tag].index.tolist())
    filtered = exploded[exploded[tags_col].isin(valid_tags)].copy()

    # Round-robin sampling across tags to keep diversity.
    selected_ids: set[str] = set()
    grouped = {
        tag: grp.sample(frac=1.0, random_state=cfg.random_seed)
        for tag, grp in filtered.groupby(tags_col)
    }

    progress = True
    while len(selected_ids) < cfg.subset_size and progress:
        progress = False
        for tag in sorted(grouped.keys()):
            grp = grouped[tag]
            candidates = grp[~grp["track_id"].isin(selected_ids)]
            if candidates.empty:
                continue
            selected_ids.add(str(candidates.iloc[0]["track_id"]))
            grouped[tag] = grp.iloc[1:]
            progress = True
            if len(selected_ids) >= cfg.subset_size:
                break

    subset = metadata_df[metadata_df["track_id"].astype(str).isin(selected_ids)].copy()
    subset = subset.sample(frac=1.0, random_state=cfg.random_seed).reset_index(drop=True)
    return subset

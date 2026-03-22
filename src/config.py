from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    project_root: Path
    data_dir: Path
    metadata_csv: Path
    subset_csv: Path
    artifacts_dir: Path


@dataclass(frozen=True)
class ExperimentConfig:
    subset_size: int = 10_000
    random_seed: int = 42
    min_samples_per_tag: int = 20
    top_k_values: tuple[int, ...] = (5, 10)
    genre_threshold: float = 0.2


def default_paths(project_root: Path) -> Paths:
    data_dir = project_root / "data"
    artifacts_dir = project_root / "artifacts"
    return Paths(
        project_root=project_root,
        data_dir=data_dir,
        metadata_csv=data_dir / "mtg_metadata.csv",
        subset_csv=data_dir / "mtg_subset_10k.csv",
        artifacts_dir=artifacts_dir,
    )

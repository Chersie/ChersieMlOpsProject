from __future__ import annotations

import subprocess
from pathlib import Path

from datasets import load_dataset, load_from_disk
from omegaconf import DictConfig

from imdb_classifier.utils.paths import ensure_dir


def try_dvc_pull(target: str | None = None) -> bool:
    """
    Attempt to pull data from DVC.

    Returns:
        True if DVC pull succeeded, False otherwise.
    """
    cmd = ["dvc", "pull"]
    if target:
        cmd.append(str(target))
    result = subprocess.run(cmd, capture_output=True, check=False)
    return result.returncode == 0


def download_data(cfg: DictConfig) -> Path:
    """
    Ensures the IMDB dataset exists on disk and returns the dataset directory path.

    Strategy:
    - If configured to use DVC, attempt `dvc pull` first (so train/infer can work in CI/check).
    - If dataset is still missing, download from Hugging Face and `save_to_disk()`.
    """
    dataset_dir = Path(cfg.data.dataset_dir)
    if dataset_dir.exists():
        return dataset_dir

    # Attempt DVC pull if configured
    if bool(cfg.data.get("use_dvc", False)):
        pulled = try_dvc_pull(cfg.data.get("dvc_pull_target"))
        if pulled and dataset_dir.exists():
            return dataset_dir

    # Fallback to Hugging Face download
    ensure_dir(dataset_dir.parent)
    dataset = load_dataset(cfg.data.dataset_name, cache_dir=str(cfg.data.cache_dir))
    dataset.save_to_disk(str(dataset_dir))
    return dataset_dir


def load_dataset_from_cfg(cfg: DictConfig):
    dataset_dir = download_data(cfg)
    return load_from_disk(str(dataset_dir))

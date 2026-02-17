from __future__ import annotations

from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from imdb_classifier.utils.paths import project_root


def compose_config(overrides: list[str] | None = None) -> DictConfig:
    GlobalHydra.instance().clear()
    config_dir = str(project_root() / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg: DictConfig = compose(config_name="config", overrides=overrides or [])
    return cfg


def normalize_overrides(overrides: Any | None) -> list[str]:
    if overrides is None:
        return []
    if isinstance(overrides, list):
        return [str(item) for item in overrides]
    if isinstance(overrides, str):
        stripped = overrides.strip()
        if not stripped:
            return []
        # Allow passing "a=b,c=d" or "a=b c=d"
        if "," in stripped and " " not in stripped:
            return [part.strip() for part in stripped.split(",") if part.strip()]
        return [part for part in stripped.split() if part]
    return [str(overrides)]


def resolve_config_paths(cfg: DictConfig) -> DictConfig:
    """
    Resolve relative paths in config to absolute paths.

    Uses Hydra's runtime.cwd if available, otherwise project root.
    """
    hydra_cfg = HydraConfig.get()
    runtime_cwd = Path(hydra_cfg.runtime.cwd)

    def _resolve_path(value: Any) -> Any:
        if isinstance(value, str) and ("/" in value or "\\" in value):
            # Check if it's a path-like string (contains slashes)
            # Only resolve if it's a relative path
            if not Path(value).is_absolute():
                resolved = (runtime_cwd / value).resolve()
                return str(resolved)
        elif isinstance(value, dict):
            return {k: _resolve_path(v) for k, v in value.items()}
        elif isinstance(value, (list, tuple)):
            return type(value)(_resolve_path(item) for item in value)
        return value

    # Create a copy and resolve paths
    resolved_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    # Recursively resolve paths in the config
    for key, value in resolved_cfg.items():
        resolved_cfg[key] = _resolve_path(value)

    return resolved_cfg

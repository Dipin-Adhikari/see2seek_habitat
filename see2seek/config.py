"""YAML configuration loader and merger for See2Seek."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional, Union

from omegaconf import DictConfig, OmegaConf

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_yaml(path: Union[str, Path]) -> DictConfig:
    """Load a single YAML file into an OmegaConf DictConfig."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    cfg = OmegaConf.load(path)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"Expected mapping YAML in {path}, got {type(cfg).__name__}")
    return cfg


def load_config(
    model_cfg_path: Optional[Union[str, Path]] = None,
    task_cfg_path: Optional[Union[str, Path]] = None,
    ppo_cfg_path: Optional[Union[str, Path]] = None,
    profile_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Iterable[str]] = None,
    data_root: Optional[Union[str, Path]] = None,
) -> DictConfig:
    """Load and merge model, task, and ppo YAML configs with optional profile and overrides.

    Returns a DictConfig with top-level keys: ``model``, ``task``, ``ppo``.
    """
    model_path = Path(model_cfg_path) if model_cfg_path else DEFAULT_CONFIG_DIR / "model.yaml"
    task_path = Path(task_cfg_path) if task_cfg_path else DEFAULT_CONFIG_DIR / "task.yaml"
    ppo_path = Path(ppo_cfg_path) if ppo_cfg_path else DEFAULT_CONFIG_DIR / "ppo.yaml"

    merged = OmegaConf.create(
        {
            "model": load_yaml(model_path),
            "task": load_yaml(task_path),
            "ppo": load_yaml(ppo_path),
        }
    )

    if profile_path is not None:
        profile_cfg = load_yaml(profile_path)
        merged = OmegaConf.merge(merged, profile_cfg)

    env_data_root = os.environ.get("SEE2SEEK_DATA_ROOT")
    if data_root is not None:
        merged.task.data_root = str(data_root)
    elif env_data_root:
        merged.task.data_root = env_data_root

    if overrides:
        dot_cfg = OmegaConf.from_dotlist(list(overrides))
        merged = OmegaConf.merge(merged, dot_cfg)

    return merged


def resolve_data_path(task_cfg: DictConfig, relative_or_abs: Union[str, Path]) -> Path:
    """Resolve a dataset path relative to ``task_cfg.data_root`` (or repo root if relative)."""
    p = Path(relative_or_abs)
    if p.is_absolute():
        return p
    root = Path(task_cfg.data_root)
    if not root.is_absolute():
        repo_root = Path(__file__).resolve().parent.parent
        root = repo_root / root
    return (root / p).resolve()

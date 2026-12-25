"""Simulator-free scene discovery and dataset availability checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from omegaconf import DictConfig

from see2seek.config import resolve_data_path


@dataclass(frozen=True)
class DatasetStatus:
    """Availability report for a configured navigation dataset."""

    name: str
    scenes_dir: Path
    scene_files: List[Path]
    train_episodes_path: Path
    val_episodes_path: Path
    has_scenes: bool
    has_train_episodes: bool
    has_val_episodes: bool

    def missing_summary(self) -> List[str]:
        missing: List[str] = []
        if not self.has_scenes:
            missing.append(f"{self.name} scene files (.glb) under {self.scenes_dir}")
        if not self.has_train_episodes:
            missing.append(f"{self.name} train episodes at {self.train_episodes_path}")
        if not self.has_val_episodes:
            missing.append(f"{self.name} val episodes at {self.val_episodes_path}")
        return missing


def discover_scenes(task_cfg: DictConfig, dataset_name: str) -> List[Path]:
    """Find sorted .glb scene files for a dataset declared in ``task_cfg.datasets``."""
    if dataset_name not in task_cfg.datasets:
        raise KeyError(
            f"Unknown dataset '{dataset_name}'. Available: {list(task_cfg.datasets.keys())}"
        )
    ds_cfg = task_cfg.datasets[dataset_name]
    scenes_dir = resolve_data_path(task_cfg, ds_cfg.scenes_dir)
    if not scenes_dir.exists():
        return []

    scenes = sorted(
        p for p in scenes_dir.rglob("*.glb") if not p.name.endswith(".semantic.glb")
    )
    return scenes


def check_dataset_availability(task_cfg: DictConfig, dataset_name: str) -> DatasetStatus:
    """Inspect disk availability of scenes and episode JSON files for a dataset."""
    if dataset_name not in task_cfg.datasets:
        raise KeyError(
            f"Unknown dataset '{dataset_name}'. Available: {list(task_cfg.datasets.keys())}"
        )
    ds_cfg = task_cfg.datasets[dataset_name]
    scenes_dir = resolve_data_path(task_cfg, ds_cfg.scenes_dir)
    train_path = resolve_data_path(task_cfg, ds_cfg.train_episodes)
    val_path = resolve_data_path(task_cfg, ds_cfg.val_episodes)
    scenes = discover_scenes(task_cfg, dataset_name)
    return DatasetStatus(
        name=dataset_name,
        scenes_dir=scenes_dir,
        scene_files=scenes,
        train_episodes_path=train_path,
        val_episodes_path=val_path,
        has_scenes=len(scenes) > 0,
        has_train_episodes=train_path.is_file(),
        has_val_episodes=val_path.is_file(),
    )


def find_first_scene(task_cfg: DictConfig, dataset_name: str) -> Optional[Path]:
    """Return the first discovered .glb scene path for ``dataset_name``, or None."""
    scenes = discover_scenes(task_cfg, dataset_name)
    return scenes[0] if scenes else None

"""Train/val scene splitting and multi-dataset worker assignment (simulator-free)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from omegaconf import DictConfig

from see2seek.config import resolve_data_path
from see2seek.data.episodes import check_dataset_availability, discover_scenes


@dataclass(frozen=True)
class WorkerEnvSpec:
    """Configuration assigned to one vectorized environment worker."""

    rank: int
    dataset_name: str
    split: str
    seed: int
    episodes_path: Optional[Path] = None
    scenes_dir: Optional[Path] = None
    scene_path: Optional[Path] = None
    scene_paths: Optional[List[Path]] = None
    content_scenes: Optional[List[str]] = None


def split_scene_files(
    scene_files: Sequence[Path],
    split: str,
    val_fraction: float = 0.2,
) -> List[Path]:
    """Return disjoint ``train`` or ``val`` scene lists.

    Priority:
    1. If scenes reside under explicit ``train/`` or ``val/`` directory segments
       (standard HM3D v0.2 / Gibson layout), filter by that segment.
    2. Otherwise (e.g., HM3D ``example/`` scenes), split deterministically by sorted order
       ensuring both ``train`` and ``val`` are non-empty when >= 2 scenes exist.
    """
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got '{split}'")
    scenes = sorted(scene_files)
    if not scenes:
        return []

    explicit = [p for p in scenes if split in p.parts]
    other = "val" if split == "train" else "train"
    other_explicit = [p for p in scenes if other in p.parts]
    if explicit and other_explicit:
        return explicit

    if len(scenes) == 1:
        return scenes

    n_val = max(1, int(round(len(scenes) * val_fraction)))
    n_val = min(n_val, len(scenes) - 1)
    if split == "val":
        return scenes[-n_val:]
    return scenes[:-n_val]


def build_worker_specs(
    task_cfg: DictConfig,
    num_envs: int,
    split: str = "train",
    datasets: Optional[Sequence[str]] = None,
    seed: Optional[int] = None,
    require_all_datasets: bool = False,
) -> TupleSpecs:
    """Assign ``num_envs`` workers across available datasets (HM3D + Gibson) for ``split``.

    Returns ``(worker_specs, warnings_list)``.
    """
    base_seed = int(seed if seed is not None else task_cfg.seed)
    requested = list(datasets) if datasets else list(task_cfg.datasets.keys())

    available_sources: List[Dict] = []
    warnings: List[str] = []

    for ds_name in requested:
        status = check_dataset_availability(task_cfg, ds_name)
        ep_path = status.train_episodes_path if split == "train" else status.val_episodes_path

        if ep_path.is_file() and status.has_scenes:
            available_sources.append(
                {
                    "dataset_name": ds_name,
                    "mode": "episodes",
                    "episodes_path": ep_path,
                    "scenes_dir": status.scenes_dir,
                }
            )
        elif status.has_scenes:
            split_scenes = split_scene_files(status.scene_files, split=split)
            if split_scenes:
                available_sources.append(
                    {
                        "dataset_name": ds_name,
                        "mode": "raw_scenes",
                        "scenes": split_scenes,
                        "scenes_dir": status.scenes_dir,
                    }
                )
                warnings.append(
                    f"[{ds_name}/{split}] Episode file {ep_path} not found; "
                    f"using on-the-fly episode sampling on {len(split_scenes)} scene(s)."
                )
        else:
            msg = (
                f"[{ds_name}/{split}] Missing scenes under {status.scenes_dir} "
                f"(and episodes at {ep_path})."
            )
            if require_all_datasets:
                raise FileNotFoundError(msg)
            warnings.append(msg)

    if not available_sources:
        raise FileNotFoundError(
            f"No datasets available for split='{split}' from requested={requested}. "
            f"Details: {' | '.join(warnings)}"
        )

    specs: List[WorkerEnvSpec] = []
    # Count how many workers each available source gets so we can shard raw scenes evenly.
    source_worker_counts: Dict[int, int] = {i: 0 for i in range(len(available_sources))}
    for rank in range(num_envs):
        source_worker_counts[rank % len(available_sources)] += 1
    source_worker_seen: Dict[int, int] = {i: 0 for i in range(len(available_sources))}

    for rank in range(num_envs):
        src_idx = rank % len(available_sources)
        src = available_sources[src_idx]
        ds_name = src["dataset_name"]
        k = source_worker_seen[src_idx]
        n_src_workers = source_worker_counts[src_idx]
        source_worker_seen[src_idx] += 1

        if src["mode"] == "episodes":
            specs.append(
                WorkerEnvSpec(
                    rank=rank,
                    dataset_name=ds_name,
                    split=split,
                    seed=base_seed + rank * 1009,
                    episodes_path=src["episodes_path"],
                    scenes_dir=src["scenes_dir"],
                )
            )
        else:
            scenes: List[Path] = src["scenes"]
            # Shard all scenes across workers assigned to this dataset so all scenes are visited
            shard = scenes[k::n_src_workers]
            if not shard:
                shard = [scenes[k % len(scenes)]]
            specs.append(
                WorkerEnvSpec(
                    rank=rank,
                    dataset_name=ds_name,
                    split=split,
                    seed=base_seed + rank * 1009,
                    scene_path=shard[0],
                    scene_paths=shard,
                    scenes_dir=src["scenes_dir"],
                )
            )

    return specs, warnings


# Type alias declared after class definition for Python 3.9 compatibility
TupleSpecs = tuple

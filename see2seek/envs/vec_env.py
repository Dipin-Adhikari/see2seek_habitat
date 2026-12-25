"""Vectorized Habitat ImageNav environment wrapper using habitat.VectorEnv."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from omegaconf import DictConfig, OmegaConf

import habitat
from habitat.core.vector_env import ThreadedVectorEnv, VectorEnv
from habitat.datasets.pointnav.pointnav_dataset import PointNavDatasetV1

from see2seek.data.splits import WorkerEnvSpec, build_worker_specs
from see2seek.envs.config_builder import build_habitat_config
from see2seek.envs.habitat_env import HabitatImageNavEnv


def _make_worker_env(
    task_cfg_yaml: str,
    spec: WorkerEnvSpec,
    shuffle: bool,
    cycle: bool,
    is_eval: bool = False,
) -> HabitatImageNavEnv:
    """Top-level picklable factory function for ``habitat.VectorEnv`` workers."""
    task_cfg = OmegaConf.create(task_cfg_yaml)
    return HabitatImageNavEnv(
        task_cfg=task_cfg,
        scene_path=spec.scene_path,
        scene_paths=spec.scene_paths,
        episodes_path=spec.episodes_path,
        scenes_dir=spec.scenes_dir,
        content_scenes=spec.content_scenes,
        dataset_name=spec.dataset_name,
        split=spec.split,
        seed=spec.seed,
        shuffle=shuffle,
        cycle=cycle,
        is_eval=is_eval,
    )


def _shard_episode_scenes(
    task_cfg: DictConfig,
    specs: List[WorkerEnvSpec],
) -> List[WorkerEnvSpec]:
    """Shard content_scenes across workers sharing the same episode .json.gz file."""
    grouped: Dict[Tuple[str, str], List[int]] = {}
    for i, sp in enumerate(specs):
        if sp.episodes_path is not None:
            grouped.setdefault((sp.dataset_name, str(sp.episodes_path)), []).append(i)

    updated = list(specs)
    for (_, _), idxs in grouped.items():
        if len(idxs) <= 1:
            continue
        first = specs[idxs[0]]
        hab_cfg = build_habitat_config(
            task_cfg=task_cfg,
            episodes_path=first.episodes_path,
            scenes_dir=first.scenes_dir,
            split=first.split,
        )
        try:
            all_scenes = PointNavDatasetV1.get_scenes_to_load(hab_cfg.habitat.dataset)
        except Exception:
            all_scenes = []
        if len(all_scenes) >= len(idxs):
            for k, worker_idx in enumerate(idxs):
                shard = all_scenes[k :: len(idxs)]
                sp = specs[worker_idx]
                updated[worker_idx] = WorkerEnvSpec(
                    rank=sp.rank,
                    dataset_name=sp.dataset_name,
                    split=sp.split,
                    seed=sp.seed,
                    episodes_path=sp.episodes_path,
                    scenes_dir=sp.scenes_dir,
                    scene_path=sp.scene_path,
                    content_scenes=shard,
                )
    return updated


class VectorizedImageNavEnv:
    """Batched wrapper around Habitat's ``VectorEnv`` / ``ThreadedVectorEnv``.

    Supports mixing HM3D and Gibson scenes across workers with disjoint train/val splits.
    Returns stacked numpy arrays of shape ``(num_envs, H, W, 3)`` for ``rgb`` and ``goal_rgb``.
    """

    def __init__(
        self,
        task_cfg: DictConfig,
        num_envs: int,
        split: str = "train",
        datasets: Optional[Sequence[str]] = None,
        seed: Optional[int] = None,
        auto_reset_done: bool = True,
        use_threaded: Optional[bool] = None,
        shuffle: bool = True,
        cycle: bool = True,
        is_eval: bool = False,
        require_all_datasets: bool = False,
        multiprocessing_start_method: str = "forkserver",
    ) -> None:
        self.num_envs = int(num_envs)
        self.split = split
        self.task_cfg = task_cfg
        self.is_eval = bool(is_eval)

        specs, self.warnings = build_worker_specs(
            task_cfg=task_cfg,
            num_envs=self.num_envs,
            split=split,
            datasets=datasets,
            seed=seed,
            require_all_datasets=require_all_datasets,
        )
        self.worker_specs = _shard_episode_scenes(task_cfg, specs)

        task_cfg_yaml = OmegaConf.to_yaml(task_cfg)
        env_fn_args = tuple((task_cfg_yaml, sp, shuffle, cycle, self.is_eval) for sp in self.worker_specs)

        # Use ThreadedVectorEnv for 1 env (avoids extra process overhead on MX330 debug),
        # and multiprocess habitat.VectorEnv for num_envs > 1 unless explicitly overridden.
        threaded = (self.num_envs == 1) if use_threaded is None else bool(use_threaded)
        if threaded:
            self._vec_env = ThreadedVectorEnv(
                make_env_fn=_make_worker_env,
                env_fn_args=env_fn_args,
                auto_reset_done=auto_reset_done,
            )
        else:
            self._vec_env = VectorEnv(
                make_env_fn=_make_worker_env,
                env_fn_args=env_fn_args,
                auto_reset_done=auto_reset_done,
                multiprocessing_start_method=multiprocessing_start_method,
            )

    @staticmethod
    def _batch_obs(obs_list: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        rgb = np.stack([o["rgb"] for o in obs_list], axis=0)
        goal_rgb = np.stack([o["goal_rgb"] for o in obs_list], axis=0)
        return {"rgb": np.ascontiguousarray(rgb), "goal_rgb": np.ascontiguousarray(goal_rgb)}

    def reset(self) -> Dict[str, np.ndarray]:
        obs_list = self._vec_env.reset()
        return self._batch_obs(obs_list)

    def step(
        self, actions: Sequence[int]
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        outputs = self._vec_env.step([int(a) for a in actions])
        obs_list, rewards, dones, infos = zip(*outputs)
        return (
            self._batch_obs(list(obs_list)),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(dones, dtype=np.bool_),
            list(infos),
        )

    def set_max_steps(self, max_steps: int) -> None:
        """Broadcast curriculum max_steps to all Habitat workers."""
        self._vec_env.call(
            ["set_max_steps"] * self.num_envs,
            [{"max_steps": int(max_steps)}] * self.num_envs,
        )

    def set_exploration_bonus(self, bonus: float) -> None:
        """Broadcast decayed exploration bonus to all Habitat workers."""
        self._vec_env.call(
            ["set_exploration_bonus"] * self.num_envs,
            [{"bonus": float(bonus)}] * self.num_envs,
        )

    def set_far_dist(self, far_dist: float) -> None:
        """Broadcast curriculum max spawn distance to all Habitat workers."""
        self._vec_env.call(
            ["set_far_dist"] * self.num_envs,
            [{"far_dist": float(far_dist)}] * self.num_envs,
        )

    def close(self) -> None:
        self._vec_env.close()

    def __enter__(self) -> "VectorizedImageNavEnv":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

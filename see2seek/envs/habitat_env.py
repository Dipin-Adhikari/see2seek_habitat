"""Single-environment Habitat ImageNav wrapper (gym.Env compatible for habitat.VectorEnv)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import gym
from gym import spaces
import numpy as np
from omegaconf import DictConfig

import habitat
from habitat.config import read_write
from habitat.datasets.pointnav.pointnav_dataset import PointNavDatasetV1
from habitat.tasks.nav.nav import NavigationEpisode, NavigationGoal

from see2seek.envs.config_builder import build_habitat_config


def _sample_episodes_on_sim(
    sim: Any,
    scene_id: str,
    ep_gen_cfg: DictConfig,
    seed: int,
    far_dist_override: Optional[float] = None,
    num_episodes_override: Optional[int] = None,
) -> List[NavigationEpisode]:
    """Sample valid navigable start/goal episodes on a loaded Habitat simulator."""
    rng = np.random.RandomState(seed)
    near_dist = float(ep_gen_cfg.near_dist)
    far_dist = float(far_dist_override) if far_dist_override is not None else float(ep_gen_cfg.far_dist)
    far_dist = max(far_dist, near_dist + 0.5)
    ratio_thresh = float(ep_gen_cfg.geodesic_to_euclid_ratio)
    island_limit = float(ep_gen_cfg.island_radius_limit)
    num_episodes = (
        int(num_episodes_override)
        if num_episodes_override is not None
        else int(ep_gen_cfg.num_episodes_per_scene)
    )
    max_attempts = int(ep_gen_cfg.max_sampling_attempts)

    episodes: List[NavigationEpisode] = []
    attempts = 0

    while len(episodes) < num_episodes and attempts < max_attempts:
        attempts += 1
        start_pos = np.asarray(sim.sample_navigable_point(), dtype=np.float32)
        goal_pos = np.asarray(sim.sample_navigable_point(), dtype=np.float32)

        if abs(float(start_pos[1]) - float(goal_pos[1])) > 0.5:
            continue
        euclid_dist = float(np.linalg.norm(goal_pos - start_pos))
        if euclid_dist < 1e-4:
            continue

        geo_dist = float(sim.geodesic_distance(start_pos, [goal_pos]))
        if not np.isfinite(geo_dist):
            continue
        if not (near_dist <= geo_dist <= far_dist):
            continue
        if hasattr(sim, "island_radius") and float(sim.island_radius(start_pos)) < island_limit:
            continue
        if (geo_dist / euclid_dist) < ratio_thresh and attempts < max_attempts // 2:
            continue

        yaw = float(rng.uniform(0.0, 2.0 * np.pi))
        start_rot = [0.0, float(np.sin(yaw / 2.0)), 0.0, float(np.cos(yaw / 2.0))]

        episodes.append(
            NavigationEpisode(
                episode_id=str(len(episodes)),
                scene_id=scene_id,
                start_position=start_pos.tolist(),
                start_rotation=start_rot,
                goals=[NavigationGoal(position=goal_pos.tolist())],
                info={"geodesic_distance": geo_dist},
            )
        )

    if not episodes:
        for idx in range(max(1, min(5, num_episodes))):
            for _ in range(max_attempts):
                start_pos = np.asarray(sim.sample_navigable_point(), dtype=np.float32)
                goal_pos = np.asarray(sim.sample_navigable_point(), dtype=np.float32)
                geo_dist = float(sim.geodesic_distance(start_pos, [goal_pos]))
                if np.isfinite(geo_dist) and geo_dist >= min(0.5, near_dist):
                    yaw = float(rng.uniform(0.0, 2.0 * np.pi))
                    start_rot = [0.0, float(np.sin(yaw / 2.0)), 0.0, float(np.cos(yaw / 2.0))]
                    episodes.append(
                        NavigationEpisode(
                            episode_id=str(idx),
                            scene_id=scene_id,
                            start_position=start_pos.tolist(),
                            start_rotation=start_rot,
                            goals=[NavigationGoal(position=goal_pos.tolist())],
                            info={"geodesic_distance": geo_dist},
                        )
                    )
                    break

    if not episodes:
        raise RuntimeError(
            f"Failed to sample any valid navigable episodes on scene: {scene_id}"
        )
    return episodes


class HabitatImageNavEnv(gym.Env):
    """RGB-only ImageNav gym.Env wrapper around ``habitat.Env``.

    Exposes only RGB observations and goal images (no pose, no GPS/compass).
    Action space is ``Discrete(4)`` matching ``task_cfg.task.actions``:
    ``0=move_forward, 1=turn_left, 2=turn_right, 3=stop``.

    Reward structure (configurable in ``configs/task.yaml``, no rotation penalty):
      - Stop:
          * success: ``success_reward`` (+ ``angle_success_reward`` if heading diff <= threshold)
          * failed stop: ``failed_stop_penalty`` (optionally distance-shaped)
      - Non-stop:
          * clipped geodesic delta: ``clip((d_{t-1} - d_t) * geodesic_reward_scale, -clip, +clip)``
          * ``slack_reward`` per step
          * angle-to-goal shaping when within ``success_distance``
          * ``collision_penalty`` on ``move_forward`` collision
          * ``exploration_bonus`` for visiting a new XZ grid cell
          * ``timeout_penalty`` if episode terminates due to reaching effective max steps
    """

    def __init__(
        self,
        task_cfg: DictConfig,
        scene_path: Optional[Union[str, Path]] = None,
        scene_paths: Optional[List[Union[str, Path]]] = None,
        episodes_path: Optional[Union[str, Path]] = None,
        scenes_dir: Optional[Union[str, Path]] = None,
        content_scenes: Optional[List[str]] = None,
        dataset_name: str = "unknown",
        split: str = "train",
        seed: Optional[int] = None,
        shuffle: bool = True,
        cycle: bool = True,
        is_eval: bool = False,
    ) -> None:
        super().__init__()
        resolved_scene_list: List[str] = []
        if scene_paths:
            resolved_scene_list = [str(Path(p).resolve()) for p in scene_paths]
        elif scene_path is not None:
            resolved_scene_list = [str(Path(scene_path).resolve())]

        if not resolved_scene_list and episodes_path is None:
            raise ValueError("Provide `scene_path`, `scene_paths`, or `episodes_path`.")

        self.task_cfg = task_cfg
        self.dataset_name = dataset_name
        self.is_eval = bool(is_eval)
        self.action_names: List[str] = list(task_cfg.task.actions)
        self.num_actions: int = len(self.action_names)
        self._seed = int(seed if seed is not None else task_cfg.seed)
        self._shuffle = bool(shuffle)
        self._scene_paths: List[str] = resolved_scene_list
        self._scene_rng = np.random.RandomState(self._seed)
        if self._shuffle and len(self._scene_paths) > 1:
            order = self._scene_rng.permutation(len(self._scene_paths))
            self._scene_paths = [self._scene_paths[int(i)] for i in order]
        self._scene_idx: int = 0
        self._scene_cycle_count: int = 0
        self._episodes_run_in_scene: int = 0

        # Reward shaping hyperparameters (all from configs/task.yaml)
        rew_cfg = task_cfg.task.reward
        self._success_distance = float(task_cfg.task.success_distance)
        self._success_reward = float(rew_cfg.success_reward)
        self._angle_success_reward = float(rew_cfg.angle_success_reward)
        self._angle_success_threshold = float(rew_cfg.angle_success_threshold)
        self._failed_stop_penalty = float(rew_cfg.failed_stop_penalty)
        self._shaped_stop = bool(rew_cfg.shaped_stop)
        self._shaped_stop_norm_dist = float(rew_cfg.shaped_stop_norm_dist)
        self._timeout_penalty = float(rew_cfg.timeout_penalty)
        self._slack_reward = float(rew_cfg.slack_reward)
        self._geodesic_reward_scale = float(rew_cfg.geodesic_reward_scale)
        self._geodesic_reward_clip = float(rew_cfg.geodesic_reward_clip)
        self._angle_reward_scale = float(rew_cfg.angle_reward_scale)
        self._collision_penalty = float(rew_cfg.collision_penalty)
        self._exploration_bonus = float(rew_cfg.exploration_bonus)
        self._cell_size = float(rew_cfg.exploration_cell_size)

        # Effective max episode steps & far_dist (curriculum-controlled during training, full range in eval)
        curr_cfg = task_cfg.task.curriculum
        if not self.is_eval and bool(curr_cfg.enabled):
            self._effective_max_steps = int(curr_cfg.start_max_steps)
        else:
            self._effective_max_steps = int(task_cfg.task.max_episode_steps)

        if not self.is_eval and bool(curr_cfg.get("far_dist_enabled", False)):
            self._effective_far_dist = float(curr_cfg.start_far_dist)
        else:
            self._effective_far_dist = float(task_cfg.episode_generation.far_dist)
        self._episodes_per_scene: int = (
            int(
                task_cfg.episode_generation.get(
                    "eval_num_episodes_per_scene",
                    task_cfg.episode_generation.num_episodes_per_scene,
                )
            )
            if self.is_eval
            else int(task_cfg.episode_generation.num_episodes_per_scene)
        )
        self._sampled_far_dist: float = self._effective_far_dist
        self._far_dist_resample_delta: float = float(curr_cfg.get("far_dist_resample_delta", 0.5))
        self._needs_episode_resample: bool = False
        self._resample_counter: int = 0
        self._using_generated_episodes: bool = episodes_path is None

        h = int(task_cfg.simulator.rgb_height)
        w = int(task_cfg.simulator.rgb_width)
        self.observation_space = spaces.Dict(
            {
                "rgb": spaces.Box(low=0, high=255, shape=(h, w, 3), dtype=np.uint8),
                "goal_rgb": spaces.Box(low=0, high=255, shape=(h, w, 3), dtype=np.uint8),
            }
        )
        self.action_space = spaces.Discrete(self.num_actions)
        self.original_action_space = self.action_space

        first_scene = self._scene_paths[0] if self._scene_paths else None
        hab_cfg = build_habitat_config(
            task_cfg=task_cfg,
            scene_path=first_scene,
            episodes_path=episodes_path,
            scenes_dir=scenes_dir,
            content_scenes=content_scenes,
            split=split,
            seed=self._seed,
            shuffle=shuffle,
            cycle=cycle,
        )

        if episodes_path is not None:
            self._env = habitat.Env(config=hab_cfg)
        else:
            self._env = habitat.Env(config=hab_cfg, dataset=None)
            assert first_scene is not None
            generated = _sample_episodes_on_sim(
                sim=self._env.sim,
                scene_id=first_scene,
                ep_gen_cfg=task_cfg.episode_generation,
                seed=self._seed,
                far_dist_override=self._effective_far_dist,
                num_episodes_override=self._episodes_per_scene,
            )
            ds = PointNavDatasetV1()
            self._env._dataset = ds
            self._env.episodes = generated
            self._sampled_far_dist = self._effective_far_dist

        self._initial_geodesic_dist: float = 0.0
        self._prev_position: Optional[np.ndarray] = None
        self._agent_path_length: float = 0.0
        self._episode_steps: int = 0
        self._episode_return: float = 0.0
        self._episode_collisions: int = 0
        self._goal_heading: float = 0.0
        self._prev_angle_to_goal: float = 0.0
        self._visited_cells: Set[Tuple[int, int]] = set()

    @property
    def number_of_episodes(self) -> int:
        return int(len(self._env.episodes)) if self._env.episodes else 0

    @property
    def current_episode(self):
        return self._env.current_episode

    def set_max_steps(self, max_steps: int) -> None:
        """Update effective max_steps (called by trainer for curriculum scheduling)."""
        self._effective_max_steps = int(max_steps)

    def set_exploration_bonus(self, bonus: float) -> None:
        """Update intrinsic exploration bonus (called by trainer for linear decay)."""
        self._exploration_bonus = float(bonus)

    def set_far_dist(self, far_dist: float) -> None:
        """Update curriculum max spawn distance (applied immediately on next resample/scene load)."""
        if self.is_eval:
            return
        new_far = float(far_dist)
        self._effective_far_dist = new_far
        if self._using_generated_episodes and abs(new_far - self._sampled_far_dist) >= self._far_dist_resample_delta:
            self._needs_episode_resample = True

    @staticmethod
    def _angular_distance(angle_a: float, angle_b: float) -> float:
        """Minimum angular distance between two yaw angles in degrees [0, 180]."""
        diff = abs((angle_a % 360.0) - (angle_b % 360.0))
        return min(diff, 360.0 - diff)

    @staticmethod
    def _quat_to_yaw_deg(rot: Any) -> float:
        """Extract Y-axis yaw in degrees [0, 360) from a Habitat quaternion."""
        return float(np.degrees(2.0 * np.arctan2(float(rot.y), float(rot.w))) % 360.0)

    @staticmethod
    def _episode_goal_yaw_deg(episode: Any) -> float:
        """Match Habitat ImageGoalSensor's exact goal camera yaw (degrees [0, 360))."""
        seed = abs(hash(episode.episode_id)) % (2**32)
        rng = np.random.RandomState(seed)
        angle_rad = float(rng.uniform(0.0, 2.0 * np.pi))
        return float(np.degrees(angle_rad) % 360.0)

    def _pos_to_cell(self, pos: np.ndarray) -> Tuple[int, int]:
        """Discretize an (x, y, z) Habitat position into an XZ exploration grid cell."""
        cx = int(math.floor(float(pos[0]) / self._cell_size))
        cz = int(math.floor(float(pos[2]) / self._cell_size))
        return (cx, cz)

    @staticmethod
    def _format_obs(raw_obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        rgb = np.asarray(raw_obs["rgb"], dtype=np.uint8)
        goal_rgb = np.asarray(raw_obs["imagegoal"], dtype=np.uint8)
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        if goal_rgb.shape[-1] == 4:
            goal_rgb = goal_rgb[..., :3]
        return {"rgb": np.ascontiguousarray(rgb), "goal_rgb": np.ascontiguousarray(goal_rgb)}

    def _rotate_scene_if_needed(self) -> None:
        """When running from raw .glb shards (no .json.gz), cycle through all assigned scenes."""
        if len(self._scene_paths) <= 1:
            return
        if self._episodes_run_in_scene < len(self._env.episodes):
            return

        self._scene_idx = (self._scene_idx + 1) % len(self._scene_paths)
        if self._scene_idx == 0:
            self._scene_cycle_count += 1
            if self._shuffle:
                order = self._scene_rng.permutation(len(self._scene_paths))
                self._scene_paths = [self._scene_paths[int(i)] for i in order]

        next_scene = self._scene_paths[self._scene_idx]
        with read_write(self._env._config):
            self._env._config.simulator.scene = next_scene
        self._env.sim.reconfigure(self._env._config.simulator)

        ep_seed = self._seed + (self._scene_cycle_count * len(self._scene_paths) + self._scene_idx) * 31
        generated = _sample_episodes_on_sim(
            sim=self._env.sim,
            scene_id=next_scene,
            ep_gen_cfg=self.task_cfg.episode_generation,
            seed=ep_seed,
            far_dist_override=self._effective_far_dist,
            num_episodes_override=self._episodes_per_scene,
        )
        self._env.episodes = generated
        self._episodes_run_in_scene = 0
        self._sampled_far_dist = self._effective_far_dist
        self._needs_episode_resample = False

    def _resample_current_scene_if_needed(self) -> None:
        """Regenerate current scene episodes when far_dist curriculum advances past threshold."""
        if not (self._needs_episode_resample and self._using_generated_episodes and self._scene_paths):
            return
        cur_scene = self._scene_paths[self._scene_idx]
        self._resample_counter += 1
        ep_seed = self._seed + self._resample_counter * 1009 + self._scene_idx * 31
        generated = _sample_episodes_on_sim(
            sim=self._env.sim,
            scene_id=cur_scene,
            ep_gen_cfg=self.task_cfg.episode_generation,
            seed=ep_seed,
            far_dist_override=self._effective_far_dist,
            num_episodes_override=self._episodes_per_scene,
        )
        self._env.episodes = generated
        self._episodes_run_in_scene = 0
        self._sampled_far_dist = self._effective_far_dist
        self._needs_episode_resample = False

    def reset(self) -> Dict[str, np.ndarray]:
        self._rotate_scene_if_needed()
        self._resample_current_scene_if_needed()
        raw_obs = self._env.reset()
        self._episodes_run_in_scene += 1
        metrics = self._env.get_metrics()
        self._initial_geodesic_dist = float(metrics.get("distance_to_goal", 0.0))

        agent_state = self._env.sim.get_agent_state()
        start_pos = np.asarray(agent_state.position, dtype=np.float32).copy()
        self._prev_position = start_pos
        self._agent_path_length = 0.0
        self._episode_steps = 0
        self._episode_return = 0.0
        self._episode_collisions = 0

        # Goal camera yaw & initial angular distance
        self._goal_heading = self._episode_goal_yaw_deg(self._env.current_episode)
        agent_yaw = self._quat_to_yaw_deg(agent_state.rotation)
        self._prev_angle_to_goal = self._angular_distance(agent_yaw, self._goal_heading)

        # Intrinsic exploration visited XZ grid cells
        self._visited_cells = {self._pos_to_cell(start_pos)}
        return self._format_obs(raw_obs)

    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, Any]]:
        if isinstance(action, dict) and "action" in action:
            action = action["action"]
        action_int = int(action)
        if not (0 <= action_int < self.num_actions):
            raise ValueError(f"Action index {action_int} out of range [0, {self.num_actions - 1}]")
        action_name = self.action_names[action_int]

        raw_obs = self._env.step({"action": action_name})
        obs = self._format_obs(raw_obs)
        metrics = self._env.get_metrics()

        agent_state = self._env.sim.get_agent_state()
        cur_pos = np.asarray(agent_state.position, dtype=np.float32).copy()
        if self._prev_position is not None:
            self._agent_path_length += float(np.linalg.norm(cur_pos - self._prev_position))
        self._prev_position = cur_pos

        self._episode_steps += 1
        success = float(metrics.get("success", 0.0))
        spl = float(metrics.get("spl", 0.0))
        dist_to_goal = float(metrics.get("distance_to_goal", 0.0))
        agent_yaw = self._quat_to_yaw_deg(agent_state.rotation)

        timed_out = False
        if action_name == "stop":
            done = True
            if success > 0.0:
                reward = self._success_reward
                angle_diff = self._angular_distance(agent_yaw, self._goal_heading)
                if angle_diff <= self._angle_success_threshold:
                    reward += self._angle_success_reward
            elif self._shaped_stop:
                stop_dist = (
                    dist_to_goal
                    if np.isfinite(dist_to_goal)
                    else self._success_distance + self._shaped_stop_norm_dist
                )
                ratio = min(
                    max(stop_dist - self._success_distance, 0.0) / self._shaped_stop_norm_dist,
                    1.0,
                )
                reward = self._failed_stop_penalty * ratio
            else:
                reward = self._failed_stop_penalty
        else:
            dist_delta = float(metrics.get("distance_to_goal_reward", 0.0))
            if not np.isfinite(dist_delta):
                dist_delta = 0.0
            raw_shaping = float(
                np.clip(
                    dist_delta * self._geodesic_reward_scale,
                    -self._geodesic_reward_clip,
                    self._geodesic_reward_clip,
                )
            )
            reward = raw_shaping + self._slack_reward

            # Angle-to-goal shaping: active only within success_distance (1m)
            if np.isfinite(dist_to_goal) and dist_to_goal <= self._success_distance:
                curr_angle = self._angular_distance(agent_yaw, self._goal_heading)
                angle_delta = (self._prev_angle_to_goal - curr_angle) / 180.0
                reward += angle_delta * self._angle_reward_scale
                self._prev_angle_to_goal = curr_angle

            # Collision penalty on forward move (rotation penalty intentionally removed)
            if action_name == "move_forward" and bool(
                getattr(self._env.sim, "previous_step_collided", False)
            ):
                reward += self._collision_penalty
                self._episode_collisions += 1

            # Intrinsic exploration bonus for visiting new XZ grid cells
            if self._exploration_bonus > 0.0:
                cell = self._pos_to_cell(cur_pos)
                if cell not in self._visited_cells:
                    self._visited_cells.add(cell)
                    reward += self._exploration_bonus

            timed_out = (self._episode_steps >= self._effective_max_steps) or bool(
                self._env.episode_over
            )
            done = timed_out
            if timed_out:
                reward += self._timeout_penalty

        self._episode_return += reward

        info: Dict[str, Any] = {
            "dataset": self.dataset_name,
            "success": success,
            "spl": spl,
            "distance_to_goal": dist_to_goal,
            "initial_geodesic_distance": self._initial_geodesic_dist,
            "agent_path_length": self._agent_path_length,
            "episode_steps": self._episode_steps,
            "episode_return": self._episode_return,
            "collisions": self._episode_collisions,
            "timed_out": timed_out,
            "stop_called": bool(getattr(self._env.task, "is_stop_called", False)),
            "episode_id": str(self._env.current_episode.episode_id),
            "scene_id": str(self._env.current_episode.scene_id),
        }
        return obs, float(reward), done, info

    def close(self) -> None:
        self._env.close()

    def __enter__(self) -> "HabitatImageNavEnv":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

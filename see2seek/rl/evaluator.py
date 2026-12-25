"""Evaluation loop for held-out val splits with Habitat vs independent SPL cross-check."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from omegaconf import DictConfig

from see2seek.data.episodes import check_dataset_availability
from see2seek.envs.vec_env import VectorizedImageNavEnv
from see2seek.models.policy import FrozenBackbones, ImageNavPolicy, build_action_mask
from see2seek.rl.metrics import EpisodeMetricsAggregator


@torch.no_grad()
def evaluate_dataset(
    policy: ImageNavPolicy,
    backbones: FrozenBackbones,
    cfg: DictConfig,
    dataset_name: str,
    num_episodes: int,
    device: torch.device,
    deterministic: bool = True,
    num_eval_envs: int = 1,
    split: str = "val",
) -> Optional[Dict[str, float]]:
    """Evaluate ``policy`` on held-out ``split`` of ``dataset_name`` and cross-check SPL."""
    status = check_dataset_availability(cfg.task, dataset_name)
    if not status.has_scenes:
        return None

    policy.eval()
    backbones.eval()

    aggregator = EpisodeMetricsAggregator(
        success_distance=float(cfg.task.task.success_distance)
    )
    no_action_id = int(cfg.model.action_embedding.no_action_id)
    num_actions = int(cfg.model.policy_heads.num_actions)
    action_names = list(cfg.task.task.actions)
    stop_action_id = action_names.index("stop") if "stop" in action_names else num_actions - 1
    eval_min_steps = (
        int(cfg.task.task.get("min_steps_before_stop", 0))
        if bool(cfg.task.task.get("mask_stop_in_eval", False))
        else 0
    )

    with VectorizedImageNavEnv(
        task_cfg=cfg.task,
        num_envs=num_eval_envs,
        split=split,
        datasets=[dataset_name],
        seed=int(cfg.task.seed) + 7777,
        auto_reset_done=True,
        use_threaded=(num_eval_envs == 1),
        shuffle=False,
        cycle=True,
        is_eval=True,
    ) as vec_env:
        obs = vec_env.reset()
        hidden = policy.init_hidden(num_eval_envs, device)
        masks = torch.zeros(num_eval_envs, dtype=torch.float32, device=device)
        prev_actions = torch.full(
            (num_eval_envs,), no_action_id, dtype=torch.long, device=device
        )
        episode_steps = torch.zeros(num_eval_envs, dtype=torch.long, device=device)
        clip_goals = backbones.encode_goal(obs["goal_rgb"])

        while len(aggregator.records) < num_episodes:
            patches, cls_tok = backbones.encode_obs(obs["rgb"])
            action_masks = (
                build_action_mask(episode_steps, num_actions, stop_action_id, eval_min_steps)
                if eval_min_steps > 0
                else None
            )
            step_out = policy.act(
                patch_tokens=patches,
                cls_token=cls_tok,
                clip_goal=clip_goals,
                prev_actions=prev_actions,
                hidden_state=hidden,
                masks=masks,
                deterministic=deterministic,
                action_masks=action_masks,
            )

            actions_np = step_out.actions.cpu().numpy()
            next_obs, _, dones_np, infos = vec_env.step(actions_np)

            dones_t = torch.from_numpy(dones_np.astype(np.float32)).to(device)
            hidden = step_out.next_hidden
            masks = 1.0 - dones_t
            prev_actions = torch.where(
                dones_t > 0.5,
                torch.full_like(step_out.actions, no_action_id),
                step_out.actions,
            )
            episode_steps = torch.where(
                dones_t > 0.5,
                torch.zeros_like(episode_steps),
                episode_steps + 1,
            )

            done_indices = [i for i in range(num_eval_envs) if bool(dones_np[i])]
            if done_indices:
                for i in done_indices:
                    if len(aggregator.records) < num_episodes:
                        aggregator.add_from_info(infos[i])
                new_goals = backbones.encode_goal(next_obs["goal_rgb"][done_indices])
                clip_goals[done_indices] = new_goals

            obs = next_obs

    return aggregator.summarize()


def evaluate_all_datasets(
    policy: ImageNavPolicy,
    backbones: FrozenBackbones,
    cfg: DictConfig,
    device: torch.device,
    datasets: Optional[Sequence[str]] = None,
    num_episodes_per_dataset: Optional[int] = None,
    deterministic: Optional[bool] = None,
    num_eval_envs: int = 1,
    split: str = "val",
) -> Tuple[Dict[str, Dict[str, float]], Sequence[str]]:
    """Run held-out evaluation across all requested datasets, returning ``(results, missing)``."""
    ds_list = list(datasets) if datasets else list(cfg.task.datasets.keys())
    n_eps = int(
        num_episodes_per_dataset
        if num_episodes_per_dataset is not None
        else cfg.ppo.eval.num_episodes_per_dataset
    )
    det = bool(
        deterministic if deterministic is not None else cfg.ppo.eval.deterministic
    )

    results: Dict[str, Dict[str, float]] = {}
    missing = []
    for ds_name in ds_list:
        summary = evaluate_dataset(
            policy=policy,
            backbones=backbones,
            cfg=cfg,
            dataset_name=ds_name,
            num_episodes=n_eps,
            device=device,
            deterministic=det,
            num_eval_envs=num_eval_envs,
            split=split,
        )
        if summary is None:
            missing.append(ds_name)
        else:
            results[ds_name] = summary

    return results, missing

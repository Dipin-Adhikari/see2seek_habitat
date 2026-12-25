"""From-scratch Recurrent PPO with GAE for See2Seek ImageNav."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from omegaconf import DictConfig

from see2seek.models.policy import FrozenBackbones, ImageNavPolicy, build_action_mask
from see2seek.rl.buffer import RecurrentMinibatch, RolloutBuffer


@dataclass
class RolloutState:
    """Persistent across-rollout state for vectorized environments."""

    obs: Dict[str, np.ndarray]
    hidden: torch.Tensor
    masks: torch.Tensor
    prev_actions: torch.Tensor
    episode_steps: torch.Tensor
    cached_clip_goals: torch.Tensor
    completed_episodes: List[Dict[str, Any]] = field(default_factory=list)


class PPOTrainer:
    """Recurrent PPO + GAE trainer optimizing only trainable policy parameters.

    Frozen backbones (DINOv2 ViT-B/14 and CLIP ViT-B) always run under ``torch.no_grad()``
    in ``eval()`` mode.
    """

    def __init__(
        self,
        policy: ImageNavPolicy,
        backbones: FrozenBackbones,
        cfg: DictConfig,
        device: torch.device,
    ) -> None:
        self.policy = policy.to(device)
        self.backbones = backbones
        self.backbones.eval()
        self.cfg = cfg
        self.ppo_cfg = cfg.ppo.ppo
        self.device = device

        # Verify only trainable parameters are handed to optimizer
        trainable_params = [p for p in self.policy.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError("No trainable parameters found in ImageNavPolicy")

        self.base_lr = float(self.ppo_cfg.lr)
        self.lr_schedule = str(self.ppo_cfg.lr_schedule)
        self.lr_end_factor = float(self.ppo_cfg.get("lr_end_factor", 0.0))
        self.optimizer = torch.optim.Adam(
            trainable_params,
            lr=self.base_lr,
            eps=float(self.ppo_cfg.adam_eps),
        )

        self.use_amp = bool(self.ppo_cfg.use_amp) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.gamma = float(self.ppo_cfg.gamma)
        self.gae_lambda = float(self.ppo_cfg.gae_lambda)
        self.clip_param = float(self.ppo_cfg.clip_param)
        self.ppo_epochs = int(self.ppo_cfg.ppo_epochs)
        self.num_mini_batches = int(self.ppo_cfg.num_mini_batches)
        self.seq_chunk_len = int(self.ppo_cfg.seq_chunk_len)
        self.max_grad_norm = float(self.ppo_cfg.max_grad_norm)
        self.value_loss_coef = float(self.ppo_cfg.value_loss_coef)
        self.entropy_coef = float(self.ppo_cfg.entropy_coef)
        self.use_clipped_value_loss = bool(self.ppo_cfg.use_clipped_value_loss)
        self.normalize_advantage = bool(self.ppo_cfg.normalize_advantage)
        self.no_action_id = int(cfg.model.action_embedding.no_action_id)
        self.num_actions = int(cfg.model.policy_heads.num_actions)

        # Action masking (mask Stop for the first min_steps_before_stop steps of each episode)
        action_names = list(cfg.task.task.actions)
        self.stop_action_id = action_names.index("stop") if "stop" in action_names else self.num_actions - 1
        self.min_steps_before_stop = int(cfg.task.task.get("min_steps_before_stop", 0))

        # Curriculum max_steps, far_dist & exploration bonus decay schedules
        curr_cfg = cfg.task.task.curriculum
        self.curriculum_enabled = bool(curr_cfg.enabled)
        self.curriculum_start_max_steps = int(curr_cfg.start_max_steps)
        self.curriculum_end_max_steps = int(curr_cfg.end_max_steps)
        self.curriculum_ramp_steps = int(curr_cfg.ramp_steps)

        self.far_dist_curriculum_enabled = bool(curr_cfg.get("far_dist_enabled", False))
        self.curriculum_start_far_dist = float(curr_cfg.get("start_far_dist", cfg.task.episode_generation.far_dist))
        self.curriculum_end_far_dist = float(curr_cfg.get("end_far_dist", cfg.task.episode_generation.far_dist))
        self.curriculum_far_dist_ramp_steps = int(curr_cfg.get("far_dist_ramp_steps", 3000000))

        rew_cfg = cfg.task.task.reward
        self.exploration_bonus_init = float(rew_cfg.exploration_bonus)
        self.exploration_bonus_floor = float(rew_cfg.exploration_bonus_floor)
        self.exploration_decay_steps = int(rew_cfg.exploration_decay_steps)

    def update_schedules(self, vec_env: Any, env_steps: int) -> Dict[str, float]:
        """Update curriculum max_steps, far_dist, and linearly decayed exploration bonus on all workers."""
        info: Dict[str, float] = {}

        if self.curriculum_enabled:
            frac = min(1.0, max(0.0, env_steps / float(max(1, self.curriculum_ramp_steps))))
            eff_max_steps = int(
                round(
                    self.curriculum_start_max_steps
                    + frac * (self.curriculum_end_max_steps - self.curriculum_start_max_steps)
                )
            )
            if hasattr(vec_env, "set_max_steps"):
                vec_env.set_max_steps(eff_max_steps)
            info["schedule/effective_max_steps"] = float(eff_max_steps)

        if self.far_dist_curriculum_enabled:
            frac = min(1.0, max(0.0, env_steps / float(max(1, self.curriculum_far_dist_ramp_steps))))
            eff_far_dist = (
                self.curriculum_start_far_dist
                + frac * (self.curriculum_end_far_dist - self.curriculum_start_far_dist)
            )
            if hasattr(vec_env, "set_far_dist"):
                vec_env.set_far_dist(eff_far_dist)
            info["schedule/effective_far_dist"] = float(eff_far_dist)

        if self.exploration_bonus_init > 0.0:
            frac = min(1.0, max(0.0, env_steps / float(max(1, self.exploration_decay_steps))))
            bonus = self.exploration_bonus_init + frac * (
                self.exploration_bonus_floor - self.exploration_bonus_init
            )
            if hasattr(vec_env, "set_exploration_bonus"):
                vec_env.set_exploration_bonus(bonus)
            info["schedule/exploration_bonus"] = float(bonus)

        return info

    def init_rollout_state(self, vec_env: Any) -> RolloutState:
        """Reset environments and initialize hidden state, masks, prev_actions, and CLIP goal cache."""
        obs = vec_env.reset()
        num_envs = obs["rgb"].shape[0]
        hidden = self.policy.init_hidden(num_envs, self.device)
        masks = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        prev_actions = torch.full(
            (num_envs,),
            self.no_action_id,
            dtype=torch.long,
            device=self.device,
        )
        episode_steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        with torch.no_grad():
            clip_goals = self.backbones.encode_goal(obs["goal_rgb"])
        return RolloutState(
            obs=obs,
            hidden=hidden,
            masks=masks,
            prev_actions=prev_actions,
            episode_steps=episode_steps,
            cached_clip_goals=clip_goals,
        )

    def _update_lr(self, progress_frac: float) -> float:
        if self.lr_schedule == "linear":
            p = min(1.0, max(0.0, float(progress_frac)))
            factor = 1.0 - p * (1.0 - self.lr_end_factor)
            lr = self.base_lr * factor
        elif self.lr_schedule == "constant":
            lr = self.base_lr
        else:
            raise ValueError(f"Unsupported lr_schedule: {self.lr_schedule}")
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr

    @torch.no_grad()
    def collect_rollout(
        self,
        vec_env: Any,
        buffer: RolloutBuffer,
        state: RolloutState,
    ) -> Dict[str, float]:
        """Collect ``buffer.num_steps`` transitions across ``vec_env`` and compute GAE."""
        self.policy.eval()
        self.backbones.eval()
        buffer.reset()
        state.completed_episodes.clear()

        num_envs = buffer.num_envs

        for _ in range(buffer.num_steps):
            rgb_np = state.obs["rgb"]
            goal_np = state.obs["goal_rgb"]

            patch_tokens, cls_tokens = self.backbones.encode_obs(rgb_np)
            clip_goals = state.cached_clip_goals
            action_masks = build_action_mask(
                episode_steps=state.episode_steps,
                num_actions=self.num_actions,
                stop_action_id=self.stop_action_id,
                min_steps_before_stop=self.min_steps_before_stop,
            )

            step_out = self.policy.act(
                patch_tokens=patch_tokens,
                cls_token=cls_tokens,
                clip_goal=clip_goals,
                prev_actions=state.prev_actions,
                hidden_state=state.hidden,
                masks=state.masks,
                deterministic=False,
                action_masks=action_masks,
            )

            actions_np = step_out.actions.cpu().numpy()
            next_obs, rewards_np, dones_np, infos = vec_env.step(actions_np)

            rewards_t = torch.from_numpy(rewards_np).to(self.device, dtype=torch.float32)
            dones_t = torch.from_numpy(dones_np.astype(np.float32)).to(self.device)

            buffer.add(
                prev_actions=state.prev_actions,
                actions=step_out.actions,
                log_probs=step_out.log_probs,
                values=step_out.values,
                rewards=rewards_t,
                masks=state.masks,
                dones=dones_t,
                hidden_state=state.hidden,
                action_masks=action_masks,
                patch_tokens=patch_tokens if buffer.storage_mode == "features" else None,
                cls_tokens=cls_tokens if buffer.storage_mode == "features" else None,
                clip_goals=clip_goals if buffer.storage_mode == "features" else None,
                rgb=rgb_np if buffer.storage_mode == "images" else None,
                goal_rgb=goal_np if buffer.storage_mode == "images" else None,
            )

            # Advance persistent recurrent state & episode step counter
            state.obs = next_obs
            state.hidden = step_out.next_hidden
            state.masks = 1.0 - dones_t
            state.prev_actions = torch.where(
                dones_t > 0.5,
                torch.full_like(step_out.actions, self.no_action_id),
                step_out.actions,
            )
            state.episode_steps = torch.where(
                dones_t > 0.5,
                torch.zeros_like(state.episode_steps),
                state.episode_steps + 1,
            )

            # Recompute CLIP goal embedding only for environments that just reset
            done_indices = [i for i in range(num_envs) if bool(dones_np[i])]
            if done_indices:
                for i in done_indices:
                    state.completed_episodes.append(infos[i])
                new_goals_np = next_obs["goal_rgb"][done_indices]
                new_clip_embs = self.backbones.encode_goal(new_goals_np)
                state.cached_clip_goals[done_indices] = new_clip_embs

        # Bootstrap value V(s_T) at the post-rollout observation
        last_patches, last_cls = self.backbones.encode_obs(state.obs["rgb"])
        last_values = self.policy.get_value(
            patch_tokens=last_patches,
            cls_token=last_cls,
            clip_goal=state.cached_clip_goals,
            prev_actions=state.prev_actions,
            hidden_state=state.hidden,
            masks=state.masks,
        )
        buffer.compute_returns_and_advantages(
            last_values=last_values,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )

        # Summarize completed episodes during this rollout
        n_ep = len(state.completed_episodes)
        stats: Dict[str, float] = {
            "rollout/episodes_completed": float(n_ep),
            "rollout/mean_step_reward": float(buffer.rewards.mean().item()),
        }
        if n_ep > 0:
            stats["rollout/success"] = float(
                np.mean([e["success"] for e in state.completed_episodes])
            )
            stats["rollout/spl"] = float(
                np.mean([e["spl"] for e in state.completed_episodes])
            )
            stats["rollout/episode_return"] = float(
                np.mean([e["episode_return"] for e in state.completed_episodes])
            )
            stats["rollout/episode_steps"] = float(
                np.mean([e["episode_steps"] for e in state.completed_episodes])
            )
        return stats

    def _extract_minibatch_features(
        self, mb: RecurrentMinibatch
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(patch_tokens, cls_tokens, clip_goals)`` for both Option A and Option B."""
        if mb.storage_mode == "features":
            assert (
                mb.patch_tokens is not None
                and mb.cls_tokens is not None
                and mb.clip_goals is not None
            )
            return mb.patch_tokens, mb.cls_tokens, mb.clip_goals

        # Option B: recompute frozen DINOv2 + CLIP features under torch.no_grad()
        assert mb.rgb is not None and mb.goal_rgb is not None
        T, B = mb.rgb.shape[:2]
        flat_rgb = rearrange(mb.rgb, "t b h w c -> (t b) h w c")
        flat_goal = rearrange(mb.goal_rgb, "t b h w c -> (t b) h w c")
        with torch.no_grad():
            patches, cls_tok = self.backbones.encode_obs(flat_rgb)
            goals = self.backbones.encode_goal(flat_goal)
        patches = rearrange(patches, "(t b) h w c -> t b h w c", t=T, b=B)
        cls_tok = rearrange(cls_tok, "(t b) c -> t b c", t=T, b=B)
        goals = rearrange(goals, "(t b) c -> t b c", t=T, b=B)
        return patches, cls_tok, goals

    def update(
        self,
        buffer: RolloutBuffer,
        update_idx: int,
        total_updates: int,
        progress_frac: Optional[float] = None,
    ) -> Dict[str, float]:
        """Run ``ppo_epochs`` of recurrent clipped PPO updates on ``buffer``."""
        self.policy.train()
        self.backbones.eval()
        if progress_frac is None:
            progress_frac = (update_idx / float(total_updates)) if total_updates > 0 else 0.0
        lr = self._update_lr(progress_frac)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_approx_kl = 0.0
        total_clip_frac = 0.0
        total_grad_norm = 0.0
        first_ratio_err: Optional[float] = None
        num_steps = 0

        for epoch in range(self.ppo_epochs):
            for mb_idx, mb in enumerate(
                buffer.iter_minibatches(
                    num_mini_batches=self.num_mini_batches,
                    seq_chunk_len=self.seq_chunk_len,
                    target_device=self.device,
                    normalize_advantage=self.normalize_advantage,
                    shuffle=True,
                )
            ):
                patches, cls_tok, goals = self._extract_minibatch_features(mb)

                self.optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(
                    device_type=self.device.type,
                    enabled=self.use_amp,
                ):
                    new_log_probs, entropy, new_values, _ = self.policy.evaluate_actions(
                        patch_tokens=patches,
                        cls_token=cls_tok,
                        clip_goal=goals,
                        prev_actions=mb.prev_actions,
                        actions=mb.actions,
                        hidden_state=mb.init_hidden,
                        masks=mb.masks,
                        action_masks=mb.action_masks,
                    )

                # Keep PPO ratio, surrogate, and value loss in fp32 for numerical stability
                log_ratio = (new_log_probs.float() - mb.old_log_probs.float()).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)

                if epoch == 0 and mb_idx == 0:
                    first_ratio_err = float((ratio - 1.0).abs().max().detach().item())

                adv = mb.advantages.float()
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                returns = mb.returns.float()
                old_values = mb.old_values.float()
                values_f = new_values.float()
                if self.use_clipped_value_loss:
                    val_clipped = old_values + torch.clamp(
                        values_f - old_values, -self.clip_param, self.clip_param
                    )
                    v_loss_unclipped = (values_f - returns).pow(2)
                    v_loss_clipped = (val_clipped - returns).pow(2)
                    value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    # Standard unclipped MSE matching RoboTHOR PPOTrainer (F.mse_loss)
                    value_loss = F.mse_loss(values_f, returns)

                entropy_mean = entropy.float().mean()
                loss = (
                    policy_loss
                    + self.value_loss_coef * value_loss
                    - self.entropy_coef * entropy_mean
                )

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                grad_norm = float(
                    nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm).item()
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    clip_frac = float(((ratio - 1.0).abs() > self.clip_param).float().mean().item())

                total_policy_loss += float(policy_loss.detach().item())
                total_value_loss += float(value_loss.detach().item())
                total_entropy += float(entropy_mean.detach().item())
                total_approx_kl += approx_kl
                total_clip_frac += clip_frac
                total_grad_norm += grad_norm
                num_steps += 1

        denom = max(1, num_steps)
        return {
            "train/lr": lr,
            "train/policy_loss": total_policy_loss / denom,
            "train/value_loss": total_value_loss / denom,
            "train/entropy": total_entropy / denom,
            "train/approx_kl": total_approx_kl / denom,
            "train/clip_fraction": total_clip_frac / denom,
            "train/grad_norm": total_grad_norm / denom,
            "train/first_ratio_err": float(first_ratio_err or 0.0),
        }

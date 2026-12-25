"""Configurable recurrent PPO rollout buffer (Option A: fp16 features, Option B: uint8 images)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional

import numpy as np
import torch
from omegaconf import DictConfig


@dataclass
class RecurrentMinibatch:
    """Contiguous sequence minibatch ``(T_chunk, B_mb, ...)`` for recurrent PPO."""

    storage_mode: str
    prev_actions: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    old_values: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    masks: torch.Tensor
    action_masks: torch.Tensor
    init_hidden: torch.Tensor
    # Option A ("features")
    patch_tokens: Optional[torch.Tensor] = None
    cls_tokens: Optional[torch.Tensor] = None
    clip_goals: Optional[torch.Tensor] = None
    # Option B ("images")
    rgb: Optional[torch.Tensor] = None
    goal_rgb: Optional[torch.Tensor] = None


class RolloutBuffer:
    """Recurrent rollout storage with GAE and configurable Option A / Option B observation storage.

    - ``storage_mode == "features"`` (Option A): stores DINOv2 patch tokens (16x16x768) + CLS (768)
      + CLIP goal embedding (512) in ``feature_dtype`` (default fp16).
    - ``storage_mode == "images"`` (Option B): stores raw ``uint8`` RGB frames and goal images
      (optionally deduplicated per episode via an episode goal table) and recomputes frozen features
      under ``torch.no_grad()`` during the PPO update.
    """

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        model_cfg: DictConfig,
        task_cfg: DictConfig,
        buffer_cfg: DictConfig,
    ) -> None:
        self.num_steps = int(num_steps)
        self.num_envs = int(num_envs)
        self.storage_mode = str(buffer_cfg.storage_mode)
        if self.storage_mode not in ("features", "images"):
            raise ValueError(
                f"buffer.storage_mode must be 'features' or 'images', got '{self.storage_mode}'"
            )

        self.device = torch.device(str(buffer_cfg.device))
        self.deduplicate_goals = bool(buffer_cfg.get("deduplicate_goals", True))

        feat_dtype_str = str(buffer_cfg.get("feature_dtype", "float16"))
        if feat_dtype_str == "float16":
            self.feature_dtype = torch.float16
        elif feat_dtype_str == "float32":
            self.feature_dtype = torch.float32
        else:
            raise ValueError(f"Unsupported feature_dtype: {feat_dtype_str}")

        self.grid_size = int(model_cfg.dinov2.grid_size)
        self.dino_dim = int(model_cfg.dinov2.embed_dim)
        self.clip_dim = int(model_cfg.clip.embed_dim)
        self.num_layers = int(model_cfg.gru.num_layers)
        self.hidden_size = int(model_cfg.gru.hidden_size)
        self.num_actions = int(model_cfg.policy_heads.num_actions)
        self.img_h = int(task_cfg.simulator.rgb_height)
        self.img_w = int(task_cfg.simulator.rgb_width)

        T, N = self.num_steps, self.num_envs
        pin = self.device.type == "cpu" and torch.cuda.is_available()

        def _alloc(shape, dtype):
            t = torch.zeros(shape, dtype=dtype, device=self.device)
            return t.pin_memory() if pin else t

        # Core PPO + recurrent tensors
        self.prev_actions = _alloc((T, N), torch.long)
        self.actions = _alloc((T, N), torch.long)
        self.log_probs = _alloc((T, N), torch.float32)
        self.values = _alloc((T, N), torch.float32)
        self.rewards = _alloc((T, N), torch.float32)
        self.masks = _alloc((T, N), torch.float32)  # mask entering step t (0 at episode start)
        self.action_masks = _alloc((T, N, self.num_actions), torch.bool)
        self.action_masks.fill_(True)
        self.dones = _alloc((T, N), torch.float32)  # 1 if step t terminated episode
        self.hidden_states = _alloc((T, self.num_layers, N, self.hidden_size), torch.float32)
        self.advantages = _alloc((T, N), torch.float32)
        self.returns = _alloc((T, N), torch.float32)

        # Observation/goal storage
        self.patch_tokens: Optional[torch.Tensor] = None
        self.cls_tokens: Optional[torch.Tensor] = None
        self.clip_goals: Optional[torch.Tensor] = None
        self.rgb: Optional[torch.Tensor] = None
        self.goal_rgb: Optional[torch.Tensor] = None
        self.goal_indices: Optional[torch.Tensor] = None
        self._goal_table: List[torch.Tensor] = []
        self._active_goal_idx: List[int] = [-1] * N

        if self.storage_mode == "features":
            self.patch_tokens = _alloc(
                (T, N, self.grid_size, self.grid_size, self.dino_dim),
                self.feature_dtype,
            )
            self.cls_tokens = _alloc((T, N, self.dino_dim), self.feature_dtype)
            self.clip_goals = _alloc((T, N, self.clip_dim), self.feature_dtype)
        else:
            self.rgb = _alloc((T, N, self.img_h, self.img_w, 3), torch.uint8)
            if self.deduplicate_goals:
                self.goal_indices = _alloc((T, N), torch.long)
            else:
                self.goal_rgb = _alloc((T, N, self.img_h, self.img_w, 3), torch.uint8)

        self.step_idx = 0

    def reset(self) -> None:
        self.step_idx = 0
        self._goal_table.clear()
        self._active_goal_idx = [-1] * self.num_envs

    def add(
        self,
        *,
        prev_actions: torch.Tensor,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        values: torch.Tensor,
        rewards: torch.Tensor,
        masks: torch.Tensor,
        dones: torch.Tensor,
        hidden_state: torch.Tensor,
        action_masks: Optional[torch.Tensor] = None,
        patch_tokens: Optional[torch.Tensor] = None,
        cls_tokens: Optional[torch.Tensor] = None,
        clip_goals: Optional[torch.Tensor] = None,
        rgb: Optional[np.ndarray] = None,
        goal_rgb: Optional[np.ndarray] = None,
    ) -> None:
        """Store one rollout step across all ``num_envs``."""
        t = self.step_idx
        if t >= self.num_steps:
            raise RuntimeError(
                f"RolloutBuffer overflow: step_idx={t} >= num_steps={self.num_steps}. Call reset()."
            )

        self.prev_actions[t].copy_(prev_actions.detach().to(self.device, dtype=torch.long))
        self.actions[t].copy_(actions.detach().to(self.device, dtype=torch.long))
        self.log_probs[t].copy_(log_probs.detach().to(self.device, dtype=torch.float32))
        self.values[t].copy_(values.detach().to(self.device, dtype=torch.float32))
        self.rewards[t].copy_(rewards.detach().to(self.device, dtype=torch.float32))
        self.masks[t].copy_(masks.detach().to(self.device, dtype=torch.float32))
        if action_masks is not None:
            self.action_masks[t].copy_(action_masks.detach().to(self.device, dtype=torch.bool))
        else:
            self.action_masks[t].fill_(True)
        self.dones[t].copy_(dones.detach().to(self.device, dtype=torch.float32))
        self.hidden_states[t].copy_(hidden_state.detach().to(self.device, dtype=torch.float32))

        if self.storage_mode == "features":
            if patch_tokens is None or cls_tokens is None or clip_goals is None:
                raise ValueError("Option A ('features') requires patch_tokens, cls_tokens, clip_goals")
            assert self.patch_tokens is not None and self.cls_tokens is not None and self.clip_goals is not None
            self.patch_tokens[t].copy_(patch_tokens.detach().to(self.device, dtype=self.feature_dtype))
            self.cls_tokens[t].copy_(cls_tokens.detach().to(self.device, dtype=self.feature_dtype))
            self.clip_goals[t].copy_(clip_goals.detach().to(self.device, dtype=self.feature_dtype))
        else:
            if rgb is None or goal_rgb is None:
                raise ValueError("Option B ('images') requires raw rgb and goal_rgb arrays/tensors")
            assert self.rgb is not None
            rgb_t = torch.as_tensor(rgb, dtype=torch.uint8)
            goal_t = torch.as_tensor(goal_rgb, dtype=torch.uint8)
            self.rgb[t].copy_(rgb_t.to(self.device))

            if self.deduplicate_goals:
                assert self.goal_indices is not None
                masks_cpu = masks.detach().cpu()
                for e in range(self.num_envs):
                    # Register new goal image whenever episode started or first step in rollout
                    if self._active_goal_idx[e] < 0 or float(masks_cpu[e]) < 0.5:
                        self._goal_table.append(goal_t[e].clone().to(self.device))
                        self._active_goal_idx[e] = len(self._goal_table) - 1
                    self.goal_indices[t, e] = self._active_goal_idx[e]
            else:
                assert self.goal_rgb is not None
                self.goal_rgb[t].copy_(goal_t.to(self.device))

        self.step_idx += 1

    def compute_returns_and_advantages(
        self,
        last_values: torch.Tensor,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        """Compute Generalized Advantage Estimation (GAE) and value targets."""
        if self.step_idx != self.num_steps:
            raise RuntimeError(
                f"Buffer not full before GAE: step_idx={self.step_idx}, num_steps={self.num_steps}"
            )
        last_val = last_values.detach().to(self.device, dtype=torch.float32)
        gae = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        for t in reversed(range(self.num_steps)):
            next_non_terminal = 1.0 - self.dones[t]
            next_val = last_val if t == self.num_steps - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * next_non_terminal - self.values[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            self.advantages[t] = gae

        self.returns.copy_(self.advantages + self.values)

    def iter_minibatches(
        self,
        num_mini_batches: int,
        seq_chunk_len: int,
        target_device: torch.device,
        normalize_advantage: bool = True,
        shuffle: bool = True,
    ) -> Iterator[RecurrentMinibatch]:
        """Yield shuffled contiguous sequence minibatches ``(seq_chunk_len, B_mb, ...)``."""
        if self.num_steps % seq_chunk_len != 0:
            raise ValueError(
                f"num_steps ({self.num_steps}) must be divisible by seq_chunk_len ({seq_chunk_len})"
            )
        num_chunks_per_env = self.num_steps // seq_chunk_len
        total_chunks = num_chunks_per_env * self.num_envs
        if num_mini_batches <= 0:
            raise ValueError("num_mini_batches must be >= 1")
        effective_mbs = min(num_mini_batches, total_chunks)

        # Normalize advantages globally across the rollout (standard PPO practice)
        adv = self.advantages
        if normalize_advantage and adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

        # Build list of (chunk_start_t, env_idx) descriptors
        chunk_specs = [
            (c * seq_chunk_len, e)
            for e in range(self.num_envs)
            for c in range(num_chunks_per_env)
        ]
        perm = torch.randperm(total_chunks).tolist() if shuffle else list(range(total_chunks))

        # Split chunk indices evenly into minibatches
        goal_table_tensor = (
            torch.stack(self._goal_table, dim=0)
            if (self.storage_mode == "images" and self.deduplicate_goals and self._goal_table)
            else None
        )

        splits = np.array_split(perm, effective_mbs)
        for idxs in splits:
            if len(idxs) == 0:
                continue
            selected = [chunk_specs[int(i)] for i in idxs]
            B_mb = len(selected)

            def _gather_time(src: torch.Tensor) -> torch.Tensor:
                slices = [src[t0 : t0 + seq_chunk_len, e] for (t0, e) in selected]
                return torch.stack(slices, dim=1).to(target_device, non_blocking=True)

            init_h = torch.stack(
                [self.hidden_states[t0, :, e, :] for (t0, e) in selected],
                dim=1,
            ).to(target_device, non_blocking=True)

            mb = RecurrentMinibatch(
                storage_mode=self.storage_mode,
                prev_actions=_gather_time(self.prev_actions),
                actions=_gather_time(self.actions),
                old_log_probs=_gather_time(self.log_probs),
                old_values=_gather_time(self.values),
                returns=_gather_time(self.returns),
                advantages=_gather_time(adv),
                masks=_gather_time(self.masks),
                action_masks=_gather_time(self.action_masks),
                init_hidden=init_h,
            )

            if self.storage_mode == "features":
                assert self.patch_tokens is not None and self.cls_tokens is not None and self.clip_goals is not None
                mb.patch_tokens = _gather_time(self.patch_tokens)
                mb.cls_tokens = _gather_time(self.cls_tokens)
                mb.clip_goals = _gather_time(self.clip_goals)
            else:
                assert self.rgb is not None
                mb.rgb = _gather_time(self.rgb)
                if self.deduplicate_goals:
                    assert self.goal_indices is not None and goal_table_tensor is not None
                    g_idx = _gather_time(self.goal_indices).cpu()
                    # Gather from goal table: (T_chunk, B_mb, H, W, 3)
                    mb.goal_rgb = goal_table_tensor[g_idx].to(target_device, non_blocking=True)
                else:
                    assert self.goal_rgb is not None
                    mb.goal_rgb = _gather_time(self.goal_rgb)

            assert mb.actions.shape == (seq_chunk_len, B_mb)
            yield mb

    def memory_bytes(self) -> Dict[str, int]:
        """Report exact allocated memory in bytes (bookkeeping + observation/goal tensors)."""
        tensors = [
            self.prev_actions,
            self.actions,
            self.log_probs,
            self.values,
            self.rewards,
            self.masks,
            self.action_masks,
            self.dones,
            self.hidden_states,
            self.advantages,
            self.returns,
        ]
        bookkeeping = sum(t.element_size() * t.nelement() for t in tensors)

        obs_bytes = 0
        for opt_t in (
            self.patch_tokens,
            self.cls_tokens,
            self.clip_goals,
            self.rgb,
            self.goal_rgb,
            self.goal_indices,
        ):
            if opt_t is not None:
                obs_bytes += opt_t.element_size() * opt_t.nelement()
        for gt in self._goal_table:
            obs_bytes += gt.element_size() * gt.nelement()

        return {
            "bookkeeping_bytes": bookkeeping,
            "obs_goal_bytes": obs_bytes,
            "total_bytes": bookkeeping + obs_bytes,
        }

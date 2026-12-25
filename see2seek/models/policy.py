"""Recurrent Actor-Critic policy for See2Seek ImageNav agent.

Architecture:
    FeatureFusion (SpatialCNN 1568 + CLSHead 64 + CLIP goal 512 + ActionEmbedding 32 = 2176)
    -> 2-layer GRU (hidden_size=512, resets hidden state at episode boundaries)
    -> Actor Linear(512 -> 4) + Critic Linear(512 -> 1)

Note: Frozen backbones (DINOv2 ViT-B/14 and CLIP ViT-B) are intentionally kept outside
``ImageNavPolicy`` so ``policy.parameters()`` and ``policy.state_dict()`` contain ONLY
trainable weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from omegaconf import DictConfig
from torch.distributions import Categorical

from see2seek.models.encoders import FrozenCLIPGoalEncoder, FrozenDINOv2Encoder
from see2seek.models.spatial_cnn import FeatureFusion, _make_activation


def build_action_mask(
    episode_steps: torch.Tensor,
    num_actions: int,
    stop_action_id: int,
    min_steps_before_stop: int,
) -> torch.Tensor:
    """Build bool action mask ``(..., num_actions)`` disabling Stop for the first ``min_steps_before_stop`` steps."""
    mask = torch.ones(
        (*episode_steps.shape, num_actions),
        dtype=torch.bool,
        device=episode_steps.device,
    )
    if min_steps_before_stop > 0:
        mask[..., stop_action_id] = episode_steps >= int(min_steps_before_stop)
    return mask


@dataclass
class StepOutput:
    """Outputs of a single-step policy forward pass."""

    actions: torch.Tensor
    log_probs: torch.Tensor
    entropy: torch.Tensor
    values: torch.Tensor
    next_hidden: torch.Tensor


class FrozenBackbones(nn.Module):
    """Container for the two permanently frozen visual encoders (DINOv2 + CLIP)."""

    def __init__(self, model_cfg: DictConfig, device: torch.device) -> None:
        super().__init__()
        self.dinov2 = FrozenDINOv2Encoder(model_cfg.dinov2, device=device)
        self.clip = FrozenCLIPGoalEncoder(model_cfg.clip, device=device)
        self.device = device

    def train(self, mode: bool = True) -> "FrozenBackbones":
        super().train(False)
        self.dinov2.eval()
        self.clip.eval()
        return self

    @torch.no_grad()
    def encode_obs(
        self, rgb: Union[np.ndarray, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.dinov2(rgb)

    @torch.no_grad()
    def encode_goal(self, goal_rgb: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        return self.clip(goal_rgb)


class ImageNavPolicy(nn.Module):
    """Trainable ImageNav recurrent actor-critic policy."""

    def __init__(self, model_cfg: DictConfig) -> None:
        super().__init__()
        self.model_cfg = model_cfg
        self.fusion = FeatureFusion(model_cfg)

        gru_in = int(model_cfg.gru.input_size)
        if gru_in != self.fusion.output_dim:
            raise ValueError(
                f"GRU input_size={gru_in} does not match fusion output_dim={self.fusion.output_dim}"
            )
        self.hidden_size = int(model_cfg.gru.hidden_size)
        self.num_layers = int(model_cfg.gru.num_layers)
        self.num_actions = int(model_cfg.policy_heads.num_actions)
        self.no_action_id = int(model_cfg.action_embedding.no_action_id)

        self.gru = nn.GRU(
            input_size=gru_in,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=False,
        )

        head_cfg = model_cfg.policy_heads
        actor_hidden = int(head_cfg.get("actor_hidden_dim", 0))
        critic_hidden = int(head_cfg.get("critic_hidden_dim", 0))
        head_act = str(head_cfg.get("activation", "elu"))
        head_ln = bool(head_cfg.get("use_layer_norm", True))

        self.actor = self._build_head(
            in_dim=self.hidden_size,
            hidden_dim=actor_hidden,
            out_dim=self.num_actions,
            activation=head_act,
            use_layer_norm=head_ln,
        )
        self.critic = self._build_head(
            in_dim=self.hidden_size,
            hidden_dim=critic_hidden,
            out_dim=1,
            activation=head_act,
            use_layer_norm=head_ln,
        )

        self._init_weights(
            actor_gain=float(head_cfg.init_ortho_gain_actor),
            critic_gain=float(head_cfg.init_ortho_gain_critic),
        )

    @staticmethod
    def _build_head(
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        activation: str,
        use_layer_norm: bool,
    ) -> nn.Module:
        if hidden_dim <= 0:
            return nn.Linear(in_dim, out_dim)
        layers: List[nn.Module] = [nn.Linear(in_dim, hidden_dim)]
        if use_layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(_make_activation(activation))
        layers.append(nn.Linear(hidden_dim, out_dim))
        return nn.Sequential(*layers)

    def _init_weights(self, actor_gain: float, critic_gain: float) -> None:
        # Orthogonal init matching RoboTHOR GRUActorCritic._init_weights
        for name, param in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

        for m in self.actor.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=actor_gain)
                nn.init.zeros_(m.bias)

        for m in self.critic.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=critic_gain)
                nn.init.zeros_(m.bias)

        for m in self.fusion.spatial_cnn.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        for branch in (self.fusion.cls_head, self.fusion.goal_head):
            for m in branch.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight)
                    nn.init.zeros_(m.bias)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Create a zero initial GRU hidden state ``(num_layers, batch_size, hidden_size)``."""
        return torch.zeros(
            (self.num_layers, batch_size, self.hidden_size),
            dtype=torch.float32,
            device=device,
        )

    def _run_gru_with_masks(
        self,
        inputs: torch.Tensor,
        hidden_state: torch.Tensor,
        masks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run GRU over ``inputs: (T, B, D)`` resetting hidden state wherever ``masks[t, b] == 0``.

        ``masks[t, b]`` is multiplied into the hidden state ENTERING step ``t``.
        """
        T, B, _ = inputs.shape
        h = hidden_state.to(dtype=inputs.dtype)

        # Fast path: single step or no resets after t=0
        if T == 1 or bool((masks[1:] > 0.5).all()):
            h = h * masks[0].to(dtype=inputs.dtype).view(1, B, 1)
            out, next_h = self.gru(inputs, h)
            return out, next_h

        # Segment-wise fast path across mid-sequence episode boundaries
        has_reset = (masks[1:] <= 0.5).any(dim=1)
        reset_steps = [0] + [int(idx) + 1 for idx in torch.nonzero(has_reset, as_tuple=False).flatten().tolist()]
        reset_steps.append(T)

        outputs = []
        for start_t, end_t in zip(reset_steps[:-1], reset_steps[1:]):
            h = h * masks[start_t].to(dtype=inputs.dtype).view(1, B, 1)
            seg_out, h = self.gru(inputs[start_t:end_t], h)
            outputs.append(seg_out)

        return torch.cat(outputs, dim=0), h

    def forward_sequence(
        self,
        patch_tokens: torch.Tensor,
        cls_token: torch.Tensor,
        clip_goal: torch.Tensor,
        prev_actions: torch.Tensor,
        hidden_state: torch.Tensor,
        masks: torch.Tensor,
        action_masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass over a sequence ``(T, B, ...)``.

        Args:
            patch_tokens: ``(T, B, 16, 16, 768)``
            cls_token: ``(T, B, 768)``
            clip_goal: ``(T, B, 512)``
            prev_actions: ``(T, B)`` int64 in ``[0..4]``
            hidden_state: ``(num_layers, B, 512)`` hidden state entering ``t=0``
            masks: ``(T, B)`` float32 (``0.0`` at episode start, ``1.0`` otherwise)
            action_masks: optional ``(T, B, num_actions)`` bool (``False`` masks out action)

        Returns:
            logits: ``(T, B, num_actions)``
            values: ``(T, B)``
            next_hidden: ``(num_layers, B, 512)``
        """
        T, B = prev_actions.shape
        flat_patches = rearrange(patch_tokens, "t b h w c -> (t b) h w c")
        flat_cls = rearrange(cls_token, "t b c -> (t b) c")
        flat_goal = rearrange(clip_goal, "t b c -> (t b) c")
        flat_prev_act = rearrange(prev_actions, "t b -> (t b)")

        fused = self.fusion(
            patch_tokens=flat_patches,
            cls_token=flat_cls,
            clip_goal=flat_goal,
            prev_actions=flat_prev_act,
            return_parts=False,
        )
        fused_seq = rearrange(fused, "(t b) d -> t b d", t=T, b=B)

        gru_out, next_hidden = self._run_gru_with_masks(
            inputs=fused_seq,
            hidden_state=hidden_state,
            masks=masks,
        )
        logits = self.actor(gru_out).float()
        if action_masks is not None:
            logits = logits.masked_fill(
                ~action_masks.to(dtype=torch.bool, device=logits.device),
                -1e9,
            )
        values = self.critic(gru_out).squeeze(-1).float()
        return logits, values, next_hidden

    @torch.no_grad()
    def act(
        self,
        patch_tokens: torch.Tensor,
        cls_token: torch.Tensor,
        clip_goal: torch.Tensor,
        prev_actions: torch.Tensor,
        hidden_state: torch.Tensor,
        masks: torch.Tensor,
        deterministic: bool = False,
        action_masks: Optional[torch.Tensor] = None,
    ) -> StepOutput:
        """Single-step rollout action selection using the exact ``forward_sequence`` path."""
        logits, values, next_hidden = self.forward_sequence(
            patch_tokens=patch_tokens.unsqueeze(0),
            cls_token=cls_token.unsqueeze(0),
            clip_goal=clip_goal.unsqueeze(0),
            prev_actions=prev_actions.unsqueeze(0),
            hidden_state=hidden_state,
            masks=masks.unsqueeze(0),
            action_masks=action_masks.unsqueeze(0) if action_masks is not None else None,
        )
        logits = logits.squeeze(0).float()
        values = values.squeeze(0).float()
        dist = Categorical(logits=logits)
        if deterministic:
            actions = logits.argmax(dim=-1)
        else:
            actions = dist.sample()
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return StepOutput(
            actions=actions,
            log_probs=log_probs,
            entropy=entropy,
            values=values,
            next_hidden=next_hidden.float(),
        )

    def evaluate_actions(
        self,
        patch_tokens: torch.Tensor,
        cls_token: torch.Tensor,
        clip_goal: torch.Tensor,
        prev_actions: torch.Tensor,
        actions: torch.Tensor,
        hidden_state: torch.Tensor,
        masks: torch.Tensor,
        action_masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate rollout sequences during PPO update using identical forward pass and hidden states."""
        logits, values, next_hidden = self.forward_sequence(
            patch_tokens=patch_tokens,
            cls_token=cls_token,
            clip_goal=clip_goal,
            prev_actions=prev_actions,
            hidden_state=hidden_state,
            masks=masks,
            action_masks=action_masks,
        )
        dist = Categorical(logits=logits.float())
        log_probs = dist.log_prob(actions.long())
        entropy = dist.entropy()
        return log_probs, entropy, values.float(), next_hidden.float()

    def get_value(
        self,
        patch_tokens: torch.Tensor,
        cls_token: torch.Tensor,
        clip_goal: torch.Tensor,
        prev_actions: torch.Tensor,
        hidden_state: torch.Tensor,
        masks: torch.Tensor,
    ) -> torch.Tensor:
        """Compute scalar bootstrap value ``V(s)`` for a single step ``(B, ...)``."""
        _, values, _ = self.forward_sequence(
            patch_tokens=patch_tokens.unsqueeze(0),
            cls_token=cls_token.unsqueeze(0),
            clip_goal=clip_goal.unsqueeze(0),
            prev_actions=prev_actions.unsqueeze(0),
            hidden_state=hidden_state,
            masks=masks.unsqueeze(0),
        )
        return values.squeeze(0).float()

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def summary_dict(self) -> Dict[str, int]:
        return {
            "spatial_cnn": sum(p.numel() for p in self.fusion.spatial_cnn.parameters()),
            "cls_head": sum(p.numel() for p in self.fusion.cls_head.parameters()),
            "goal_head": sum(p.numel() for p in self.fusion.goal_head.parameters()),
            "action_embedding": sum(p.numel() for p in self.fusion.action_embedding.parameters()),
            "gru": sum(p.numel() for p in self.gru.parameters()),
            "actor": sum(p.numel() for p in self.actor.parameters()),
            "critic": sum(p.numel() for p in self.critic.parameters()),
            "total_trainable": self.trainable_parameter_count(),
        }

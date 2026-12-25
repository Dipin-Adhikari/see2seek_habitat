"""Trainable observation/goal/action heads and feature fusion module.

Implements:
- SpatialCNN: config-driven conv stack over DINOv2 patch tokens -> flatten -> L2 norm (1568-d)
- CLSHead: Linear + ELU -> L2 norm (64-d)
- GoalHead: Linear(512 -> 512) + ELU -> L2 norm (512-d) for CLIP goal embedding
- ActionEmbedding: nn.Embedding with dedicated no_action token (32-d)
- FeatureFusion: concatenates [spatial 1568, cls 64, goal 512, prev_action 32] = 2176-d
"""

from __future__ import annotations

from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from omegaconf import DictConfig


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "elu":
        return nn.ELU(inplace=True)
    if key == "relu":
        return nn.ReLU(inplace=True)
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation '{name}'")


class SpatialCNN(nn.Module):
    """Trainable Spatial CNN operating on DINOv2 patch tokens ``(B, H, W, C)``."""

    def __init__(self, spatial_cfg: DictConfig, grid_size: int) -> None:
        super().__init__()
        self.use_layer_norm = bool(spatial_cfg.get("use_layer_norm", False))
        self.l2_normalize = bool(spatial_cfg.l2_normalize)
        self.l2_eps = float(spatial_cfg.l2_eps)
        self.expected_output_dim = int(spatial_cfg.output_dim)

        in_ch = int(spatial_cfg.in_channels)
        act_name = str(spatial_cfg.activation)

        modules = []
        spatial_dim = int(grid_size)
        for layer_cfg in spatial_cfg.layers:
            out_ch = int(layer_cfg.out_channels)
            k = int(layer_cfg.kernel_size)
            s = int(layer_cfg.stride)
            p = int(layer_cfg.padding)
            modules.append(nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p))
            if bool(layer_cfg.get("activation", False)):
                modules.append(_make_activation(act_name))
            spatial_dim = (spatial_dim + 2 * p - k) // s + 1
            in_ch = out_ch

        self.conv = nn.Sequential(*modules)
        self.output_dim = in_ch * spatial_dim * spatial_dim
        if self.output_dim != self.expected_output_dim:
            raise ValueError(
                f"SpatialCNN computed output_dim={self.output_dim}, "
                f"but config expects output_dim={self.expected_output_dim}."
            )
        self.norm: nn.Module = (
            nn.LayerNorm(self.output_dim) if self.use_layer_norm else nn.Identity()
        )

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Accepts ``(B, H, W, C)`` (or ``(B, C, H, W)``) and returns ``(B, 1568)``."""
        x = patch_tokens
        if x.ndim != 4:
            raise ValueError(f"Expected 4D patch tokens, got shape {tuple(x.shape)}")
        if x.shape[-1] == self.conv[0].in_channels:
            x = rearrange(x, "b h w c -> b c h w")
        x = x.to(dtype=self.conv[0].weight.dtype)
        x = self.conv(x)
        x = x.flatten(start_dim=1)
        x = self.norm(x)
        if self.l2_normalize:
            x = F.normalize(x, p=2, dim=-1, eps=self.l2_eps)
        return x


class CLSHead(nn.Module):
    """Trainable Linear -> (optional LayerNorm) -> activation -> L2 norm head for DINOv2 CLS token."""

    def __init__(self, cls_cfg: DictConfig) -> None:
        super().__init__()
        self.in_dim = int(cls_cfg.in_dim)
        self.output_dim = int(cls_cfg.out_dim)
        self.use_layer_norm = bool(cls_cfg.get("use_layer_norm", False))
        self.l2_normalize = bool(cls_cfg.l2_normalize)
        self.l2_eps = float(cls_cfg.l2_eps)
        self.linear = nn.Linear(self.in_dim, self.output_dim)
        self.norm: nn.Module = (
            nn.LayerNorm(self.output_dim) if self.use_layer_norm else nn.Identity()
        )
        self.act = _make_activation(str(cls_cfg.activation))

    def forward(self, cls_token: torch.Tensor) -> torch.Tensor:
        x = cls_token.to(dtype=self.linear.weight.dtype)
        if x.ndim == 3 and x.shape[1] == 1:
            x = x.squeeze(1)
        x = self.act(self.norm(self.linear(x)))
        if self.l2_normalize:
            x = F.normalize(x, p=2, dim=-1, eps=self.l2_eps)
        return x


class GoalHead(nn.Module):
    """Trainable Linear -> (optional LayerNorm) -> activation -> L2 norm head for CLIP goal embedding."""

    def __init__(self, goal_cfg: DictConfig) -> None:
        super().__init__()
        self.in_dim = int(goal_cfg.in_dim)
        self.output_dim = int(goal_cfg.out_dim)
        self.use_layer_norm = bool(goal_cfg.get("use_layer_norm", False))
        self.l2_normalize = bool(goal_cfg.l2_normalize)
        self.l2_eps = float(goal_cfg.l2_eps)
        self.linear = nn.Linear(self.in_dim, self.output_dim)
        self.norm: nn.Module = (
            nn.LayerNorm(self.output_dim) if self.use_layer_norm else nn.Identity()
        )
        self.act = _make_activation(str(goal_cfg.activation))

    def forward(self, clip_goal: torch.Tensor) -> torch.Tensor:
        x = clip_goal.to(dtype=self.linear.weight.dtype)
        if x.ndim == 3 and x.shape[1] == 1:
            x = x.squeeze(1)
        x = self.act(self.norm(self.linear(x)))
        if self.l2_normalize:
            x = F.normalize(x, p=2, dim=-1, eps=self.l2_eps)
        return x


class ActionEmbedding(nn.Module):
    """Trainable embedding for previous action including an initial ``no_action`` token."""

    def __init__(self, act_cfg: DictConfig) -> None:
        super().__init__()
        self.num_actions = int(act_cfg.num_actions)
        self.no_action_id = int(act_cfg.no_action_id)
        self.num_embeddings = int(act_cfg.num_embeddings)
        self.output_dim = int(act_cfg.embed_dim)
        if self.no_action_id >= self.num_embeddings:
            raise ValueError(
                f"no_action_id={self.no_action_id} must be < num_embeddings={self.num_embeddings}"
            )
        self.embedding = nn.Embedding(self.num_embeddings, self.output_dim)

    def forward(self, prev_actions: torch.Tensor) -> torch.Tensor:
        return self.embedding(prev_actions.long())


class FeatureFusion(nn.Module):
    """Trainable observation/action heads + concatenation into the 2176-d GRU input vector."""

    def __init__(self, model_cfg: DictConfig) -> None:
        super().__init__()
        self.spatial_cnn = SpatialCNN(
            model_cfg.spatial_cnn,
            grid_size=int(model_cfg.dinov2.grid_size),
        )
        self.cls_head = CLSHead(model_cfg.cls_head)
        self.goal_head = GoalHead(model_cfg.goal_head)
        self.action_embedding = ActionEmbedding(model_cfg.action_embedding)
        self.goal_dim = self.goal_head.output_dim

        computed_dim = (
            self.spatial_cnn.output_dim
            + self.cls_head.output_dim
            + self.goal_head.output_dim
            + self.action_embedding.output_dim
        )
        expected_dim = int(model_cfg.fusion.output_dim)
        if computed_dim != expected_dim:
            raise ValueError(
                f"Fusion output dim mismatch: computed {computed_dim} != config {expected_dim}"
            )
        self.output_dim = computed_dim

    def forward(
        self,
        patch_tokens: torch.Tensor,
        cls_token: torch.Tensor,
        clip_goal: torch.Tensor,
        prev_actions: torch.Tensor,
        return_parts: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        spatial_feat = self.spatial_cnn(patch_tokens)
        cls_feat = self.cls_head(cls_token)
        goal_feat = self.goal_head(clip_goal).to(dtype=spatial_feat.dtype)
        act_feat = self.action_embedding(prev_actions).to(dtype=spatial_feat.dtype)

        fused = torch.cat([spatial_feat, cls_feat, goal_feat, act_feat], dim=-1)
        if return_parts:
            return fused, {
                "spatial": spatial_feat,
                "cls": cls_feat,
                "goal": goal_feat,
                "prev_action": act_feat,
            }
        return fused

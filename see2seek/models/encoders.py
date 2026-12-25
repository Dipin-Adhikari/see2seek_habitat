"""Frozen visual backbone wrappers (DINOv2 ViT-B/14 and CLIP ViT-B via open_clip).

Both backbones are permanently frozen (requires_grad=False, eval() mode locked,
torch.no_grad() on every forward pass, and zero data augmentation).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from omegaconf import DictConfig


def resolve_device(device_spec: str) -> torch.device:
    """Resolve ``auto`` / ``cuda`` / ``cpu`` device string."""
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def _resolve_dtype(dtype_spec: str, device: torch.device) -> torch.dtype:
    if dtype_spec == "float16":
        # Avoid fp16 on CPU where some ViT ops lack fast fp16 kernels
        return torch.float16 if device.type == "cuda" else torch.float32
    if dtype_spec == "bfloat16":
        return torch.bfloat16
    if dtype_spec == "float32":
        return torch.float32
    raise ValueError(f"Unsupported encoder dtype: {dtype_spec}")


def _to_bchw_float(
    images: Union[np.ndarray, torch.Tensor],
    device: torch.device,
    input_size: int,
) -> torch.Tensor:
    """Convert (H,W,3), (B,H,W,3), (3,H,W), or (B,3,H,W) uint8/float to (B,3,S,S) in [0, 1]."""
    if isinstance(images, np.ndarray):
        x = torch.from_numpy(images)
    else:
        x = images

    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.ndim != 4:
        raise ValueError(f"Expected 3D or 4D image tensor, got shape {tuple(x.shape)}")

    # Detect channel-last (B, H, W, 3) vs channel-first (B, 3, H, W)
    if x.shape[-1] == 3 and x.shape[1] != 3:
        x = rearrange(x, "b h w c -> b c h w")
    elif x.shape[1] != 3:
        raise ValueError(f"Expected 3 RGB channels, got shape {tuple(x.shape)}")

    x = x.to(device=device, non_blocking=True)
    if x.dtype == torch.uint8:
        x = x.float().div_(255.0)
    else:
        x = x.float()
        if x.numel() > 0 and x.max() > 1.5:
            x = x / 255.0

    if x.shape[-2] != input_size or x.shape[-1] != input_size:
        x = F.interpolate(
            x,
            size=(input_size, input_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
    return x


class FrozenDINOv2Encoder(nn.Module):
    """Fully frozen DINOv2 ViT-B/14 extracting 16x16x768 patch tokens and 768-d CLS token."""

    def __init__(self, dino_cfg: DictConfig, device: torch.device) -> None:
        super().__init__()
        self.cfg = dino_cfg
        self._device = device
        self._dtype = _resolve_dtype(str(dino_cfg.dtype), device)
        self.input_size = int(dino_cfg.input_size)
        self.grid_size = int(dino_cfg.grid_size)
        self.embed_dim = int(dino_cfg.embed_dim)
        self.loader = str(dino_cfg.loader)

        self.backbone = self._load_backbone(dino_cfg)
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad_(False)
        self.backbone.to(device=device, dtype=self._dtype)

        mean = torch.tensor(list(dino_cfg.mean), dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(list(dino_cfg.std), dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean.to(device), persistent=False)
        self.register_buffer("std", std.to(device), persistent=False)

    @staticmethod
    def _load_backbone(dino_cfg: DictConfig) -> nn.Module:
        loader = str(dino_cfg.loader)
        local_only = bool(dino_cfg.get("local_files_only", False))

        if loader == "torch_hub":
            hub_dir = Path(torch.hub.get_dir())
            repo_slug = str(dino_cfg.repo).replace("/", "_") + "_main"
            local_repo = hub_dir / repo_slug
            if local_repo.is_dir():
                return torch.hub.load(
                    str(local_repo),
                    str(dino_cfg.model_name),
                    source="local",
                    pretrained=True,
                )
            if local_only:
                raise FileNotFoundError(
                    f"local_files_only=True, but cached DINOv2 repo not found at {local_repo}. "
                    "Set model.dinov2.local_files_only=false to allow downloading."
                )
            return torch.hub.load(
                str(dino_cfg.repo),
                str(dino_cfg.model_name),
                pretrained=True,
            )

        if loader == "timm":
            import timm

            return timm.create_model(
                str(dino_cfg.timm_name),
                pretrained=True,
                num_classes=0,
                img_size=int(dino_cfg.input_size),
            )

        raise ValueError(f"Unsupported DINOv2 loader '{loader}'. Expected 'torch_hub' or 'timm'.")

    def train(self, mode: bool = True) -> "FrozenDINOv2Encoder":
        # Lock backbone permanently in eval mode.
        super().train(False)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(
        self, rgb: Union[np.ndarray, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode RGB images into ``(patch_tokens, cls_token)``.

        Returns:
            patch_tokens: ``(B, 16, 16, 768)``
            cls_token: ``(B, 768)``
        """
        x = _to_bchw_float(rgb, device=self._device, input_size=self.input_size)
        x = (x - self.mean) / self.std
        x = x.to(dtype=self._dtype)

        if self.loader == "torch_hub":
            feats = self.backbone.forward_features(x)
            cls_token = feats["x_norm_clstoken"]
            patch_flat = feats["x_norm_patchtokens"]
        else:
            feats = self.backbone.forward_features(x)
            num_prefix = int(getattr(self.backbone, "num_prefix_tokens", 1))
            cls_token = feats[:, 0, :]
            patch_flat = feats[:, num_prefix:, :]

        patch_tokens = rearrange(
            patch_flat,
            "b (h w) c -> b h w c",
            h=self.grid_size,
            w=self.grid_size,
        )
        return patch_tokens, cls_token


class FrozenCLIPGoalEncoder(nn.Module):
    """Fully frozen CLIP ViT-B goal image encoder (via ``open_clip``) outputting 512-d L2-norm embeddings."""

    def __init__(self, clip_cfg: DictConfig, device: torch.device) -> None:
        super().__init__()
        import open_clip

        self.cfg = clip_cfg
        self._device = device
        self._dtype = _resolve_dtype(str(clip_cfg.dtype), device)
        self.input_size = int(clip_cfg.input_size)
        self.embed_dim = int(clip_cfg.embed_dim)
        self.l2_normalize = bool(clip_cfg.l2_normalize)
        self.l2_eps = float(clip_cfg.l2_eps)

        model, _, _ = open_clip.create_model_and_transforms(
            model_name=str(clip_cfg.model_name),
            pretrained=str(clip_cfg.pretrained),
        )
        # Keep only the image tower (drop text encoder to save VRAM on MX330).
        self.visual = model.visual
        del model
        self.visual.eval()
        for param in self.visual.parameters():
            param.requires_grad_(False)
        self.visual.to(device=device, dtype=self._dtype)

        mean = torch.tensor(list(clip_cfg.mean), dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(list(clip_cfg.std), dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean.to(device), persistent=False)
        self.register_buffer("std", std.to(device), persistent=False)

    def train(self, mode: bool = True) -> "FrozenCLIPGoalEncoder":
        super().train(False)
        self.visual.eval()
        return self

    @torch.no_grad()
    def forward(self, goal_rgb: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Encode goal RGB images into L2-normalized ``(B, 512)`` embeddings."""
        x = _to_bchw_float(goal_rgb, device=self._device, input_size=self.input_size)
        x = (x - self.mean) / self.std
        x = x.to(dtype=self._dtype)

        emb = self.visual(x)
        if self.l2_normalize:
            emb = F.normalize(emb.float(), p=2, dim=-1, eps=self.l2_eps).to(dtype=emb.dtype)
        return emb

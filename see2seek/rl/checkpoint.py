"""Trainable-only checkpoint save/load utilities for See2Seek PPO."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf


FORBIDDEN_FROZEN_PREFIXES = ("dinov2", "clip", "backbones", "visual")


def _assert_no_frozen_weights(state_dict: Dict[str, torch.Tensor]) -> None:
    bad = [
        k
        for k in state_dict.keys()
        if any(k == p or k.startswith(f"{p}.") for p in FORBIDDEN_FROZEN_PREFIXES)
    ]
    if bad:
        raise RuntimeError(
            f"Refusing to save frozen backbone weights in checkpoint: {bad[:5]}"
        )


def save_checkpoint(
    checkpoint_dir: Union[str, Path],
    policy: nn.Module,
    optimizer: torch.optim.Optimizer,
    env_steps: int,
    update_idx: int,
    cfg: DictConfig,
    scaler: Optional[torch.amp.GradScaler] = None,
    keep_last_k: int = 5,
    extra: Optional[Dict[str, Any]] = None,
    is_best: bool = False,
    milestone_tag: Optional[str] = None,
    save_rolling: bool = True,
) -> Path:
    """Save ONLY trainable policy weights, optimizer, scaler, and training state.

    - Rolling checkpoints ``ckpt_update_XXXXXX_steps_YYYYYY.pt`` are pruned to ``keep_last_k``.
    - Permanent milestone checkpoints ``milestone_<tag>_steps_YYYYYY.pt`` are NEVER deleted.
    """
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    policy_sd = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
    _assert_no_frozen_weights(policy_sd)

    payload: Dict[str, Any] = {
        "policy_state_dict": policy_sd,
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "env_steps": int(env_steps),
        "update_idx": int(update_idx),
        "config": OmegaConf.to_container(cfg, resolve=True),
        "extra": extra or {},
    }

    latest_path = ckpt_dir / "latest.pt"
    torch.save(payload, latest_path)
    primary_path = latest_path

    if save_rolling:
        step_path = ckpt_dir / f"ckpt_update_{update_idx:06d}_steps_{env_steps}.pt"
        torch.save(payload, step_path)
        primary_path = step_path

    if milestone_tag is not None:
        milestone_path = ckpt_dir / f"milestone_{milestone_tag}_steps_{env_steps}.pt"
        torch.save(payload, milestone_path)
        primary_path = milestone_path

    if is_best:
        torch.save(payload, ckpt_dir / "best.pt")

    if save_rolling and keep_last_k > 0:
        numbered = sorted(ckpt_dir.glob("ckpt_update_*.pt"))
        for old_path in numbered[:-keep_last_k]:
            try:
                old_path.unlink(missing_ok=True)
            except OSError:
                pass

    return primary_path


def load_checkpoint(
    path: Union[str, Path],
    policy: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    map_location: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load trainable weights (and optionally optimizer + AMP scaler) from checkpoint."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    policy_sd = payload["policy_state_dict"]
    _assert_no_frozen_weights(policy_sd)
    policy.load_state_dict(policy_sd, strict=True)

    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scaler is not None and payload.get("scaler_state_dict") is not None:
        scaler.load_state_dict(payload["scaler_state_dict"])

    return {
        "env_steps": int(payload.get("env_steps", 0)),
        "update_idx": int(payload.get("update_idx", 0)),
        "extra": payload.get("extra", {}),
        "config": payload.get("config"),
    }

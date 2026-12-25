#!/usr/bin/env python3
"""Milestone 1 smoke test: Habitat ImageNav env + frozen DINOv2/CLIP + feature heads."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Allow direct execution via `python scripts/smoke_test.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from see2seek.config import load_config
from see2seek.data.episodes import check_dataset_availability
from see2seek.envs.habitat_env import HabitatImageNavEnv


def run_env_smoke(
    task_cfg,
    dataset_name: str,
    num_steps: int,
    seed: int,
) -> Optional[Tuple[np.ndarray, np.ndarray, float, Path]]:
    """Load one scene from ``dataset_name``, step ``num_steps`` random actions, return sample frames & FPS."""
    status = check_dataset_availability(task_cfg, dataset_name)
    if not status.has_scenes:
        print(f"[MISSING DATA] {dataset_name}: no .glb scenes found under {status.scenes_dir}")
        return None

    scene_path = status.scene_files[0]
    rng = np.random.RandomState(seed)

    print(f"\n=== Env Smoke Test [{dataset_name}] ===")
    print(f"Scene: {scene_path}")

    with HabitatImageNavEnv(task_cfg, scene_path=scene_path, seed=seed) as env:
        obs = env.reset()
        rgb_sample = obs["rgb"].copy()
        goal_sample = obs["goal_rgb"].copy()

        assert rgb_sample.shape == (
            int(task_cfg.simulator.rgb_height),
            int(task_cfg.simulator.rgb_width),
            3,
        ), f"Unexpected RGB shape: {rgb_sample.shape}"
        assert goal_sample.shape == rgb_sample.shape, f"Unexpected goal shape: {goal_sample.shape}"

        resets = 0
        t0 = time.perf_counter()
        for _ in range(num_steps):
            action = int(rng.randint(0, env.num_actions))
            obs, _, done, info = env.step(action)
            if done:
                resets += 1
                obs = env.reset()
        elapsed = time.perf_counter() - t0
        fps = num_steps / max(elapsed, 1e-9)

        # Capture a stepped observation frame alongside its episode goal image
        rgb_sample = obs["rgb"].copy()
        goal_sample = obs["goal_rgb"].copy()

        print(f"RGB obs shape:  {rgb_sample.shape} ({rgb_sample.dtype})")
        print(f"Goal RGB shape: {goal_sample.shape} ({goal_sample.dtype})")
        print(
            f"Stepped {num_steps} random actions in {elapsed:.3f}s -> "
            f"Env FPS: {fps:.1f} (resets={resets}, last dist={info['distance_to_goal']:.2f}m)"
        )
        return rgb_sample, goal_sample, fps, scene_path


def run_model_smoke(
    model_cfg,
    frames_by_dataset: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> None:
    """Run frozen DINOv2 ViT-B/14, frozen CLIP ViT-B, Spatial CNN, CLS head, and fusion."""
    missing_pkgs: List[str] = []
    for pkg in ("torch", "timm", "open_clip", "einops"):
        try:
            __import__(pkg)
        except ImportError:
            missing_pkgs.append(pkg)
    if missing_pkgs:
        raise ModuleNotFoundError(
            "Cannot run Milestone 1 encoder/head smoke test because the following packages "
            f"are missing in the active Python environment ({sys.executable}): "
            f"{', '.join(missing_pkgs)}"
        )

    import torch
    from see2seek.models import (
        FeatureFusion,
        FrozenCLIPGoalEncoder,
        FrozenDINOv2Encoder,
        resolve_device,
    )

    device = resolve_device(str(model_cfg.device))
    print(f"\n=== Model Forward Smoke Test (device={device}) ===")

    dinov2 = FrozenDINOv2Encoder(model_cfg.dinov2, device=device)
    clip_enc = FrozenCLIPGoalEncoder(model_cfg.clip, device=device)
    fusion = FeatureFusion(model_cfg).to(device)

    # Verify frozen invariants even if .train() is called
    dinov2.train(True)
    clip_enc.train(True)
    assert not dinov2.backbone.training, "DINOv2 must remain in eval() mode"
    assert not clip_enc.visual.training, "CLIP must remain in eval() mode"
    assert all(not p.requires_grad for p in dinov2.parameters()), "DINOv2 params must be frozen"
    assert all(not p.requires_grad for p in clip_enc.parameters()), "CLIP params must be frozen"
    assert all(p.requires_grad for p in fusion.parameters()), "Fusion/head params must be trainable"

    rgbs = np.stack([pair[0] for pair in frames_by_dataset.values()], axis=0)
    goals = np.stack([pair[1] for pair in frames_by_dataset.values()], axis=0)
    batch_size = rgbs.shape[0]
    prev_actions = torch.full(
        (batch_size,),
        int(model_cfg.action_embedding.no_action_id),
        dtype=torch.long,
        device=device,
    )

    patch_tokens, cls_token = dinov2(rgbs)
    clip_goal = clip_enc(goals)
    fused, parts = fusion(
        patch_tokens=patch_tokens,
        cls_token=cls_token,
        clip_goal=clip_goal,
        prev_actions=prev_actions,
        return_parts=True,
    )

    # Print exact requested tensor shapes
    print(f"Batch size:              {batch_size} ({list(frames_by_dataset.keys())})")
    print(f"DINOv2 patch tokens:     {tuple(patch_tokens.shape)} (per-frame: {tuple(patch_tokens.shape[1:])})")
    print(f"DINOv2 CLS token:        {tuple(cls_token.shape)} (per-frame: {tuple(cls_token.shape[1:])})")
    print(f"CLIP goal embedding:     {tuple(clip_goal.shape)} (L2 norm={clip_goal.float().norm(dim=-1).tolist()})")
    print(f"Spatial CNN output:      {tuple(parts['spatial'].shape)} (L2 norm={parts['spatial'].norm(dim=-1).tolist()})")
    print(f"CLS head output:         {tuple(parts['cls'].shape)} (L2 norm={parts['cls'].norm(dim=-1).tolist()})")
    print(f"Goal head output:        {tuple(parts['goal'].shape)} (L2 norm={parts['goal'].norm(dim=-1).tolist()})")
    print(f"Prev action embedding:   {tuple(parts['prev_action'].shape)}")
    print(f"Final concatenated vec:  {tuple(fused.shape)}")

    # Strict architectural assertions
    assert tuple(patch_tokens.shape) == (
        batch_size,
        int(model_cfg.dinov2.grid_size),
        int(model_cfg.dinov2.grid_size),
        int(model_cfg.dinov2.embed_dim),
    )
    assert tuple(cls_token.shape) == (batch_size, int(model_cfg.dinov2.embed_dim))
    assert tuple(clip_goal.shape) == (batch_size, int(model_cfg.clip.embed_dim))
    assert tuple(parts["spatial"].shape) == (batch_size, int(model_cfg.spatial_cnn.output_dim))
    assert tuple(parts["cls"].shape) == (batch_size, int(model_cfg.cls_head.out_dim))
    assert tuple(parts["goal"].shape) == (batch_size, int(model_cfg.goal_head.out_dim))
    assert tuple(parts["prev_action"].shape) == (batch_size, int(model_cfg.action_embedding.embed_dim))
    assert tuple(fused.shape) == (batch_size, int(model_cfg.fusion.output_dim))

    assert torch.allclose(
        clip_goal.float().norm(dim=-1),
        torch.ones(batch_size, device=device),
        atol=1e-3,
    )
    assert torch.allclose(
        parts["spatial"].norm(dim=-1),
        torch.ones(batch_size, device=device),
        atol=1e-4,
    )
    assert torch.allclose(
        parts["cls"].norm(dim=-1),
        torch.ones(batch_size, device=device),
        atol=1e-4,
    )
    assert torch.allclose(
        parts["goal"].norm(dim=-1),
        torch.ones(batch_size, device=device),
        atol=1e-4,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 1 Habitat + Frozen Encoders Smoke Test")
    parser.add_argument("--data-root", type=str, default=None, help="Root path containing scene_datasets/")
    parser.add_argument("--profile", type=str, default=None, help="Optional YAML profile overlay")
    parser.add_argument("--num-steps", type=int, default=None, help="Override random steps per scene")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Datasets to smoke test (default from configs/task.yaml: hm3d gibson)",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Config override in dotlist form (e.g. model.device=cpu)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(
        profile_path=args.profile,
        overrides=args.override,
        data_root=args.data_root,
    )

    num_steps = int(args.num_steps if args.num_steps is not None else cfg.task.smoke_test.num_steps)
    datasets = list(args.datasets) if args.datasets else list(cfg.task.smoke_test.datasets)
    seed = int(cfg.task.smoke_test.seed)

    frames_by_dataset: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    missing_datasets: List[str] = []

    for ds_name in datasets:
        result = run_env_smoke(cfg.task, dataset_name=ds_name, num_steps=num_steps, seed=seed)
        if result is None:
            missing_datasets.append(ds_name)
        else:
            rgb, goal_rgb, _, _ = result
            frames_by_dataset[ds_name] = (rgb, goal_rgb)

    if not frames_by_dataset:
        print("\n[ERROR] No scenes could be loaded for any requested dataset.")
        return 1

    try:
        run_model_smoke(cfg.model, frames_by_dataset)
    except ModuleNotFoundError as exc:
        print(f"\n[BLOCKED] {exc}")
        return 2

    if missing_datasets:
        print(
            f"\n[PARTIAL] Completed env + model smoke test on {list(frames_by_dataset.keys())}, "
            f"but missing scenes for: {missing_datasets}"
        )
        return 1

    print("\n[PASS] Milestone 1 smoke test passed for all requested datasets and model branches.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

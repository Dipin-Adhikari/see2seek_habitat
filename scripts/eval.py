#!/usr/bin/env python3
"""Evaluate See2Seek ImageNav agent on held-out val scenes (HM3D + Gibson) and cross-check SPL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from see2seek.config import load_config
from see2seek.models import FrozenBackbones, ImageNavPolicy, resolve_device
from see2seek.rl.checkpoint import load_checkpoint
from see2seek.rl.evaluator import evaluate_all_datasets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate See2Seek ImageNav agent on held-out val splits")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="none",
        help="Path to trainable checkpoint .pt (or 'none' to evaluate freshly initialized policy)",
    )
    parser.add_argument("--data-root", type=str, default=None, help="Root data directory (<PATH_TO_DATA>)")
    parser.add_argument("--profile", type=str, default=None, help="Optional YAML profile overlay")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Datasets to evaluate (default: all configured in task.yaml, i.e., hm3d gibson)",
    )
    parser.add_argument("--num-episodes", type=int, default=None, help="Episodes to evaluate per dataset")
    parser.add_argument("--num-envs", type=int, default=1, help="Parallel eval envs")
    parser.add_argument("--split", type=str, default="val", help="Dataset split to evaluate (default: val)")
    parser.add_argument("--stochastic", action="store_true", help="Sample actions instead of argmax")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Config override in dotlist form",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(
        profile_path=args.profile,
        overrides=args.override,
        data_root=args.data_root,
    )

    device = resolve_device(str(cfg.model.device))
    backbones = FrozenBackbones(cfg.model, device=device)
    policy = ImageNavPolicy(cfg.model).to(device)

    if args.checkpoint and args.checkpoint.lower() != "none":
        meta = load_checkpoint(args.checkpoint, policy=policy, map_location=device)
        print(
            f"Loaded checkpoint {args.checkpoint} "
            f"(update={meta['update_idx']}, env_steps={meta['env_steps']})"
        )
    else:
        print("Evaluating untrained/randomly initialized policy (--checkpoint none).")

    results, missing = evaluate_all_datasets(
        policy=policy,
        backbones=backbones,
        cfg=cfg,
        device=device,
        datasets=args.datasets,
        num_episodes_per_dataset=args.num_episodes,
        deterministic=not args.stochastic,
        num_eval_envs=args.num_envs,
        split=args.split,
    )

    print(f"\n=== Evaluation Summary (split='{args.split}', success_distance={cfg.task.task.success_distance}m) ===")
    header = (
        f"{'Dataset':<10} {'Eps':>5} {'Hab Succ':>10} {'My Succ':>10} "
        f"{'Hab SPL':>10} {'My SPL':>10} {'Max SPL Diff':>14} {'Mean Dist':>10}"
    )
    print(header)
    print("-" * len(header))
    for ds_name, res in results.items():
        print(
            f"{ds_name:<10} {int(res['num_episodes']):>5d} "
            f"{res['habitat_success']:>10.4f} {res['custom_success']:>10.4f} "
            f"{res['habitat_spl']:>10.4f} {res['custom_spl']:>10.4f} "
            f"{res['max_spl_diff']:>14.2e} {res['mean_distance_to_goal']:>10.3f}"
        )
        assert res["max_success_diff"] < 1e-6, (
            f"Success mismatch on {ds_name}: {res['max_success_diff']}"
        )
        assert res["max_spl_diff"] < 1e-4, (
            f"SPL mismatch on {ds_name}: {res['max_spl_diff']}"
        )

    if missing:
        print(f"\n[MISSING DATA] Skipped datasets with no scenes on disk: {missing}")

    if not results:
        print("[ERROR] No datasets could be evaluated.")
        return 1

    print("\n[PASS] Evaluation complete and independent SPL cross-check matched Habitat metrics.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

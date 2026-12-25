#!/usr/bin/env python3
"""Train the See2Seek PPO ImageNav agent on Habitat vectorized environments."""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import random
import sys
import time
from pathlib import Path
from typing import Any, Deque, Dict, Optional

import numpy as np
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from see2seek.config import load_config
from see2seek.data.episodes import check_dataset_availability
from see2seek.envs.vec_env import VectorizedImageNavEnv
from see2seek.models import FrozenBackbones, ImageNavPolicy, resolve_device
from see2seek.rl.buffer import RolloutBuffer
from see2seek.rl.checkpoint import load_checkpoint, save_checkpoint
from see2seek.rl.evaluator import evaluate_all_datasets
from see2seek.rl.ppo import PPOTrainer


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _init_wandb(cfg) -> Optional[Any]:
    wb_cfg = cfg.ppo.wandb
    if not bool(wb_cfg.enabled) or str(wb_cfg.mode) == "disabled":
        return None
    try:
        import wandb
    except ImportError:
        print("[WARN] wandb is enabled in config but `wandb` is not installed; continuing without W&B.")
        return None

    run = wandb.init(
        project=str(wb_cfg.project),
        entity=wb_cfg.entity,
        name=wb_cfg.run_name,
        mode=str(wb_cfg.mode),
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    if run is not None and getattr(run, "url", None):
        print(f"=== W&B Live Dashboard: {run.url} ===")
    return run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train See2Seek PPO ImageNav agent")
    parser.add_argument("--data-root", type=str, default=None, help="Root data directory (<PATH_TO_DATA>)")
    parser.add_argument("--profile", type=str, default=None, help="YAML profile overlay (e.g. configs/profiles/workstation_4090.yaml)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume from")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Dataset names to train on (default: all configured in task.yaml, i.e., hm3d gibson)",
    )
    parser.add_argument(
        "--require-all-datasets",
        action="store_true",
        help="Fail immediately if any requested dataset (e.g. gibson) is missing",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Config override in dotlist form (e.g. ppo.num_envs=8 ppo.buffer.storage_mode=images)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(
        profile_path=args.profile,
        overrides=args.override,
        data_root=args.data_root,
    )

    seed = int(cfg.ppo.seed)
    _set_seeds(seed)
    device = resolve_device(str(cfg.model.device))

    datasets = list(args.datasets) if args.datasets else list(cfg.task.datasets.keys())
    print("=== Dataset Audit ===")
    for ds_name in datasets:
        status = check_dataset_availability(cfg.task, ds_name)
        print(
            f"  {ds_name}: scenes={len(status.scene_files)}, "
            f"train_ep={'yes' if status.has_train_episodes else 'no'}, "
            f"val_ep={'yes' if status.has_val_episodes else 'no'}"
        )
        for miss in status.missing_summary():
            print(f"    [MISSING] {miss}")

    num_envs = int(cfg.ppo.num_envs)
    num_steps = int(cfg.ppo.num_steps)
    total_env_steps = int(cfg.ppo.total_env_steps)
    steps_per_update = num_envs * num_steps
    total_updates = max(1, total_env_steps // steps_per_update)

    print(f"\n=== Initializing Models & Trainer (device={device}) ===")
    backbones = FrozenBackbones(cfg.model, device=device)
    policy = ImageNavPolicy(cfg.model).to(device)
    trainer = PPOTrainer(policy=policy, backbones=backbones, cfg=cfg, device=device)

    param_summary = policy.summary_dict()
    print(f"Trainable parameters: {param_summary}")

    buffer = RolloutBuffer(
        num_steps=num_steps,
        num_envs=num_envs,
        model_cfg=cfg.model,
        task_cfg=cfg.task,
        buffer_cfg=cfg.ppo.buffer,
    )
    mem = buffer.memory_bytes()
    print(
        f"RolloutBuffer mode='{buffer.storage_mode}' ({num_envs}x{num_steps}={steps_per_update} steps) "
        f"allocated {mem['total_bytes'] / (1024 ** 2):.2f} MiB on {buffer.device}"
    )

    # Resume checkpoint if requested
    update_num = 0
    env_steps = 0
    resume_path = args.resume or cfg.ppo.checkpoint.resume_path
    if resume_path:
        meta = load_checkpoint(
            path=resume_path,
            policy=policy,
            optimizer=trainer.optimizer,
            scaler=trainer.scaler,
            map_location=device,
        )
        update_num = meta["update_idx"]
        env_steps = meta["env_steps"]
        print(f"Resumed from {resume_path} at update={update_num}, env_steps={env_steps}")

    # Compute remaining updates from env_steps so resuming with a different num_envs works seamlessly
    remaining_steps = max(0, total_env_steps - env_steps)
    remaining_updates = (remaining_steps + steps_per_update - 1) // steps_per_update
    target_update_num = update_num + remaining_updates

    wb_run = _init_wandb(cfg)
    ckpt_dir = Path(str(cfg.ppo.checkpoint.dir))
    save_every = int(cfg.ppo.checkpoint.save_every_updates)
    keep_last_k = int(cfg.ppo.checkpoint.keep_last_k)
    milestone_every_steps = int(cfg.ppo.checkpoint.get("milestone_every_steps", 0))
    eval_every = int(cfg.ppo.eval.eval_every_updates)
    log_every = int(cfg.ppo.wandb.log_every_updates)
    best_val_spl = -1.0

    print(f"\n=== Launching Vectorized Training Envs (num_envs={num_envs}) ===")
    with VectorizedImageNavEnv(
        task_cfg=cfg.task,
        num_envs=num_envs,
        split="train",
        datasets=datasets,
        seed=seed,
        auto_reset_done=True,
        require_all_datasets=args.require_all_datasets,
    ) as vec_env:
        for w in vec_env.warnings:
            print(f"[WARN] {w}")

        state = trainer.init_rollout_state(vec_env)
        train_start = time.perf_counter()
        recent_succ: Deque[float] = deque(maxlen=100)
        recent_spl: Deque[float] = deque(maxlen=100)
        recent_ret: Deque[float] = deque(maxlen=100)
        recent_len: Deque[float] = deque(maxlen=100)
        action_names = list(cfg.task.task.actions)
        num_actions = len(action_names)
        win_act_counts = np.zeros(num_actions, dtype=np.int64)
        win_act_rew_sum = np.zeros(num_actions, dtype=np.float64)

        for local_upd in range(remaining_updates):
            schedule_stats = trainer.update_schedules(vec_env, env_steps=env_steps)

            t_roll = time.perf_counter()
            rollout_stats = trainer.collect_rollout(vec_env, buffer, state)
            roll_dt = time.perf_counter() - t_roll

            # Accumulate per-action counts & rewards across the logging window
            buf_acts_np = buffer.actions.detach().cpu().numpy().reshape(-1)
            buf_rews_np = buffer.rewards.detach().cpu().numpy().reshape(-1)
            for a_idx in range(num_actions):
                mask_a = buf_acts_np == a_idx
                cnt_a = int(mask_a.sum())
                if cnt_a > 0:
                    win_act_counts[a_idx] += cnt_a
                    win_act_rew_sum[a_idx] += float(buf_rews_np[mask_a].sum())

            for ep_info in state.completed_episodes:
                recent_succ.append(float(ep_info["success"]))
                recent_spl.append(float(ep_info["spl"]))
                recent_ret.append(float(ep_info["episode_return"]))
                recent_len.append(float(ep_info["episode_steps"]))

            t_upd = time.perf_counter()
            progress_frac = env_steps / float(max(1, total_env_steps))
            train_stats = trainer.update(
                buffer,
                update_idx=update_num,
                total_updates=target_update_num,
                progress_frac=progress_frac,
            )
            upd_dt = time.perf_counter() - t_upd

            prev_env_steps = env_steps
            env_steps += steps_per_update
            update_num += 1
            sps = steps_per_update / max(roll_dt + upd_dt, 1e-6)
            is_last_update = (local_upd + 1 == remaining_updates)

            eff_max_steps = int(
                schedule_stats.get(
                    "schedule/effective_max_steps",
                    int(cfg.task.task.max_episode_steps),
                )
            )
            eff_far_dist = float(
                schedule_stats.get(
                    "schedule/effective_far_dist",
                    float(cfg.task.episode_generation.far_dist),
                )
            )
            metrics: Dict[str, float] = {
                **schedule_stats,
                **rollout_stats,
                **train_stats,
                "perf/sps": sps,
                "perf/rollout_sec": roll_dt,
                "perf/update_sec": upd_dt,
                "perf/elapsed_sec": time.perf_counter() - train_start,
                "progress/env_steps": float(env_steps),
                "progress/update": float(update_num),
            }
            if recent_succ:
                metrics["rollout/sr100"] = float(np.mean(recent_succ))
                metrics["rollout/spl100"] = float(np.mean(recent_spl))
                metrics["rollout/ret100"] = float(np.mean(recent_ret))
                metrics["rollout/len100"] = float(np.mean(recent_len))

            if update_num % log_every == 0 or is_last_update:
                ts = datetime.now().strftime("%H:%M:%S")
                sr_str = f"{metrics['rollout/sr100']:.3f}" if "rollout/sr100" in metrics else "n/a"
                spl_str = f"{metrics['rollout/spl100']:.3f}" if "rollout/spl100" in metrics else "n/a"
                ret_str = f"{metrics['rollout/ret100']:+.2f}" if "rollout/ret100" in metrics else "n/a"
                len_str = f"{metrics['rollout/len100']:.1f}" if "rollout/len100" in metrics else "n/a"
                print(
                    f"{ts} | [upd {update_num:05d}/{target_update_num:05d} | steps {env_steps:9d} | {sps:6.1f} SPS] "
                    f"pi={metrics['train/policy_loss']:.4f} vf={metrics['train/value_loss']:.4f} "
                    f"ent={metrics['train/entropy']:.3f} kl={metrics['train/approx_kl']:.4f} "
                    f"ep_rew={ret_str} avg_steps={len_str} max_steps={eff_max_steps} far={eff_far_dist:.1f}m "
                    f"sr100={sr_str} spl100={spl_str}"
                )
                for a_idx, a_name in enumerate(action_names):
                    cnt_a = int(win_act_counts[a_idx])
                    mean_r = (win_act_rew_sum[a_idx] / cnt_a) if cnt_a > 0 else 0.0
                    metrics[f"action/{a_name}/count"] = float(cnt_a)
                    metrics[f"action/{a_name}/mean_reward"] = float(mean_r)
                    print(
                        f"{ts} |   action={a_name:<12s} count={cnt_a:6d} mean_reward={mean_r:+.4f}"
                    )
                win_act_counts.fill(0)
                win_act_rew_sum.fill(0.0)
                if wb_run is not None:
                    wb_run.log(metrics, step=env_steps)

            if eval_every > 0 and (update_num % eval_every == 0 or is_last_update):
                eval_results, eval_missing = evaluate_all_datasets(
                    policy=policy,
                    backbones=backbones,
                    cfg=cfg,
                    device=device,
                    datasets=datasets,
                    split="val",
                )
                if eval_missing:
                    print(f"[EVAL] Missing val datasets: {eval_missing}")
                val_spls = []
                eval_log: Dict[str, float] = {}
                for ds_name, res in eval_results.items():
                    val_spls.append(res["habitat_spl"])
                    eval_log[f"eval/{ds_name}/success"] = res["habitat_success"]
                    eval_log[f"eval/{ds_name}/spl"] = res["habitat_spl"]
                    eval_log[f"eval/{ds_name}/custom_spl"] = res["custom_spl"]
                    eval_log[f"eval/{ds_name}/max_spl_diff"] = res["max_spl_diff"]
                    print(
                        f"  [EVAL {ds_name}] eps={int(res['num_episodes'])} "
                        f"succ={res['habitat_success']:.3f} (custom={res['custom_success']:.3f}) "
                        f"spl={res['habitat_spl']:.3f} (custom={res['custom_spl']:.3f}, "
                        f"max_diff={res['max_spl_diff']:.2e})"
                    )
                if wb_run is not None and eval_log:
                    wb_run.log(eval_log, step=env_steps)

                mean_val_spl = float(np.mean(val_spls)) if val_spls else -1.0
                if mean_val_spl > best_val_spl:
                    best_val_spl = mean_val_spl
                    save_checkpoint(
                        checkpoint_dir=ckpt_dir,
                        policy=policy,
                        optimizer=trainer.optimizer,
                        scaler=trainer.scaler,
                        env_steps=env_steps,
                        update_idx=update_num,
                        cfg=cfg,
                        keep_last_k=keep_last_k,
                        extra={"best_val_spl": best_val_spl},
                        is_best=True,
                        save_rolling=False,
                    )

            crossed_milestone = (
                milestone_every_steps > 0
                and (env_steps // milestone_every_steps) > (prev_env_steps // milestone_every_steps)
            )
            milestone_tag = None
            if crossed_milestone:
                m_steps = (env_steps // milestone_every_steps) * milestone_every_steps
                milestone_tag = (
                    f"{m_steps // 1000}k" if m_steps % 1000 == 0 else str(m_steps)
                )

            do_rolling_save = save_every > 0 and (
                update_num % save_every == 0 or is_last_update
            )
            if do_rolling_save or crossed_milestone:
                saved = save_checkpoint(
                    checkpoint_dir=ckpt_dir,
                    policy=policy,
                    optimizer=trainer.optimizer,
                    scaler=trainer.scaler,
                    env_steps=env_steps,
                    update_idx=update_num,
                    cfg=cfg,
                    keep_last_k=keep_last_k,
                    milestone_tag=milestone_tag,
                    save_rolling=do_rolling_save,
                )
                label = "MILESTONE CKPT" if crossed_milestone else "CKPT"
                print(f"  [{label}] Saved trainable weights -> {saved}")

    if wb_run is not None:
        wb_run.finish()
    print("\nTraining finished cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Milestone 4 tests: PPO update (Option A & Option B), frozen backbone invariance, checkpoint/resume."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from see2seek.config import load_config
from see2seek.data.episodes import discover_scenes
from see2seek.envs.vec_env import VectorizedImageNavEnv
from see2seek.models import FrozenBackbones, ImageNavPolicy, resolve_device
from see2seek.rl.buffer import RolloutBuffer
from see2seek.rl.checkpoint import load_checkpoint, save_checkpoint
from see2seek.rl.ppo import PPOTrainer


class TestPPOTrainAndCheckpoint(unittest.TestCase):
    def _run_short_ppo_loop(self, storage_mode: str) -> None:
        cfg = load_config(
            profile_path=REPO_ROOT / "configs/profiles/laptop_debug.yaml",
            overrides=[
                "ppo.num_envs=1",
                "ppo.num_steps=8",
                "ppo.ppo.seq_chunk_len=8",
                "ppo.ppo.num_mini_batches=1",
                "ppo.ppo.ppo_epochs=2",
                f"ppo.buffer.storage_mode={storage_mode}",
                "ppo.ppo.use_amp=false",
            ],
        )
        if not discover_scenes(cfg.task, "hm3d"):
            self.skipTest("Missing HM3D scenes for PPO training test")

        torch.manual_seed(123)
        device = resolve_device(str(cfg.model.device))
        backbones = FrozenBackbones(cfg.model, device=device)
        policy = ImageNavPolicy(cfg.model).to(device)
        trainer = PPOTrainer(policy=policy, backbones=backbones, cfg=cfg, device=device)

        # Snapshot frozen backbone weights and trainable weights BEFORE update
        dino_before = next(backbones.dinov2.parameters()).detach().clone()
        clip_before = next(backbones.clip.parameters()).detach().clone()
        actor_out = policy.actor[-1] if isinstance(policy.actor, torch.nn.Sequential) else policy.actor
        actor_before = actor_out.weight.detach().clone()
        cnn_before = policy.fusion.spatial_cnn.conv[0].weight.detach().clone()
        goal_head_before = policy.fusion.goal_head.linear.weight.detach().clone()

        buffer = RolloutBuffer(
            num_steps=int(cfg.ppo.num_steps),
            num_envs=int(cfg.ppo.num_envs),
            model_cfg=cfg.model,
            task_cfg=cfg.task,
            buffer_cfg=cfg.ppo.buffer,
        )

        with VectorizedImageNavEnv(
            task_cfg=cfg.task,
            num_envs=1,
            split="train",
            datasets=["hm3d"],
            use_threaded=True,
        ) as vec_env:
            state = trainer.init_rollout_state(vec_env)
            roll_stats = trainer.collect_rollout(vec_env, buffer, state)
            train_stats = trainer.update(buffer, update_idx=0, total_updates=5)

        self.assertIn("rollout/mean_step_reward", roll_stats)
        self.assertTrue(torch.isfinite(torch.tensor(train_stats["train/policy_loss"])))
        self.assertTrue(torch.isfinite(torch.tensor(train_stats["train/value_loss"])))
        # First minibatch before first optimizer step must have PPO ratio ~ 1.0
        self.assertLess(train_stats["train/first_ratio_err"], 1e-3)

        # Frozen backbones must be BIT-FOR-BIT unchanged
        dino_after = next(backbones.dinov2.parameters()).detach()
        clip_after = next(backbones.clip.parameters()).detach()
        self.assertTrue(torch.equal(dino_before, dino_after), "DINOv2 weights changed!")
        self.assertTrue(torch.equal(clip_before, clip_after), "CLIP weights changed!")

        # Trainable weights MUST have updated
        self.assertFalse(
            torch.equal(actor_before, actor_out.weight.detach()),
            "Actor weights did not update!",
        )
        self.assertFalse(
            torch.equal(cnn_before, policy.fusion.spatial_cnn.conv[0].weight.detach()),
            "Spatial CNN weights did not update!",
        )
        self.assertFalse(
            torch.equal(goal_head_before, policy.fusion.goal_head.linear.weight.detach()),
            "GoalHead weights did not update!",
        )

        # Checkpoint must save ONLY trainable weights and resume cleanly
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = save_checkpoint(
                checkpoint_dir=tmpdir,
                policy=policy,
                optimizer=trainer.optimizer,
                scaler=trainer.scaler,
                env_steps=8,
                update_idx=1,
                cfg=cfg,
            )
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd_keys = list(payload["policy_state_dict"].keys())
            self.assertFalse(any("dinov2" in k or "clip" in k for k in sd_keys))
            # Check checkpoint size is small (trainable only, ~18 MB vs >700 MB with backbones)
            self.assertLess(ckpt_path.stat().st_size, 100 * 1024 * 1024)

            policy_resumed = ImageNavPolicy(cfg.model).to(device)
            meta = load_checkpoint(ckpt_path, policy=policy_resumed, map_location=device)
            self.assertEqual(meta["env_steps"], 8)
            self.assertEqual(meta["update_idx"], 1)
            for k, v in policy.state_dict().items():
                self.assertTrue(
                    torch.equal(v, policy_resumed.state_dict()[k]),
                    f"Resumed param mismatch at {k}",
                )

    def test_ppo_option_a_features_and_checkpoint(self) -> None:
        self._run_short_ppo_loop("features")

    def test_ppo_option_b_images_and_checkpoint(self) -> None:
        self._run_short_ppo_loop("images")

    def test_milestone_checkpoints_preserved_while_rolling_pruned(self) -> None:
        """Verify permanent 500k milestone checkpoints survive keep_last_k rolling pruning."""
        cfg = load_config()
        policy = ImageNavPolicy(cfg.model)
        opt = torch.optim.Adam(policy.parameters(), lr=1e-4)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            milestone_every = 500_000
            prev_steps = 0
            # Simulate 10 rolling saves across 100k .. 1.0M steps
            for upd in range(1, 11):
                steps = upd * 100_000
                crossed = (steps // milestone_every) > (prev_steps // milestone_every)
                m_tag = f"{(steps // milestone_every) * (milestone_every // 1000)}k" if crossed else None
                save_checkpoint(
                    checkpoint_dir=tmp,
                    policy=policy,
                    optimizer=opt,
                    env_steps=steps,
                    update_idx=upd,
                    cfg=cfg,
                    keep_last_k=5,
                    is_best=(upd == 3),
                    milestone_tag=m_tag,
                    save_rolling=True,
                )
                prev_steps = steps

            rolling = sorted(p.name for p in tmp.glob("ckpt_update_*.pt"))
            milestones = sorted(p.name for p in tmp.glob("milestone_*.pt"))
            self.assertEqual(len(rolling), 5)
            self.assertEqual(rolling[0], "ckpt_update_000006_steps_600000.pt")
            self.assertEqual(rolling[-1], "ckpt_update_000010_steps_1000000.pt")
            self.assertEqual(
                milestones,
                ["milestone_1000k_steps_1000000.pt", "milestone_500k_steps_500000.pt"],
            )
            self.assertTrue((tmp / "latest.pt").is_file())
            self.assertTrue((tmp / "best.pt").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)

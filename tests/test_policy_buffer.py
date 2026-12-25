"""Milestone 2 unit tests: GRU policy, hidden-state resets, GAE, and Option A/B RolloutBuffer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from see2seek.config import load_config
from see2seek.models.policy import ImageNavPolicy
from see2seek.rl.buffer import RolloutBuffer


class TestImageNavPolicyAndBuffer(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.cfg = load_config()
        self.device = torch.device("cpu")
        self.policy = ImageNavPolicy(self.cfg.model).to(self.device)

    def _random_features(self, B: int):
        patches = torch.randn(B, 16, 16, 768, device=self.device)
        cls_tok = torch.randn(B, 768, device=self.device)
        goal = torch.nn.functional.normalize(torch.randn(B, 512, device=self.device), dim=-1)
        return patches, cls_tok, goal

    def test_hidden_state_resets_at_episode_boundary(self) -> None:
        B = 3
        patches, cls_tok, goal = self._random_features(B)
        prev_act = torch.full((B,), 4, dtype=torch.long, device=self.device)
        non_zero_h = torch.randn(2, B, 512, device=self.device)
        zero_h = torch.zeros_like(non_zero_h)

        # Mask = 0 should produce identical output regardless of incoming hidden state
        masks_zero = torch.zeros(B, device=self.device)
        out_from_nonzero = self.policy.act(
            patches, cls_tok, goal, prev_act, non_zero_h, masks_zero, deterministic=True
        )
        out_from_zero = self.policy.act(
            patches, cls_tok, goal, prev_act, zero_h, masks_zero, deterministic=True
        )
        self.assertTrue(torch.allclose(out_from_nonzero.values, out_from_zero.values, atol=1e-6))
        self.assertTrue(
            torch.allclose(out_from_nonzero.next_hidden, out_from_zero.next_hidden, atol=1e-6)
        )

    def test_rollout_vs_evaluate_exact_ratio_unity_option_a(self) -> None:
        """Verify rollout log_probs & values match evaluate_actions() with ratio == 1.0."""
        T, N = 16, 2
        buf_cfg = OmegaConf.create(
            {
                "storage_mode": "features",
                "feature_dtype": "float32",  # fp32 for strict 1e-5 parity check
                "deduplicate_goals": True,
                "device": "cpu",
            }
        )
        buf = RolloutBuffer(T, N, self.cfg.model, self.cfg.task, buf_cfg)
        h = self.policy.init_hidden(N, self.device)
        masks = torch.zeros(N, device=self.device)
        prev_actions = torch.full((N,), 4, dtype=torch.long, device=self.device)

        for t in range(T):
            patches, cls_tok, goal = self._random_features(N)
            step_out = self.policy.act(patches, cls_tok, goal, prev_actions, h, masks)
            # Trigger mid-rollout episode resets on different envs and steps
            dones = torch.tensor(
                [1.0 if t in (4, 11) else 0.0, 1.0 if t == 7 else 0.0],
                device=self.device,
            )
            rewards = torch.randn(N, device=self.device)

            buf.add(
                prev_actions=prev_actions,
                actions=step_out.actions,
                log_probs=step_out.log_probs,
                values=step_out.values,
                rewards=rewards,
                masks=masks,
                dones=dones,
                hidden_state=h,
                patch_tokens=patches,
                cls_tokens=cls_tok,
                clip_goals=goal,
            )
            h = step_out.next_hidden
            masks = 1.0 - dones
            prev_actions = torch.where(
                dones > 0.5,
                torch.full_like(step_out.actions, 4),
                step_out.actions,
            )

        last_vals = torch.zeros(N, device=self.device)
        buf.compute_returns_and_advantages(last_vals, gamma=0.99, gae_lambda=0.95)

        for chunk_len in (16, 8, 4):
            for mb in buf.iter_minibatches(
                num_mini_batches=2,
                seq_chunk_len=chunk_len,
                target_device=self.device,
                normalize_advantage=True,
                shuffle=False,
            ):
                new_lp, ent, new_val, _ = self.policy.evaluate_actions(
                    patch_tokens=mb.patch_tokens,
                    cls_token=mb.cls_tokens,
                    clip_goal=mb.clip_goals,
                    prev_actions=mb.prev_actions,
                    actions=mb.actions,
                    hidden_state=mb.init_hidden,
                    masks=mb.masks,
                )
                ratio = torch.exp(new_lp - mb.old_log_probs)
                self.assertLess((ratio - 1.0).abs().max().item(), 1e-5)
                self.assertLess((new_val - mb.old_values).abs().max().item(), 1e-5)
                self.assertTrue(torch.isfinite(ent).all())

    def test_buffer_option_b_deduplicated_and_full(self) -> None:
        T, N = 8, 2
        for dedup in (True, False):
            buf_cfg = OmegaConf.create(
                {
                    "storage_mode": "images",
                    "feature_dtype": "float16",
                    "deduplicate_goals": dedup,
                    "device": "cpu",
                }
            )
            buf = RolloutBuffer(T, N, self.cfg.model, self.cfg.task, buf_cfg)
            goal0 = np.full((N, 224, 224, 3), 10, dtype=np.uint8)
            goal1 = np.full((N, 224, 224, 3), 77, dtype=np.uint8)
            for t in range(T):
                rgb = np.full((N, 224, 224, 3), t, dtype=np.uint8)
                cur_goal = goal0 if t < 4 else goal1
                masks = torch.tensor([0.0 if t in (0, 4) else 1.0] * N)
                dones = torch.tensor([1.0 if t == 3 else 0.0] * N)
                buf.add(
                    prev_actions=torch.zeros(N, dtype=torch.long),
                    actions=torch.zeros(N, dtype=torch.long),
                    log_probs=torch.zeros(N),
                    values=torch.zeros(N),
                    rewards=torch.ones(N),
                    masks=masks,
                    dones=dones,
                    hidden_state=torch.zeros(2, N, 512),
                    rgb=rgb,
                    goal_rgb=cur_goal,
                )
            buf.compute_returns_and_advantages(torch.zeros(N), gamma=0.99, gae_lambda=0.95)
            mbs = list(
                buf.iter_minibatches(
                    num_mini_batches=1,
                    seq_chunk_len=8,
                    target_device=self.device,
                    shuffle=False,
                )
            )
            self.assertEqual(len(mbs), 1)
            mb = mbs[0]
            self.assertEqual(tuple(mb.rgb.shape), (8, 2, 224, 224, 3))
            self.assertEqual(tuple(mb.goal_rgb.shape), (8, 2, 224, 224, 3))
            self.assertEqual(int(mb.goal_rgb[0, 0, 0, 0, 0]), 10)
            self.assertEqual(int(mb.goal_rgb[4, 0, 0, 0, 0]), 77)
            mem = buf.memory_bytes()
            self.assertGreater(mem["total_bytes"], 0)

    def test_gae_hand_calculation(self) -> None:
        T, N = 3, 1
        buf_cfg = OmegaConf.create(
            {"storage_mode": "features", "feature_dtype": "float16", "device": "cpu"}
        )
        buf = RolloutBuffer(T, N, self.cfg.model, self.cfg.task, buf_cfg)
        rewards = [1.0, 2.0, 3.0]
        values = [0.5, 1.0, 1.5]
        dones = [0.0, 1.0, 0.0]
        patches = torch.zeros(1, 16, 16, 768)
        cls_t = torch.zeros(1, 768)
        goal = torch.zeros(1, 512)

        for t in range(T):
            buf.add(
                prev_actions=torch.tensor([4]),
                actions=torch.tensor([0]),
                log_probs=torch.tensor([-1.0]),
                values=torch.tensor([values[t]]),
                rewards=torch.tensor([rewards[t]]),
                masks=torch.tensor([0.0 if t in (0, 2) else 1.0]),
                dones=torch.tensor([dones[t]]),
                hidden_state=torch.zeros(2, 1, 512),
                patch_tokens=patches,
                cls_tokens=cls_t,
                clip_goals=goal,
            )

        gamma, lam = 0.9, 0.8
        last_val = 2.0
        buf.compute_returns_and_advantages(torch.tensor([last_val]), gamma=gamma, gae_lambda=lam)

        # Expected backward GAE:
        # t=2 (done=0): delta2 = 3.0 + 0.9*2.0 - 1.5 = 3.3 -> gae2 = 3.3
        # t=1 (done=1): delta1 = 2.0 + 0 - 1.0 = 1.0 -> gae1 = 1.0 (reset because done=1)
        # t=0 (done=0): delta0 = 1.0 + 0.9*1.0 - 0.5 = 1.4 -> gae0 = 1.4 + 0.9*0.8*1.0 = 2.12
        expected_adv = [2.12, 1.0, 3.3]
        for t, exp in enumerate(expected_adv):
            self.assertAlmostEqual(float(buf.advantages[t, 0]), exp, places=5)
            self.assertAlmostEqual(float(buf.returns[t, 0]), exp + values[t], places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)

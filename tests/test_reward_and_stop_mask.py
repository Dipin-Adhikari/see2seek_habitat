"""Unit & integration tests for RoboTHOR-matched reward shaping (no rotation penalty) and 20-step stop mask."""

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
from see2seek.data.episodes import find_first_scene
from see2seek.envs.habitat_env import HabitatImageNavEnv
from see2seek.envs.vec_env import VectorizedImageNavEnv
from see2seek.models.policy import ImageNavPolicy, build_action_mask
from see2seek.rl.buffer import RolloutBuffer


class TestStopMaskAndPolicyRatio(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.cfg = load_config()
        self.device = torch.device("cpu")
        self.policy = ImageNavPolicy(self.cfg.model).to(self.device)

    def test_stop_masked_for_first_20_steps_even_with_huge_stop_logit(self) -> None:
        """Even if Stop logit is +1000, Stop must be masked for episode_steps 0..19 and allowed at 20."""
        actor_out = self.policy.actor[-1] if isinstance(self.policy.actor, torch.nn.Sequential) else self.policy.actor
        with torch.no_grad():
            actor_out.bias.zero_()
            actor_out.weight.zero_()
            actor_out.bias[3] = 1000.0  # force huge preference for stop

        B = 2
        patches = torch.randn(B, 16, 16, 768)
        cls_tok = torch.randn(B, 768)
        goal = torch.nn.functional.normalize(torch.randn(B, 512), dim=-1)
        prev_act = torch.full((B,), 4, dtype=torch.long)
        h = self.policy.init_hidden(B, self.device)
        masks = torch.ones(B)

        # Steps 0..19: stop MUST NOT be selected (stochastic or deterministic)
        for step_num in range(20):
            ep_steps = torch.full((B,), step_num, dtype=torch.long)
            act_masks = build_action_mask(ep_steps, num_actions=4, stop_action_id=3, min_steps_before_stop=20)
            self.assertFalse(bool(act_masks[:, 3].any()))
            out_stoch = self.policy.act(
                patches, cls_tok, goal, prev_act, h, masks, deterministic=False, action_masks=act_masks
            )
            out_det = self.policy.act(
                patches, cls_tok, goal, prev_act, h, masks, deterministic=True, action_masks=act_masks
            )
            self.assertTrue(bool((out_stoch.actions != 3).all()), f"Stop sampled at step {step_num}")
            self.assertTrue(bool((out_det.actions != 3).all()), f"Stop argmaxed at step {step_num}")

        # Step 20: stop is unmasked and MUST now be selected
        ep_steps_20 = torch.full((B,), 20, dtype=torch.long)
        act_masks_20 = build_action_mask(ep_steps_20, num_actions=4, stop_action_id=3, min_steps_before_stop=20)
        self.assertTrue(bool(act_masks_20[:, 3].all()))
        out_20 = self.policy.act(
            patches, cls_tok, goal, prev_act, h, masks, deterministic=True, action_masks=act_masks_20
        )
        self.assertTrue(bool((out_20.actions == 3).all()))

    def test_stop_mask_safe_under_cuda_amp_autocast(self) -> None:
        """Ensure action_masks masking does not overflow float16 under torch.amp.autocast."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        dev = torch.device("cuda")
        pol = ImageNavPolicy(self.cfg.model).to(dev)
        patches = torch.randn(4, 2, 16, 16, 768, device=dev)
        cls_tok = torch.randn(4, 2, 768, device=dev)
        goal = torch.nn.functional.normalize(torch.randn(4, 2, 512, device=dev), dim=-1)
        prev_act = torch.full((4, 2), 4, dtype=torch.long, device=dev)
        actions = torch.zeros(4, 2, dtype=torch.long, device=dev)
        h = pol.init_hidden(2, dev)
        masks = torch.ones(4, 2, device=dev)
        act_masks = build_action_mask(
            torch.zeros(4, 2, dtype=torch.long, device=dev),
            num_actions=4,
            stop_action_id=3,
            min_steps_before_stop=20,
        )
        with torch.amp.autocast(device_type="cuda", enabled=True):
            lp, ent, val, _ = pol.evaluate_actions(
                patches, cls_tok, goal, prev_act, actions, h, masks, action_masks=act_masks
            )
        self.assertTrue(torch.isfinite(lp).all())
        self.assertTrue(torch.isfinite(ent).all())
        self.assertTrue(torch.isfinite(val).all())

    def test_rollout_vs_evaluate_ratio_unity_with_stop_mask(self) -> None:
        """PPO ratio must remain 1.00000 when stop is masked for steps 0..19 and unmasked from step 20."""
        T, N = 24, 2
        buf_cfg = OmegaConf.create(
            {"storage_mode": "features", "feature_dtype": "float32", "device": "cpu"}
        )
        buf = RolloutBuffer(T, N, self.cfg.model, self.cfg.task, buf_cfg)
        h = self.policy.init_hidden(N, self.device)
        masks = torch.zeros(N)
        prev_actions = torch.full((N,), 4, dtype=torch.long)
        ep_steps = torch.zeros(N, dtype=torch.long)

        for t in range(T):
            patches = torch.randn(N, 16, 16, 768)
            cls_tok = torch.randn(N, 768)
            goal = torch.nn.functional.normalize(torch.randn(N, 512), dim=-1)
            act_masks = build_action_mask(ep_steps, num_actions=4, stop_action_id=3, min_steps_before_stop=20)
            out = self.policy.act(
                patches, cls_tok, goal, prev_actions, h, masks, action_masks=act_masks
            )
            if t < 20:
                self.assertTrue(bool((out.actions != 3).all()))
            dones = torch.zeros(N)
            buf.add(
                prev_actions=prev_actions,
                actions=out.actions,
                log_probs=out.log_probs,
                values=out.values,
                rewards=torch.zeros(N),
                masks=masks,
                dones=dones,
                hidden_state=h,
                action_masks=act_masks,
                patch_tokens=patches,
                cls_tokens=cls_tok,
                clip_goals=goal,
            )
            h = out.next_hidden
            masks = 1.0 - dones
            prev_actions = out.actions
            ep_steps = ep_steps + 1

        buf.compute_returns_and_advantages(torch.zeros(N), gamma=0.99, gae_lambda=0.95)
        for mb in buf.iter_minibatches(
            num_mini_batches=1, seq_chunk_len=24, target_device=self.device, shuffle=False
        ):
            new_lp, _, new_v, _ = self.policy.evaluate_actions(
                patch_tokens=mb.patch_tokens,
                cls_token=mb.cls_tokens,
                clip_goal=mb.clip_goals,
                prev_actions=mb.prev_actions,
                actions=mb.actions,
                hidden_state=mb.init_hidden,
                masks=mb.masks,
                action_masks=mb.action_masks,
            )
            ratio = torch.exp(new_lp - mb.old_log_probs)
            self.assertLess((ratio - 1.0).abs().max().item(), 1e-5)
            self.assertLess((new_v - mb.old_values).abs().max().item(), 1e-5)


class TestHabitatRewardFunction(unittest.TestCase):
    def test_no_rotation_penalty_shaped_stop_and_timeout(self) -> None:
        cfg = load_config()
        scene = find_first_scene(cfg.task, "hm3d")
        if scene is None:
            self.skipTest("Missing HM3D scene")

        with HabitatImageNavEnv(cfg.task, scene_path=scene) as env:
            env.reset()
            # Turn left in place (dist > 1m, same cell) -> MUST equal slack_reward (-0.005), NO rotation penalty
            _, rew_turn, done_turn, info_turn = env.step(1)
            self.assertFalse(done_turn)
            if info_turn["distance_to_goal"] > 1.0:
                self.assertAlmostEqual(rew_turn, -0.005, places=5)

            # Failed stop far from goal -> shaped_stop penalty in [-0.5, 0]
            _, rew_stop, done_stop, info_stop = env.step(3)
            self.assertTrue(done_stop)
            self.assertEqual(info_stop["success"], 0.0)
            expected_ratio = min(max(info_stop["distance_to_goal"] - 1.0, 0.0) / 4.0, 1.0)
            self.assertAlmostEqual(rew_stop, -0.5 * expected_ratio, places=5)

            # Curriculum timeout test: set_max_steps(3) -> 3 turns ends episode with timeout_penalty (-2.0)
            env.set_max_steps(3)
            env.reset()
            for step_i in range(3):
                _, rew_t, done_t, info_t = env.step(2)
            self.assertTrue(done_t)
            self.assertTrue(info_t["timed_out"])
            if info_t["distance_to_goal"] > 1.0:
                self.assertAlmostEqual(rew_t, -0.005 + (-2.0), places=5)

    def test_vec_env_schedule_broadcast(self) -> None:
        cfg = load_config()
        if find_first_scene(cfg.task, "hm3d") is None:
            self.skipTest("Missing HM3D scene")

        with VectorizedImageNavEnv(
            task_cfg=cfg.task,
            num_envs=1,
            split="train",
            datasets=["hm3d"],
            use_threaded=True,
        ) as vec_env:
            vec_env.set_max_steps(4)
            vec_env.set_exploration_bonus(0.05)
            vec_env.set_far_dist(4.5)
            vec_env.reset()
            done_seen = False
            for _ in range(4):
                _, _, dones, infos = vec_env.step([1])
                if dones[0]:
                    done_seen = True
                    self.assertTrue(infos[0]["timed_out"])
            self.assertTrue(done_seen)

    def test_far_dist_curriculum_and_eval_override(self) -> None:
        """Verify far_dist curriculum bounds train episodes and is disabled in eval."""
        cfg = load_config()
        scene = find_first_scene(cfg.task, "hm3d")
        if scene is None:
            self.skipTest("Missing HM3D scene")

        # Train env starts at start_far_dist (3.5m)
        with HabitatImageNavEnv(cfg.task, scene_path=scene, is_eval=False) as train_env:
            self.assertAlmostEqual(train_env._effective_far_dist, 3.5, places=5)
            dists = [float(ep.info["geodesic_distance"]) for ep in train_env._env.episodes]
            self.assertGreater(len(dists), 0)
            self.assertLessEqual(max(dists), 3.5 + 1e-4)

            # Raising far_dist by >= resample_delta triggers episode resample on next reset
            train_env.set_far_dist(8.0)
            self.assertTrue(train_env._needs_episode_resample)
            train_env.reset()
            self.assertFalse(train_env._needs_episode_resample)
            self.assertAlmostEqual(train_env._sampled_far_dist, 8.0, places=5)

        # Eval env ignores far_dist curriculum and uses eval_num_episodes_per_scene (5)
        with HabitatImageNavEnv(cfg.task, scene_path=scene, is_eval=True) as eval_env:
            self.assertAlmostEqual(eval_env._effective_far_dist, 10.0, places=5)
            self.assertEqual(eval_env.number_of_episodes, int(cfg.task.episode_generation.eval_num_episodes_per_scene))
            eval_env.set_far_dist(2.0)
            self.assertAlmostEqual(eval_env._effective_far_dist, 10.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)

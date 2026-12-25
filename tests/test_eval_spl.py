"""Milestone 5 tests: independent Success/SPL math and real Habitat val SPL cross-check."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from see2seek.config import load_config
from see2seek.data.episodes import discover_scenes
from see2seek.envs.habitat_env import HabitatImageNavEnv
from see2seek.models import FrozenBackbones, ImageNavPolicy, resolve_device
from see2seek.rl.evaluator import evaluate_dataset
from see2seek.rl.metrics import EpisodeMetricsAggregator, compute_spl, compute_success


class TestMetricsAndEvalCrossCheck(unittest.TestCase):
    def test_custom_success_and_spl_formulas(self) -> None:
        # Stop within 1.0 m -> success 1.0
        self.assertEqual(compute_success(True, 0.75, 1.0), 1.0)
        # Stop at >= 1.0 m -> failure
        self.assertEqual(compute_success(True, 1.0, 1.0), 0.0)
        # Never called stop even when close -> failure
        self.assertEqual(compute_success(False, 0.1, 1.0), 0.0)

        # SPL = S * l / max(p, l)
        self.assertAlmostEqual(compute_spl(1.0, shortest_path_length=4.0, agent_path_length=5.0), 0.8)
        self.assertAlmostEqual(compute_spl(1.0, shortest_path_length=4.0, agent_path_length=3.5), 1.0)
        self.assertAlmostEqual(compute_spl(0.0, shortest_path_length=4.0, agent_path_length=4.0), 0.0)
        self.assertAlmostEqual(compute_spl(1.0, shortest_path_length=0.0, agent_path_length=0.0), 1.0)

    def test_habitat_spl_crosscheck_including_successful_stop(self) -> None:
        """Cross-check Habitat's Success & SPL vs our independent implementation on real episodes."""
        cfg = load_config(
            profile_path=REPO_ROOT / "configs/profiles/laptop_debug.yaml",
            overrides=["task.task.max_episode_steps=20"],
        )
        scenes = discover_scenes(cfg.task, "hm3d")
        if not scenes:
            self.skipTest("Missing HM3D scenes")

        # Run 3 episodes with stochastic/eval loop AND verify 100% agreement on every episode
        device = resolve_device(str(cfg.model.device))
        backbones = FrozenBackbones(cfg.model, device=device)
        policy = ImageNavPolicy(cfg.model).to(device)

        summary = evaluate_dataset(
            policy=policy,
            backbones=backbones,
            cfg=cfg,
            dataset_name="hm3d",
            num_episodes=3,
            device=device,
            deterministic=False,
            num_eval_envs=1,
            split="val",
        )
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(summary["num_episodes"], 3)
        self.assertLess(summary["max_success_diff"], 1e-6)
        self.assertLess(summary["max_spl_diff"], 1e-4)

    def test_habitat_spl_crosscheck_guaranteed_success_case(self) -> None:
        """Force an episode with success_distance large enough to trigger success=1.0 and verify SPL."""
        cfg = load_config(
            overrides=[
                "task.task.success_distance=20.0",  # guarantees stop is within threshold
                "task.task.max_episode_steps=15",
            ]
        )
        scenes = discover_scenes(cfg.task, "hm3d")
        if not scenes:
            self.skipTest("Missing HM3D scenes")

        agg = EpisodeMetricsAggregator(success_distance=20.0)
        with HabitatImageNavEnv(cfg.task, scene_path=scenes[0], dataset_name="hm3d") as env:
            env.reset()
            # Take a few move_forward / turn actions, then call stop (action 3)
            for act in [0, 0, 1, 0, 0, 2, 0, 3]:
                _, _, done, info = env.step(act)
                if done:
                    agg.add_from_info(info)
                    break

        summary = agg.summarize()
        self.assertEqual(summary["num_episodes"], 1)
        self.assertEqual(summary["habitat_success"], 1.0)
        self.assertEqual(summary["custom_success"], 1.0)
        self.assertGreater(summary["habitat_spl"], 0.0)
        self.assertLess(summary["max_spl_diff"], 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Milestone 3 tests: train/val disjoint scene splits and Habitat VectorEnv parallel stepping."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from see2seek.config import load_config
from see2seek.data.episodes import discover_scenes
from see2seek.data.splits import split_scene_files
from see2seek.envs.vec_env import VectorizedImageNavEnv


class TestSplitsAndVectorEnv(unittest.TestCase):
    def test_train_val_scene_splits_are_disjoint(self) -> None:
        fake_explicit = [
            Path("/data/hm3d/train/s1/s1.glb"),
            Path("/data/hm3d/train/s2/s2.glb"),
            Path("/data/hm3d/val/s3/s3.glb"),
        ]
        tr = split_scene_files(fake_explicit, "train")
        va = split_scene_files(fake_explicit, "val")
        self.assertEqual(len(tr), 2)
        self.assertEqual(len(va), 1)
        self.assertEqual(set(tr).intersection(set(va)), set())

        cfg = load_config()
        hm3d_scenes = discover_scenes(cfg.task, "hm3d")
        if len(hm3d_scenes) >= 2:
            tr_local = split_scene_files(hm3d_scenes, "train")
            va_local = split_scene_files(hm3d_scenes, "val")
            self.assertGreater(len(tr_local), 0)
            self.assertGreater(len(va_local), 0)
            self.assertEqual(set(tr_local).intersection(set(va_local)), set())

    def test_vectorized_env_parallel_stepping_and_autoreset(self) -> None:
        cfg = load_config()
        if not discover_scenes(cfg.task, "hm3d"):
            self.skipTest("No HM3D scenes available")

        # Test 2 parallel Habitat VectorEnv workers on disjoint scenes
        with VectorizedImageNavEnv(
            task_cfg=cfg.task,
            num_envs=2,
            split="train",
            datasets=["hm3d"],
            use_threaded=False,
            multiprocessing_start_method="spawn",
        ) as vec_env:
            obs = vec_env.reset()
            self.assertEqual(obs["rgb"].shape, (2, 224, 224, 3))
            self.assertEqual(obs["goal_rgb"].shape, (2, 224, 224, 3))

            saw_done = False
            for step_idx in range(10):
                # Force stop on env 0 at step 3 to verify auto-reset inside VectorEnv
                actions = [3 if step_idx == 3 else 0, 1]
                obs, rewards, dones, infos = vec_env.step(actions)
                self.assertEqual(obs["rgb"].shape, (2, 224, 224, 3))
                self.assertEqual(obs["goal_rgb"].shape, (2, 224, 224, 3))
                self.assertEqual(rewards.shape, (2,))
                self.assertEqual(dones.shape, (2,))
                self.assertEqual(len(infos), 2)
                if dones[0]:
                    saw_done = True
                    self.assertTrue(infos[0]["stop_called"])
            self.assertTrue(saw_done, "Expected env 0 to terminate and auto-reset on stop action")


if __name__ == "__main__":
    unittest.main(verbosity=2)

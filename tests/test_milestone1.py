"""Milestone 1 automated verification tests (runnable via unittest or pytest)."""

from __future__ import annotations

import ast
import sys
import time
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from see2seek.config import load_config
from see2seek.data.episodes import check_dataset_availability, find_first_scene
from see2seek.envs.habitat_env import HabitatImageNavEnv


class TestArchitectureBoundariesAndConfig(unittest.TestCase):
    """Verify strict engineering rules: no simulator imports outside envs/, no hardcoded hyperparams."""

    def test_no_simulator_imports_outside_envs(self) -> None:
        forbidden = {"habitat", "habitat_sim"}
        violations = []
        for py_file in (REPO_ROOT / "see2seek").rglob("*.py"):
            rel = py_file.relative_to(REPO_ROOT)
            if rel.parts[:2] == ("see2seek", "envs"):
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in forbidden:
                            violations.append(f"{rel}:{node.lineno} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if top in forbidden:
                        violations.append(f"{rel}:{node.lineno} imports from {node.module}")

        for py_file in (REPO_ROOT / "scripts").rglob("*.py"):
            rel = py_file.relative_to(REPO_ROOT)
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] in forbidden:
                            violations.append(f"{rel}:{node.lineno} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.split(".")[0] in forbidden:
                        violations.append(f"{rel}:{node.lineno} imports from {node.module}")

        self.assertEqual(violations, [], f"Forbidden simulator imports outside see2seek/envs/: {violations}")

    def test_configs_match_specification(self) -> None:
        cfg = load_config()
        self.assertEqual(cfg.task.simulator.rgb_width, 224)
        self.assertEqual(cfg.task.simulator.rgb_height, 224)
        self.assertAlmostEqual(cfg.task.simulator.forward_step_size, 0.25)
        self.assertEqual(cfg.task.simulator.turn_angle, 30)
        self.assertAlmostEqual(cfg.task.task.success_distance, 1.0)
        self.assertEqual(
            list(cfg.task.task.actions),
            ["move_forward", "turn_left", "turn_right", "stop"],
        )
        self.assertEqual(cfg.model.dinov2.grid_size, 16)
        self.assertEqual(cfg.model.dinov2.embed_dim, 768)
        self.assertEqual(cfg.model.spatial_cnn.output_dim, 1568)
        self.assertEqual(cfg.model.cls_head.out_dim, 64)
        self.assertEqual(cfg.model.goal_head.in_dim, 512)
        self.assertEqual(cfg.model.goal_head.out_dim, 512)
        self.assertEqual(cfg.model.clip.embed_dim, 512)
        self.assertEqual(cfg.model.action_embedding.embed_dim, 32)
        self.assertEqual(cfg.model.action_embedding.num_embeddings, 5)
        self.assertEqual(cfg.model.fusion.output_dim, 2176)
        self.assertEqual(cfg.model.gru.hidden_size, 512)
        self.assertEqual(cfg.model.gru.num_layers, 2)


class TestMilestone1Env(unittest.TestCase):
    """Run Habitat 200-step random rollout on HM3D (and Gibson if available)."""

    def _run_200_step_env_test(self, dataset_name: str) -> None:
        cfg = load_config()
        scene = find_first_scene(cfg.task, dataset_name)
        if scene is None:
            status = check_dataset_availability(cfg.task, dataset_name)
            self.skipTest(f"Missing {dataset_name} scenes under {status.scenes_dir}")

        num_steps = int(cfg.task.smoke_test.num_steps)
        rng = np.random.RandomState(int(cfg.task.smoke_test.seed))
        with HabitatImageNavEnv(cfg.task, scene_path=scene) as env:
            obs = env.reset()
            self.assertEqual(obs["rgb"].shape, (224, 224, 3))
            self.assertEqual(obs["goal_rgb"].shape, (224, 224, 3))
            self.assertEqual(obs["rgb"].dtype, np.uint8)
            self.assertEqual(obs["goal_rgb"].dtype, np.uint8)

            t0 = time.perf_counter()
            for _ in range(num_steps):
                action = int(rng.randint(0, env.num_actions))
                obs, reward, done, info = env.step(action)
                self.assertEqual(obs["rgb"].shape, (224, 224, 3))
                self.assertEqual(obs["goal_rgb"].shape, (224, 224, 3))
                self.assertIsInstance(reward, float)
                self.assertIn("success", info)
                self.assertIn("spl", info)
                self.assertIn("distance_to_goal", info)
                if done:
                    obs = env.reset()
            fps = num_steps / max(time.perf_counter() - t0, 1e-9)
            self.assertGreater(fps, 0.0)

    def test_hm3d_200_steps(self) -> None:
        self._run_200_step_env_test("hm3d")

    def test_gibson_200_steps(self) -> None:
        self._run_200_step_env_test("gibson")


class TestMilestone1EncodersAndFusion(unittest.TestCase):
    """Verify frozen DINOv2 ViT-B/14, frozen CLIP ViT-B, Spatial CNN, CLS head, and 2176-d fusion."""

    def test_frozen_encoders_and_feature_heads(self) -> None:
        missing = []
        for pkg in ("torch", "timm", "open_clip", "einops"):
            try:
                __import__(pkg)
            except ImportError:
                missing.append(pkg)
        if missing:
            self.skipTest(f"Missing required ML packages in env: {', '.join(missing)}")

        import torch
        from see2seek.models import (
            FeatureFusion,
            FrozenCLIPGoalEncoder,
            FrozenDINOv2Encoder,
            resolve_device,
        )

        cfg = load_config()
        scene = find_first_scene(cfg.task, "hm3d")
        if scene is None:
            self.skipTest("Missing HM3D scene for encoder integration test")

        with HabitatImageNavEnv(cfg.task, scene_path=scene) as env:
            obs = env.reset()
            rgb = obs["rgb"]
            goal_rgb = obs["goal_rgb"]

        device = resolve_device(str(cfg.model.device))
        dinov2 = FrozenDINOv2Encoder(cfg.model.dinov2, device=device)
        clip_enc = FrozenCLIPGoalEncoder(cfg.model.clip, device=device)
        fusion = FeatureFusion(cfg.model).to(device)

        patch_tokens, cls_token = dinov2(rgb)
        clip_goal = clip_enc(goal_rgb)
        prev_action = torch.tensor(
            [int(cfg.model.action_embedding.no_action_id)],
            dtype=torch.long,
            device=device,
        )
        fused, parts = fusion(
            patch_tokens=patch_tokens,
            cls_token=cls_token,
            clip_goal=clip_goal,
            prev_actions=prev_action,
            return_parts=True,
        )

        self.assertEqual(tuple(patch_tokens.shape), (1, 16, 16, 768))
        self.assertEqual(tuple(cls_token.shape), (1, 768))
        self.assertEqual(tuple(clip_goal.shape), (1, 512))
        self.assertEqual(tuple(parts["spatial"].shape), (1, 1568))
        self.assertEqual(tuple(parts["cls"].shape), (1, 64))
        self.assertEqual(tuple(parts["goal"].shape), (1, 512))
        self.assertEqual(tuple(parts["prev_action"].shape), (1, 32))
        self.assertEqual(tuple(fused.shape), (1, 2176))
        self.assertTrue(
            torch.allclose(parts["spatial"].norm(dim=-1), torch.ones(1, device=device), atol=1e-4)
        )
        self.assertTrue(
            torch.allclose(parts["cls"].norm(dim=-1), torch.ones(1, device=device), atol=1e-4)
        )
        self.assertTrue(
            torch.allclose(parts["goal"].norm(dim=-1), torch.ones(1, device=device), atol=1e-4)
        )
        self.assertTrue(
            torch.allclose(clip_goal.float().norm(dim=-1), torch.ones(1, device=device), atol=1e-3)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

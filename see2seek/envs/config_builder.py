"""Build Habitat 0.3.3 DictConfig objects from See2Seek task.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

from omegaconf import DictConfig, OmegaConf

import habitat
from habitat.config import read_write
from habitat.config.default_structured_configs import (
    AgentConfig,
    DatasetConfig,
    DistanceToGoalMeasurementConfig,
    DistanceToGoalRewardMeasurementConfig,
    HabitatConfig,
    HabitatSimRGBSensorConfig,
    ImageGoalSensorConfig,
    MoveForwardActionConfig,
    SPLMeasurementConfig,
    StopActionConfig,
    SuccessMeasurementConfig,
    TaskConfig,
    TurnLeftActionConfig,
    TurnRightActionConfig,
)

ACTION_CONFIG_MAP = {
    "move_forward": MoveForwardActionConfig,
    "turn_left": TurnLeftActionConfig,
    "turn_right": TurnRightActionConfig,
    "stop": StopActionConfig,
}


def build_habitat_config(
    task_cfg: DictConfig,
    scene_path: Optional[Union[str, Path]] = None,
    episodes_path: Optional[Union[str, Path]] = None,
    scenes_dir: Optional[Union[str, Path]] = None,
    content_scenes: Optional[List[str]] = None,
    split: str = "train",
    seed: Optional[int] = None,
    shuffle: bool = True,
    cycle: bool = True,
) -> DictConfig:
    """Construct a Habitat 0.3.3 structured config purely from ``task_cfg``."""
    sim_cfg = task_cfg.simulator
    t_cfg = task_cfg.task

    hab_cfg: DictConfig = OmegaConf.structured(
        HabitatConfig(task=TaskConfig(type="Nav-v0"), dataset=DatasetConfig(type=""))
    )
    with read_write(hab_cfg):
        hab_cfg.seed = int(seed if seed is not None else task_cfg.seed)
        hab_cfg.environment.max_episode_steps = int(t_cfg.max_episode_steps)
        hab_cfg.environment.iterator_options.shuffle = bool(shuffle)
        hab_cfg.environment.iterator_options.cycle = bool(cycle)

        # Simulator parameters
        hab_cfg.simulator.type = "Sim-v0"
        hab_cfg.simulator.forward_step_size = float(sim_cfg.forward_step_size)
        hab_cfg.simulator.turn_angle = int(sim_cfg.turn_angle)
        hab_cfg.simulator.habitat_sim_v0.gpu_device_id = int(sim_cfg.gpu_device_id)
        hab_cfg.simulator.habitat_sim_v0.allow_sliding = bool(sim_cfg.allow_sliding)
        hab_cfg.simulator.create_renderer = bool(sim_cfg.create_renderer)
        hab_cfg.simulator.requires_textures = bool(sim_cfg.requires_textures)
        hab_cfg.simulator.step_physics = bool(sim_cfg.step_physics)
        hab_cfg.simulator.should_setup_semantic_ids = False
        hab_cfg.simulator.scene_dataset = "default"
        if scene_path is not None:
            hab_cfg.simulator.scene = str(Path(scene_path).resolve())

        # Single RGB-only agent (no depth, no GPS/compass, no pose)
        rgb_sensor = HabitatSimRGBSensorConfig(
            width=int(sim_cfg.rgb_width),
            height=int(sim_cfg.rgb_height),
            hfov=int(sim_cfg.rgb_hfov),
            position=[0.0, float(sim_cfg.sensor_height), 0.0],
        )
        agent_cfg = AgentConfig(
            height=float(sim_cfg.agent_height),
            radius=float(sim_cfg.agent_radius),
            sim_sensors={"rgb_sensor": rgb_sensor},
        )
        hab_cfg.simulator.agents = {"main_agent": agent_cfg}
        hab_cfg.simulator.agents_order = ["main_agent"]

        # ImageNav task: RGB + ImageGoalSensor, discrete actions, Success(1m) + SPL
        hab_cfg.task.type = "Nav-v0"
        hab_cfg.task.end_on_success = bool(t_cfg.end_on_success)
        hab_cfg.task.reward_measure = "distance_to_goal_reward"
        hab_cfg.task.success_measure = "spl"

        actions_dict = {}
        for act_name in t_cfg.actions:
            if act_name not in ACTION_CONFIG_MAP:
                raise ValueError(f"Unsupported action name in task config: {act_name}")
            actions_dict[act_name] = ACTION_CONFIG_MAP[act_name]()
        hab_cfg.task.actions = actions_dict

        hab_cfg.task.lab_sensors = {
            "imagegoal_sensor": ImageGoalSensorConfig(),
        }
        hab_cfg.task.measurements = {
            "distance_to_goal": DistanceToGoalMeasurementConfig(),
            "success": SuccessMeasurementConfig(
                success_distance=float(t_cfg.success_distance)
            ),
            "spl": SPLMeasurementConfig(),
            "distance_to_goal_reward": DistanceToGoalRewardMeasurementConfig(),
        }

        # Dataset configuration
        if episodes_path is not None:
            hab_cfg.dataset.type = "PointNav-v1"
            hab_cfg.dataset.split = split
            hab_cfg.dataset.data_path = str(Path(episodes_path).resolve())
            if scenes_dir is not None:
                hab_cfg.dataset.scenes_dir = str(Path(scenes_dir).resolve())
            if content_scenes is not None:
                hab_cfg.dataset.content_scenes = list(content_scenes)
        else:
            hab_cfg.dataset.type = ""

    # Wrap under top-level `habitat` key expected by habitat.Env
    return OmegaConf.create({"habitat": hab_cfg})

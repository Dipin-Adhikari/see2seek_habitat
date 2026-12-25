"""Independent ImageNav Success and SPL metrics for cross-checking against Habitat."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


def compute_success(
    stop_called: bool,
    distance_to_goal: float,
    success_distance: float,
) -> float:
    """Return 1.0 iff the agent called stop within ``success_distance`` (strictly <, matching Habitat)."""
    if stop_called and distance_to_goal < success_distance:
        return 1.0
    return 0.0


def compute_spl(
    success: float,
    shortest_path_length: float,
    agent_path_length: float,
) -> float:
    """Compute Success weighted by Path Length (Anderson et al., 2018).

    Matches Habitat's SPL definition:
        ``SPL = success * (l / max(p, l))`` when ``success > 0`` and ``max(p, l) > 0``.
        When ``success > 0`` and ``l == 0`` (agent spawned at goal), SPL is ``1.0`` if ``p == 0`` else ``0.0``
        (matching Habitat's ``start_dist / max(start_dist, agent_dist)`` with 0/0 -> 1.0 or 0.0 guard).
    """
    if success <= 0.0:
        return 0.0
    denom = max(float(shortest_path_length), float(agent_path_length))
    if denom <= 0.0:
        return 1.0
    return float(success) * (float(shortest_path_length) / denom)


@dataclass
class EpisodeRecord:
    dataset: str
    episode_id: str
    scene_id: str
    habitat_success: float
    custom_success: float
    habitat_spl: float
    custom_spl: float
    distance_to_goal: float
    initial_geodesic_distance: float
    agent_path_length: float
    steps: int
    episode_return: float


@dataclass
class EpisodeMetricsAggregator:
    """Collects completed episodes and cross-checks Habitat metrics vs independent SPL/Success."""

    success_distance: float
    records: List[EpisodeRecord] = field(default_factory=list)

    def add_from_info(self, info: Dict) -> EpisodeRecord:
        stop_called = bool(info["stop_called"])
        dist_to_goal = float(info["distance_to_goal"])
        init_geo = float(info["initial_geodesic_distance"])
        agent_path = float(info["agent_path_length"])
        hab_succ = float(info["success"])
        hab_spl = float(info["spl"])

        custom_succ = compute_success(
            stop_called=stop_called,
            distance_to_goal=dist_to_goal,
            success_distance=self.success_distance,
        )
        custom_spl = compute_spl(
            success=custom_succ,
            shortest_path_length=init_geo,
            agent_path_length=agent_path,
        )

        rec = EpisodeRecord(
            dataset=str(info.get("dataset", "unknown")),
            episode_id=str(info.get("episode_id", "")),
            scene_id=str(info.get("scene_id", "")),
            habitat_success=hab_succ,
            custom_success=custom_succ,
            habitat_spl=hab_spl,
            custom_spl=custom_spl,
            distance_to_goal=dist_to_goal,
            initial_geodesic_distance=init_geo,
            agent_path_length=agent_path,
            steps=int(info.get("episode_steps", 0)),
            episode_return=float(info.get("episode_return", 0.0)),
        )
        self.records.append(rec)
        return rec

    def summarize(self) -> Dict[str, float]:
        n = len(self.records)
        if n == 0:
            return {
                "num_episodes": 0,
                "habitat_success": 0.0,
                "custom_success": 0.0,
                "habitat_spl": 0.0,
                "custom_spl": 0.0,
                "max_success_diff": 0.0,
                "max_spl_diff": 0.0,
                "mean_distance_to_goal": 0.0,
                "mean_steps": 0.0,
                "mean_return": 0.0,
            }

        hab_succ = sum(r.habitat_success for r in self.records) / n
        cus_succ = sum(r.custom_success for r in self.records) / n
        hab_spl = sum(r.habitat_spl for r in self.records) / n
        cus_spl = sum(r.custom_spl for r in self.records) / n
        max_succ_diff = max(abs(r.habitat_success - r.custom_success) for r in self.records)
        max_spl_diff = max(abs(r.habitat_spl - r.custom_spl) for r in self.records)
        mean_dist = sum(r.distance_to_goal for r in self.records) / n
        mean_steps = sum(r.steps for r in self.records) / n
        mean_ret = sum(r.episode_return for r in self.records) / n

        return {
            "num_episodes": n,
            "habitat_success": hab_succ,
            "custom_success": cus_succ,
            "habitat_spl": hab_spl,
            "custom_spl": cus_spl,
            "max_success_diff": max_succ_diff,
            "max_spl_diff": max_spl_diff,
            "mean_distance_to_goal": mean_dist,
            "mean_steps": mean_steps,
            "mean_return": mean_ret,
        }

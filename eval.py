import os
import sys
import time
import csv
import json
import logging
import hashlib
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import types

multi_robot_path = os.path.join(os.path.dirname(__file__), 'multi-robot-setting')
sys.path.insert(0, multi_robot_path)
import importlib
importlib.import_module('habitat.tasks.nav.nav')

script_path = Path(__file__).resolve()
repo_root = script_path.parent
vendored_vlfm_root = repo_root / "third_party" / "vlfm"
path_candidates = [
    repo_root,
    vendored_vlfm_root,
]
for path_entry in path_candidates:
    if path_entry.is_dir():
        entry_str = str(path_entry)
        if entry_str not in sys.path:
            sys.path.insert(0, entry_str)

try:
    import depth_camera_filtering  # type: ignore
except ImportError:  # pragma: no cover - runtime fallback
    fallback_module = types.ModuleType("depth_camera_filtering")

    def _fallback_filter_depth(depth, blur_type=None):
        arr = np.asarray(depth)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        return arr.astype(np.float32, copy=False)

    fallback_module.filter_depth = _fallback_filter_depth  # type: ignore[attr-defined]
    sys.modules["depth_camera_filtering"] = fallback_module
    warnings.warn(
        "depth_camera_filtering package not found; using identity fallback. "
        "Install the upstream module for proper depth denoising.",
        RuntimeWarning,
    )

try:
    from frontier_exploration.frontier_detection import detect_frontier_waypoints as _fe_check  # type: ignore  # noqa: F401
    from frontier_exploration.utils.fog_of_war import reveal_fog_of_war as _fow_check  # type: ignore  # noqa: F401
except ImportError:  # pragma: no cover - runtime fallback
    frontier_pkg = types.ModuleType("frontier_exploration")
    frontier_detection_mod = types.ModuleType("frontier_exploration.frontier_detection")
    utils_pkg = types.ModuleType("frontier_exploration.utils")
    fog_of_war_mod = types.ModuleType("frontier_exploration.utils.fog_of_war")

    def _fallback_detect_frontier_waypoints(*args, **kwargs):
        return np.zeros((0, 2), dtype=np.int32)

    def _fallback_reveal_fog_of_war(top_down_map, *args, **kwargs):
        return np.zeros_like(top_down_map, dtype=np.uint8)

    frontier_detection_mod.detect_frontier_waypoints = _fallback_detect_frontier_waypoints  # type: ignore[attr-defined]
    fog_of_war_mod.reveal_fog_of_war = _fallback_reveal_fog_of_war  # type: ignore[attr-defined]
    utils_pkg.fog_of_war = fog_of_war_mod  # type: ignore[attr-defined]
    frontier_pkg.frontier_detection = frontier_detection_mod  # type: ignore[attr-defined]
    frontier_pkg.utils = utils_pkg  # type: ignore[attr-defined]
    sys.modules.setdefault("frontier_exploration", frontier_pkg)
    sys.modules.setdefault("frontier_exploration.frontier_detection", frontier_detection_mod)
    sys.modules.setdefault("frontier_exploration.utils", utils_pkg)
    sys.modules.setdefault("frontier_exploration.utils.fog_of_war", fog_of_war_mod)
    warnings.warn(
        "frontier_exploration package not found; using minimal stubs. "
        "Install the upstream module for frontier-based exploration features.",
        RuntimeWarning,
    )

try:
    import frontier_exploration.base_explorer  # type: ignore  # noqa: F401
except ImportError:  # pragma: no cover - base_explorer may need full Habitat
    base_explorer_mod = types.ModuleType("frontier_exploration.base_explorer")

    class _FallbackBaseExplorer:
        cls_uuid: str = "frontier_explorer"

    base_explorer_mod.BaseExplorer = _FallbackBaseExplorer  # type: ignore[attr-defined]
    sys.modules.setdefault("frontier_exploration.base_explorer", base_explorer_mod)

try:
    import open3d  # type: ignore  # noqa: F401
except ImportError:  # pragma: no cover - runtime fallback
    open3d_pkg = types.ModuleType("open3d")
    geometry_mod = types.ModuleType("open3d.geometry")
    utility_mod = types.ModuleType("open3d.utility")

    class _StubPointCloud:
        def __init__(self):
            self.points = None

        def cluster_dbscan(self, eps, min_points):
            if self.points is None:
                return np.array([], dtype=int)
            return np.zeros(len(self.points), dtype=int)

    def _vector3d_vector(arr):
        return np.asarray(arr, dtype=float)

    geometry_mod.PointCloud = _StubPointCloud  # type: ignore[attr-defined]
    utility_mod.Vector3dVector = _vector3d_vector  # type: ignore[attr-defined]
    open3d_pkg.geometry = geometry_mod  # type: ignore[attr-defined]
    open3d_pkg.utility = utility_mod  # type: ignore[attr-defined]
    sys.modules["open3d"] = open3d_pkg
    sys.modules["open3d.geometry"] = geometry_mod
    sys.modules["open3d.utility"] = utility_mod
    warnings.warn(
        "open3d package not found; using stub implementation. "
        "Install Open3D for point-cloud clustering support.",
        RuntimeWarning,
    )

import habitat
import habitat_sim
from habitat.sims.habitat_simulator.actions import (
    HabitatSimActions,
    HabitatSimV1ActionSpaceConfiguration,
)


from envs.habitat.multi_agent_env_vlm import Multi_Agent_Env
from arguments import get_args
from utils.grid_overlap import GRID_FIELDS, GridOverlapLogger
from utils.multi_object import MultiObjectEpisode, scene_categories, select_targets, _view_points, _centers
from utils.m3 import M3Index
from utils.evaluation_seed import seed_generators
from utils.map_merge import stitch as stitch_maps

from vlfm.chrono_env.communication_manager import FusedFeatureExchangeManager
from vlfm.chrono_env.frontier_coordination import (
    FrontierCoordinator,
    NoOpFrontierCoordinator,
)
from vlfm.policy.chrono_policy_DSInC import (
    ChronoITMPolicyV2,
    TorchActionIDs,
)
from constants import hm3d_category, category_to_id, object_category

from utils.debug_data import (
    log_spawn_states,
)
from utils.spawn_additional_agent import (
    randomize_agent_after_reset,
    get_scene_and_episode,
)




@habitat.registry.register_action_space_configuration
class PreciseTurn(HabitatSimV1ActionSpaceConfiguration):
    def get(self):
        config = super().get()
        config[HabitatSimActions.TURN_LEFT_S] = habitat_sim.ActionSpec(
            "turn_left", habitat_sim.ActuationSpec(amount=self.config.TURN_ANGLE_S)
        )
        config[HabitatSimActions.TURN_RIGHT_S] = habitat_sim.ActionSpec(
            "turn_right", habitat_sim.ActuationSpec(amount=self.config.TURN_ANGLE_S)
        )
        config[HabitatSimActions.WAIT] = habitat_sim.ActionSpec(
            "move_forward", habitat_sim.ActuationSpec(amount=0.0)
        )
        return config


GOAL_NAME_PRIORITY = [
    hm3d_category,
    category_to_id,
    object_category,
]


class HabitatDSInCPolicy(ChronoITMPolicyV2):
    pass


def goal_index_to_name(goal_idx: int) -> str:
    for names in GOAL_NAME_PRIORITY:
        if 0 <= goal_idx < len(names):
            return names[goal_idx]
    return str(goal_idx)


# MP3D ObjectNav raw categories -> VLFM detector/ITM names (VLFM habitat_policies.MP3D_ID_TO_NAME).
MP3D_RAW_TO_VLFM = {
    "table": "table|dining table|coffee table|side table|desk",
    "picture": "framed photograph",
    "cushion": "pillow",
    "sofa": "couch",
    "chest_of_drawers": "nightstand",
    "plant": "potted plant",
    "tv_monitor": "tv",
    "gym_equipment": "gym equipment",
}
MP3D_VLFM_NAMES = [
    "chair", "table|dining table|coffee table|side table|desk", "framed photograph", "cabinet",
    "pillow", "couch", "bed", "nightstand", "potted plant", "sink", "toilet", "stool", "towel",
    "tv", "shower", "bathtub", "counter", "fireplace", "gym equipment", "seating", "clothes",
]
MP3D_CAPTION = " . ".join(MP3D_VLFM_NAMES).replace("|", " . ") + " ."
GOAL_NAME_MAP: Dict[str, str] = {}


def resolve_goal_name(env: Any, agent_idx: int, goal_idx: int) -> str:
    name = _resolve_goal_name_raw(env, agent_idx, goal_idx)
    return GOAL_NAME_MAP.get(name, name)


def _resolve_goal_name_raw(env: Any, agent_idx: int, goal_idx: int) -> str:
    base_env = getattr(env, "_env", env)
    candidate = None
    if hasattr(base_env, "current_episodes"):
        episodes = getattr(base_env, "current_episodes")
        if isinstance(episodes, (list, tuple)) and len(episodes) > 0:
            candidate = episodes[min(agent_idx, len(episodes) - 1)]
    if candidate is None and hasattr(base_env, "current_episode"):
        candidate = getattr(base_env, "current_episode")
    if candidate is not None:
        category = getattr(candidate, "object_category", None)
        if isinstance(category, (list, tuple)) and len(category) > 0:
            category = category[min(agent_idx, len(category) - 1)]
        if isinstance(category, str):
            return category
    return goal_index_to_name(goal_idx)


def get_episode_for_agent(env: Any, agent_idx: int) -> Any:
    base_env = getattr(env, "_env", env)
    candidate = None
    if hasattr(base_env, "current_episodes"):
        episodes = getattr(base_env, "current_episodes")
        if isinstance(episodes, (list, tuple)) and len(episodes) > 0:
            candidate = episodes[min(agent_idx, len(episodes) - 1)]
    if candidate is None and hasattr(base_env, "current_episode"):
        candidate = getattr(base_env, "current_episode")
    return candidate


def extract_goal_view_points(env: Any, agent_idx: int) -> List[np.ndarray]:
    episode = get_episode_for_agent(env, agent_idx)
    if episode is None:
        return []
    points: List[np.ndarray] = []
    goals = getattr(episode, "goals", None)
    if isinstance(goals, (list, tuple)):
        for goal in goals:
            view_points = getattr(goal, "view_points", None)
            if not isinstance(view_points, (list, tuple)):
                continue
            for view_point in view_points:
                agent_state = getattr(view_point, "agent_state", None)
                position = getattr(agent_state, "position", None)
                if position is not None:
                    points.append(np.asarray(position, dtype=np.float32))
    return points


def extract_goal_centers(env: Any, agent_idx: int) -> List[np.ndarray]:
    episode = get_episode_for_agent(env, agent_idx)
    if episode is None:
        return []
    centers: List[np.ndarray] = []
    goals = getattr(episode, "goals", None)
    if isinstance(goals, (list, tuple)):
        for goal in goals:
            position = getattr(goal, "position", None)
            if position is None:
                continue
            center = np.asarray(position, dtype=np.float32).reshape(-1)
            if center.size < 3:
                continue
            center = center[:3]
            if np.all(np.isfinite(center)):
                centers.append(center)
    return centers


def ensure_agent_obs_list(obs: Any) -> List[Dict[str, Any]]:
    if isinstance(obs, dict):
        agent_keys = [k for k in obs.keys() if isinstance(k, str) and k.startswith("agent_")]
        if agent_keys:
            return [obs[k] for k in sorted(agent_keys)]
        return [obs]
    if isinstance(obs, (list, tuple)):
        return list(obs)
    return [obs]


def policy_xy_to_world(xy: Any, frame: Any) -> Optional[np.ndarray]:
    """Map a point from a robot's own policy frame back to world coordinates.

    Evaluator-side only (scoring), never fed to a policy. Inverts the GPS sensor
    (gps = [-p'_z, p'_x] in the start frame) and prepare_policy_obs (y negated).
    Returns world [x, y, z] with y taken from the frame origin.
    """
    if xy is None or frame is None:
        return None
    from habitat.utils.geometry_utils import quaternion_from_coeff, quaternion_rotate_vector

    x, y = float(xy[0]), float(xy[1])
    local = np.array([-y, 0.0, -x], dtype=np.float64)
    rotation = quaternion_from_coeff(frame.start_rotation)
    return quaternion_rotate_vector(rotation, local) + np.asarray(frame.start_position, dtype=np.float64)


def xz_distance_to_nearest(point: Optional[np.ndarray], centers: List[np.ndarray]) -> Optional[float]:
    if point is None or not centers:
        return None
    return min(float(np.hypot(point[0] - c[0], point[2] - c[2])) for c in centers)


def set_agent_origins(env: Any, num_agents: int, gps_origin: str) -> List[Any]:
    """Fix the frame each agent's GPS/compass is reported in for this episode.

    Returns one object per agent with start_position / start_rotation (xyzw) for
    evaluation-side code (grid overlap) that maps a robot's map back to the world.
    """
    from types import SimpleNamespace
    from habitat.utils.geometry_utils import quaternion_to_list

    base = getattr(env, "_env", env)
    episode = base.current_episode
    sim = get_sim(env)
    frames = []
    origins = {}
    for agent_idx in range(num_agents):
        if gps_origin == "per_agent":
            state = sim.get_agent_state(agent_idx)
            position = np.asarray(state.position, dtype=np.float32).tolist()
            rotation = quaternion_to_list(state.rotation)
        else:
            position, rotation = list(episode.start_position), list(episode.start_rotation)
        origins[agent_idx] = (position, rotation)
        frames.append(SimpleNamespace(start_position=position, start_rotation=rotation))
    episode.agent_origins = origins if gps_origin == "per_agent" else None
    return frames


def refresh_agent_observations(env: Any, num_agents: int) -> List[Dict[str, Any]]:
    """Rebuild per-agent observations from the current sim state (same path as task.reset)."""
    base = getattr(env, "_env", env)
    sim = get_sim(env)
    task = base.task
    episode = base.current_episode
    sim_obs = [sim.get_sensor_observations(agent_ids=i) for i in range(num_agents)]
    sim._prev_sim_obs = sim_obs
    observations = [sim._sensor_suite.get_observations(sim_obs[i]) for i in range(num_agents)]
    for i in range(num_agents):
        observations[i].update(
            task.sensor_suite.get_observations(
                observations=observations[i], episode=episode, agent_id=i, task=task
            )
        )
    return observations


def prepare_policy_obs(
    raw_obs: Dict[str, Any],
    args,
    env: Any,
    agent_idx: int,
) -> Dict[str, Any]:
    rgb = raw_obs.get("rgb")
    if rgb is None:
        raise KeyError("RGB sensor missing from observation.")
    rgb_np = np.asarray(rgb)
    if rgb_np.dtype != np.uint8:
        rgb_np = np.clip(rgb_np, 0, 255).astype(np.uint8)

    depth = raw_obs.get("depth")
    if depth is None:
        raise KeyError("Depth sensor missing from observation.")
    depth_np = np.asarray(depth, dtype=np.float32)
    if depth_np.ndim == 3 and depth_np.shape[-1] == 1:
        depth_np = depth_np[..., 0]
    depth_norm = np.nan_to_num(depth_np, nan=1.0, posinf=1.0)
    depth_norm = np.clip(depth_norm, 0.0, 1.0)

    gps = raw_obs.get("gps")
    if gps is None:
        raise KeyError("GPS sensor missing from observation.")
    gps_np = np.asarray(gps, dtype=np.float32).reshape(-1)
    if gps_np.size == 3:
        gps_xy = np.array([-gps_np[2], -gps_np[0]], dtype=np.float32)
    else:
        if gps_np.size < 2:
            gps_np = np.pad(gps_np, (0, 2 - gps_np.size), mode="constant")
        gps_xy = np.array([gps_np[0], -gps_np[1]], dtype=np.float32)

    compass = raw_obs.get("compass")
    compass_val = float(np.asarray(compass).reshape(-1)[0]) if compass is not None else 0.0

    objectgoal = raw_obs.get("objectgoal")
    if objectgoal is None:
        raise KeyError("objectgoal sensor missing from observation.")
    goal_idx = int(np.asarray(objectgoal).reshape(-1)[0])
    goal_name = resolve_goal_name(env, agent_idx, goal_idx)

    obs_dict: Dict[str, Any] = {
        "rgb": torch.from_numpy(np.ascontiguousarray(rgb_np)),
        "depth": torch.from_numpy(np.ascontiguousarray(depth_norm.astype(np.float32))),
        "gps": torch.tensor(gps_xy, dtype=torch.float32),
        "compass": torch.tensor(compass_val, dtype=torch.float32),
        "objectgoal": goal_name,
    }
    return obs_dict


def get_eval_metrics(env: Any) -> Dict[str, Any]:
    get_metrics_fn = getattr(env, "get_metrics", None)
    if callable(get_metrics_fn):
        try:
            metrics = get_metrics_fn()
            if isinstance(metrics, dict):
                return metrics
        except Exception:
            pass
    base_env = getattr(env, "_env", None)
    get_metrics_fn = getattr(base_env, "get_metrics", None)
    if callable(get_metrics_fn):
        try:
            metrics = get_metrics_fn()
            if isinstance(metrics, dict):
                return metrics
        except Exception:
            pass
    return {}


def collect_metric_values(metrics: Any, metric_name: str) -> List[float]:
    values: List[float] = []
    target = metric_name.lower()
    if isinstance(metrics, dict):
        for key, value in metrics.items():
            if isinstance(key, str) and key.lower() == target and isinstance(value, (int, float, bool, np.number)):
                values.append(float(value))
            values.extend(collect_metric_values(value, metric_name))
    elif isinstance(metrics, (list, tuple)):
        for item in metrics:
            values.extend(collect_metric_values(item, metric_name))
    return values


def is_no_frontier_signal(policy: Any, action_value: int) -> bool:
    if action_value != int(TorchActionIDs.STOP.item()):
        return False
    policy_info = getattr(policy, "_policy_info", {})
    if not isinstance(policy_info, dict):
        return False
    mode = str(policy_info.get("mode", "")).lower()
    action = str(policy_info.get("action", "")).upper()
    return mode == "explore" and action == "STOP"


def get_sim(env: Any) -> Any:
    sim = getattr(env, "sim", None)
    if sim is None and hasattr(env, "_env"):
        sim = getattr(env._env, "sim", None)
    return sim


def get_agent_position(sim: Any, agent_idx: int = 0) -> Any:
    if sim is None:
        return None
    try:
        if hasattr(sim, "agents") and len(sim.agents) > agent_idx:
            state = sim.agents[agent_idx].get_state()
            return np.asarray(state.position, dtype=np.float32)
    except Exception:
        return None
    return None


def compute_geodesic_distance(
    sim: Any,
    position_a: Any,
    goal_positions: List[np.ndarray],
    episode: Any,
) -> Optional[float]:
    if sim is None or position_a is None or len(goal_positions) == 0:
        return None
    try:
        source = np.asarray(position_a, dtype=np.float32).reshape(-1)
    except Exception:
        return None
    if source.size < 3:
        return None
    source = source[:3]
    sanitized_goals: List[np.ndarray] = []
    for goal_position in goal_positions:
        try:
            goal = np.asarray(goal_position, dtype=np.float32).reshape(-1)
        except Exception:
            continue
        if goal.size < 3:
            continue
        goal = goal[:3]
        if np.all(np.isfinite(goal)):
            sanitized_goals.append(goal)
    if len(sanitized_goals) == 0:
        return None
    try:
        dist = sim.geodesic_distance(source, sanitized_goals, episode)
    except Exception:
        try:
            dist = sim.geodesic_distance(source, sanitized_goals)
        except Exception:
            return None
    dist_f = float(dist)
    if not np.isfinite(dist_f):
        return None
    return dist_f


def fmt_agent_floats(values: List[Optional[float]]) -> str:
    """Per-agent values as 'a|b' (empty field for None)."""
    return "|".join("" if v is None else f"{float(v):.6f}" for v in values)


def compute_agent_goal_distance(
    sim: Any,
    agent_idx: int,
    goal_view_points: List[np.ndarray],
    episode: Any,
) -> Optional[float]:
    if sim is None or len(goal_view_points) == 0:
        return None
    try:
        curr_pos = sim.get_agent_state(agent_id=agent_idx).position
    except Exception:
        try:
            curr_pos = sim.agents[agent_idx].get_state().position
        except Exception:
            return None
    return compute_geodesic_distance(sim, curr_pos, goal_view_points, episode)


def precompute_agent_start_geodesics(
    sim: Any,
    start_positions: List[Optional[np.ndarray]],
    goal_centers: List[np.ndarray],
    episode: Any,
) -> List[List[Optional[float]]]:
    geodesics: List[List[Optional[float]]] = []
    for start_position in start_positions:
        row: List[Optional[float]] = []
        for goal_center in goal_centers:
            row.append(
                compute_geodesic_distance(
                    sim,
                    start_position,
                    [goal_center],
                    episode,
                )
            )
        geodesics.append(row)
    return geodesics


# Habitat world positions are [x, y_up, z]. "xy" (legacy default) compares x and
# height and ignores z; "xz" is the intended ground-plane distance.
GOAL_DISTANCE_AXES = {"xy": (0, 1), "xz": (0, 2)}


def compute_xy_distance_to_goal_center(
    agent_position: Any,
    goal_center: Any,
    axes: tuple = GOAL_DISTANCE_AXES["xy"],
) -> Optional[float]:
    if agent_position is None or goal_center is None:
        return None
    try:
        agent = np.asarray(agent_position, dtype=np.float32).reshape(-1)
        goal = np.asarray(goal_center, dtype=np.float32).reshape(-1)
    except Exception:
        return None
    if agent.size <= max(axes) or goal.size <= max(axes):
        return None
    delta_xy = agent[list(axes)] - goal[list(axes)]
    dist_multi_robot = float(np.linalg.norm(delta_xy))
    dist = dist_multi_robot/3
    if not np.isfinite(dist):
        return None
    return dist


def match_nearest_goal_center_xy(
    agent_position: Any,
    goal_centers: List[np.ndarray],
    axes: tuple = GOAL_DISTANCE_AXES["xy"],
) -> Optional[tuple[int, np.ndarray, float]]:
    best_idx: Optional[int] = None
    best_center: Optional[np.ndarray] = None
    best_distance: Optional[float] = None
    for idx, goal_center in enumerate(goal_centers):
        dist = compute_xy_distance_to_goal_center(agent_position, goal_center, axes)
        if dist is None:
            continue
        if best_distance is None or dist < best_distance:
            best_idx = idx
            best_center = np.asarray(goal_center, dtype=np.float32)
            best_distance = dist
    if best_idx is None or best_center is None or best_distance is None:
        return None
    return best_idx, best_center, best_distance


def get_precomputed_goal_geodesic(
    agent_goal_geodesics: List[Optional[float]],
    goal_idx: Optional[int],
) -> Optional[float]:
    if goal_idx is None or goal_idx < 0 or goal_idx >= len(agent_goal_geodesics):
        return None
    value = agent_goal_geodesics[goal_idx]
    if value is None:
        return None
    value_f = float(value)
    if not np.isfinite(value_f):
        return None
    return value_f


def compute_event_spl(
    success_value: int,
    min_path_length: Optional[float],
    path_length: Optional[float],
) -> float:
    if success_value <= 0:
        return 0.0
    if min_path_length is None or path_length is None or path_length <= 0.0:
        return 0.0
    min_path_length = float(min_path_length)
    path_length = float(path_length)
    if min_path_length <= 0.0:
        return 0.0
    return min_path_length / max(path_length, min_path_length)


def format_optional_float(value: Optional[float]) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.3f}"


def format_optional_int(value: Optional[int]) -> str:
    if value is None:
        return "NA"
    return str(int(value))


def update_agent_path_lengths(
    sim: Any,
    prev_positions: List[Optional[np.ndarray]],
    path_lengths: List[float],
) -> None:
    for agent_idx in range(len(path_lengths)):
        curr_pos = get_agent_position(sim, agent_idx=agent_idx)
        if prev_positions[agent_idx] is not None and curr_pos is not None:
            path_lengths[agent_idx] += float(
                np.linalg.norm(curr_pos - prev_positions[agent_idx])
            )
        prev_positions[agent_idx] = curr_pos


def resolve_pointnav_weights_path(repo_root: Path) -> Path:
    candidates = [
        repo_root / "third_party" / "vlfm" / "data" / "cvt_pointnav_weights.pth",
        repo_root / "third_party" / "vlfm" / "data" / "pointnav_weights.pth",
    ]
    for weights_path in candidates:
        if weights_path.is_file():
            return weights_path
    raise FileNotFoundError(
        "Expected PointNav weights at one of:\n"
        + "\n".join(f"  - {path}" for path in candidates)
        + "\n"
        "File not found. Place pointnav_weights.pth in third_party/vlfm/data/."
    )


def select_episode_shard(
    episodes: List[Any], num_shards: int, shard_index: int
) -> tuple[List[Any], int, int]:
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}.")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(
            f"shard_index must be in [0, {num_shards - 1}], got {shard_index}."
        )
    total = len(episodes)
    if total == 0:
        return [], 0, 0
    if num_shards > total:
        raise ValueError(
            f"Cannot split {total} episodes into {num_shards} non-empty shards."
        )

    base = total // num_shards
    remainder = total % num_shards
    start = shard_index * base + min(shard_index, remainder)
    shard_len = base + (1 if shard_index < remainder else 0)
    end = start + shard_len
    return list(episodes[start:end]), start, end


def resolve_manifest_path(manifest_arg: str) -> Path:
    manifest_path = Path(manifest_arg)
    if manifest_path.is_absolute():
        return manifest_path
    candidates = [
        Path.cwd() / manifest_path,
        script_path.parent / manifest_path,
        repo_root / manifest_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def load_episode_manifest(manifest_path: Path) -> List[tuple[str, str]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Episode manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, list):
        raise ValueError(
            f"Episode manifest must be a JSON list of objects with scene_id/episode_id: {manifest_path}"
        )

    manifest_entries: List[tuple[str, str]] = []
    seen = set()
    for idx, entry in enumerate(payload):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry #{idx} is not an object: {entry!r}")
        scene_id = entry.get("scene_id")
        episode_id = entry.get("episode_id")
        if not isinstance(scene_id, str) or not isinstance(episode_id, str):
            raise ValueError(
                f"Manifest entry #{idx} must contain string scene_id and episode_id fields."
            )
        key = (scene_id, episode_id)
        if key in seen:
            raise ValueError(
                f"Duplicate manifest entry for scene_id={scene_id!r}, episode_id={episode_id!r}."
            )
        seen.add(key)
        manifest_entries.append(key)
    return manifest_entries


def filter_episodes_by_manifest(
    episodes: List[Any], manifest_entries: List[tuple[str, str]]
) -> List[Any]:
    episode_lookup: Dict[tuple[str, str], Any] = {}
    for episode in episodes:
        key = (
            str(getattr(episode, "scene_id", "")),
            str(getattr(episode, "episode_id", "")),
        )
        if key in episode_lookup:
            raise ValueError(
                "Dataset contains duplicate episode keys for "
                f"scene_id={key[0]!r}, episode_id={key[1]!r}."
            )
        episode_lookup[key] = episode

    missing = [key for key in manifest_entries if key not in episode_lookup]
    if missing:
        details = "\n".join(
            f"  - scene_id={scene_id}, episode_id={episode_id}"
            for scene_id, episode_id in missing[:20]
        )
        if len(missing) > 20:
            details += f"\n  ... and {len(missing) - 20} more"
        raise ValueError(
            f"Episode manifest references {len(missing)} entries not found in dataset:\n{details}"
        )

    return [episode_lookup[key] for key in manifest_entries]


def make_stable_episode_seed(global_seed: int, scene_id: str, episode_id: str) -> int:
    key = f"{scene_id}::{episode_id}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=4).digest()
    episode_hash = int.from_bytes(digest, byteorder="little", signed=False)
    return (int(global_seed) ^ episode_hash) & 0xFFFFFFFF


def main():
    args = get_args()
    is_mp3d = "mp3d" in str(args.task_config).lower()
    if is_mp3d:
        GOAL_NAME_MAP.update(MP3D_RAW_TO_VLFM)
    seed_generators(args.seed)
    habitat_success_distance_xy_m = float(args.success_dist)
    if not np.isfinite(habitat_success_distance_xy_m) or habitat_success_distance_xy_m <= 0.0:
        raise ValueError(
            "--success_dist must be a positive finite Habitat XY success threshold, "
            f"got {args.success_dist!r}."
        )

    HabitatSimActions.extend_action_space("TURN_LEFT_S")
    HabitatSimActions.extend_action_space("TURN_RIGHT_S")
    HabitatSimActions.extend_action_space("WAIT")

    config_env = habitat.get_config(
        config_paths=["envs/habitat/configs/" + args.task_config]
    )
    config_env.defrost()
    config_env.SEED = int(args.seed)

    # The semantic sensor is only read by --gt_perception (analysis); rendering and remapping it
    # every step is pure overhead otherwise.
    agent_sensors = ["RGB_SENSOR", "DEPTH_SENSOR"] + (["SEMANTIC_SENSOR"] if args.gt_perception == "on" else [])
    simulator_agent_names = list(
        getattr(config_env.SIMULATOR, "AGENTS", ["AGENT_0"])
    )
    for agent_name in simulator_agent_names:
        getattr(config_env.SIMULATOR, agent_name).SENSORS = agent_sensors
    config_env.SIMULATOR.SEMANTIC_SENSOR.WIDTH = args.env_frame_width
    config_env.SIMULATOR.SEMANTIC_SENSOR.HEIGHT = args.env_frame_height
    config_env.SIMULATOR.SEMANTIC_SENSOR.HFOV = args.hfov
    config_env.SIMULATOR.SEMANTIC_SENSOR.POSITION = [0, args.camera_height, 0]

    config_env.TASK.POSSIBLE_ACTIONS = (
        config_env.TASK.POSSIBLE_ACTIONS + ["TURN_LEFT_S", "TURN_RIGHT_S", "WAIT"]
    )
    config_env.TASK.ACTIONS.TURN_LEFT_S = habitat.config.Config()
    config_env.TASK.ACTIONS.TURN_LEFT_S.TYPE = "TurnLeftAction_S"
    config_env.TASK.ACTIONS.TURN_RIGHT_S = habitat.config.Config()
    config_env.TASK.ACTIONS.TURN_RIGHT_S.TYPE = "TurnRightAction_S"
    config_env.TASK.ACTIONS.WAIT = habitat.config.Config()
    config_env.TASK.ACTIONS.WAIT.TYPE = "WaitAction"
    config_env.SIMULATOR.ACTION_SPACE_CONFIG = "PreciseTurn"

    config_env.freeze()

    env = Multi_Agent_Env(config_env=config_env)
    env.seed(int(args.seed))

    dataset_num_episodes = len(env.episodes)
    manifest_path: Optional[Path] = None
    if args.episode_manifest:
        manifest_path = resolve_manifest_path(args.episode_manifest)
        manifest_entries = load_episode_manifest(manifest_path)
        env.episodes = filter_episodes_by_manifest(env.episodes, manifest_entries)
        env.number_of_episodes = len(env.episodes)
    selected_dataset_num_episodes = len(env.episodes)
    if args.num_shards > 1:
        shard_episodes, shard_start, shard_end = select_episode_shard(
            env.episodes, args.num_shards, args.shard_index
        )
        env.episodes = shard_episodes
        env.number_of_episodes = len(shard_episodes)
    else:
        shard_start = 0
        shard_end = selected_dataset_num_episodes

    total_selected_episodes = len(env.episodes)
    resume_episode_index = int(args.resume_episode_index)
    if resume_episode_index < 1 or resume_episode_index > total_selected_episodes + 1:
        raise ValueError(
            "resume_episode_index must be in "
            f"[1, {total_selected_episodes + 1}], got {resume_episode_index}."
        )
    resume_episode_offset = resume_episode_index - 1
    if args.max_shard_episodes > 0 or args.shard_episode_start > 0:
        end = args.max_shard_episodes if args.max_shard_episodes > 0 else None
        env.episodes = list(env.episodes[args.shard_episode_start:end])
        env.number_of_episodes = len(env.episodes)
    if resume_episode_offset > 0:
        # Habitat iterates episodes grouped by scene, so the k episodes already written
        # are not env.episodes[:k]. Skip exactly the (scene, episode_id) pairs present in
        # this run's CSV; positional slicing is only the fallback when there is no CSV.
        prior_csv = os.path.join(args.dump_location, "logs", args.exp_name, "episode_metrics.csv")
        if os.path.exists(prior_csv) and os.path.getsize(prior_csv) > 0:
            with open(prior_csv, newline="") as fh:
                done_keys = {(r["scene"], str(r["episode_id"])) for r in csv.DictReader(fh)}
            env.episodes = [
                e for e in env.episodes if (e.scene_id, str(e.episode_id)) not in done_keys
            ]
        else:
            env.episodes = list(env.episodes[resume_episode_offset:])
        env.number_of_episodes = len(env.episodes)
    num_episodes = len(env.episodes)
    assert num_episodes > 0, (
        "No episodes found in the dataset/split after applying resume_episode_index."
    )
    num_agents = config_env.SIMULATOR.NUM_AGENTS
    if num_agents < 2:
        raise ValueError(f"DSInC eval requires at least 2 agents, got {num_agents}")
    if args.log_grid_overlap and num_agents != 2:
        raise ValueError('--log_grid_overlap requires the two-agent task configuration')

    log_dir = f"{args.dump_location}/logs/{args.exp_name}/"
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, "output.log")
    episode_csv_path = os.path.join(log_dir, "episode_metrics.csv")
    overlap_logger = GridOverlapLogger(log_dir, args.grid_overlap_cell_size) if args.log_grid_overlap else None
    traj_fh = traj_writer = goals_fh = None
    if args.traj_log == 'on':
        traj_path = os.path.join(log_dir, "traj.csv")
        new_file = not (os.path.exists(traj_path) and os.path.getsize(traj_path) > 0)
        traj_fh = open(traj_path, "a", newline="")
        traj_writer = csv.writer(traj_fh)
        if new_file:
            traj_writer.writerow(["episode", "step", "agent", "x", "z", "yaw", "mode",
                                  "frontier_x", "frontier_z", "geo_dist", "detect_conf", "y"])
        goals_fh = open(os.path.join(log_dir, "goals.jsonl"), "a")
    shadow_logger = None
    if args.shadow_match_log == 'on':
        if args.no_comm or args.gps_origin != 'episode':
            raise SystemExit("--shadow_match_log on needs comms and --gps_origin episode (shared frame for true distances)")
        from vlfm.policy.shadow_match import ShadowMatchLogger
        shadow_logger = ShadowMatchLogger(os.path.join(log_dir, "shadow_pairs.csv"))
    csv_header_written = os.path.exists(episode_csv_path) and os.path.getsize(episode_csv_path) > 0
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(log_file_path, mode="a"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    if args.num_shards > 1:
        start_msg = (
            f"[multi-eval] shard={args.shard_index + 1}/{args.num_shards} "
            f"episodes={num_episodes} selected_range=[{shard_start}, {shard_end}) "
            f"resume_episode_index={resume_episode_index} "
            f"dataset_total={dataset_num_episodes} agents={num_agents} "
            f"selected_total={selected_dataset_num_episodes} "
            f"shard_total={total_selected_episodes} "
            f"manifest={manifest_path if manifest_path else 'none'} "
            f"comm_fuse_window={args.comm_fuse_window} "
            f"comm_novelty_threshold={args.comm_novelty_threshold:.3f} "
            f"log_file={log_file_path}"
        )
    else:
        start_msg = (
            f"[multi-eval] episodes={num_episodes}, agents={num_agents}, "
            f"resume_episode_index={resume_episode_index}, "
            f"dataset_total={dataset_num_episodes}, "
            f"selected_total={total_selected_episodes}, "
            f"manifest={manifest_path if manifest_path else 'none'}, "
            f"comm_fuse_window={args.comm_fuse_window}, "
            f"comm_novelty_threshold={args.comm_novelty_threshold:.3f}, "
            f"log_file={log_file_path}"
        )
    start_msg += (
        f" seed={args.seed} habitat_seed={config_env.SEED} log_grid_overlap={args.log_grid_overlap}"
        f" grid_overlap_cell_size={args.grid_overlap_cell_size}"
        f" comm_schedule={args.comm_schedule} comm_fusion_mode={args.comm_fusion_mode}"
        f" comm_fusion_mu={args.comm_fusion_mu} comm_fusion_beta={args.comm_fusion_beta}"
        f" comm_packet_drop_prob={args.comm_packet_drop_prob}"
        f" comm_novelty_beta={args.comm_novelty_beta}"
        f" comm_redundancy_patience={args.comm_redundancy_patience}"
        f" comm_same_start_post_init_steps={args.comm_same_start_post_init_steps}"
        f" comm_embedding_log_dir={args.comm_embedding_log_dir or 'none'}"
        f" comm_frontier_coordination={args.comm_frontier_coordination}"
        f" comm_intent_threshold={args.comm_intent_threshold}"
        f" comm_intent_ttl={args.comm_intent_ttl}"
        f" gps_origin={args.gps_origin}"
        f" shadow_match_log={args.shadow_match_log}"
        f" comm_gate_threshold={args.comm_gate_threshold}"
        f" comm_coord_descriptor={args.comm_coord_descriptor}"
        f" comm_match_mode={args.comm_match_mode} comm_match_margin={args.comm_match_margin}"
        f" max_shard_episodes={args.max_shard_episodes}"
        f" comm_stop_veto={args.comm_stop_veto} veto_tau={args.comm_veto_tau} veto_margin={args.comm_veto_margin}"
        f" veto_strong_conf={args.comm_veto_strong_conf} veto_max={args.comm_veto_max}"
        f" stop_min_frames={args.stop_min_frames} stop_verify_steps={args.stop_verify_steps} corroborate_pos={args.comm_corroborate_pos}"
        f" stop_arb_margin={args.comm_stop_arb_margin} stop_arb_steps={args.comm_stop_arb_steps}"
        f" comm_candidate_hold={args.comm_candidate_hold}"
        f" comm_hold_steps={args.comm_hold_steps}"
        f" comm_frontier_conflict_radius={args.comm_frontier_conflict_radius}"
        f" comm_frontier_cost_weight={args.comm_frontier_cost_weight}"
        f" comm_frontier_coverage_weight={args.comm_frontier_coverage_weight}"
        f" comm_frontier_claim_ttl={args.comm_frontier_claim_ttl}"
        f" comm_novelty_gate={args.comm_novelty_gate}"
        f" comm_independence_progress_m={args.comm_independence_progress_m}"
        f" comm_independence_views={args.comm_independence_views}"
        f" spawn_max_separation_m={args.spawn_max_separation_m}"
    )
    print(start_msg)
    logging.info(start_msg)
    if manifest_path is not None:
        filter_msg = (
            f"[multi-eval] filtered episodes via manifest={manifest_path} "
            f"from dataset_total={dataset_num_episodes} down to selected={selected_dataset_num_episodes}"
        )
        print(filter_msg)
        logging.info(filter_msg)

    A = HabitatSimActions
    ACTION_SET = {
        "STOP": int(A.STOP),
        "FORWARD": int(A.MOVE_FORWARD),
        "LEFT": int(A.TURN_LEFT),
        "RIGHT": int(A.TURN_RIGHT),
        "LEFT_S": int(A.TURN_LEFT_S),
        "RIGHT_S": int(A.TURN_RIGHT_S),
        "WAIT": int(A.WAIT),
    }
    stop_action = ACTION_SET["STOP"]
    torch_to_habitat = {
        int(TorchActionIDs.STOP.item()): stop_action,
        int(TorchActionIDs.MOVE_FORWARD.item()): ACTION_SET["FORWARD"],
        int(TorchActionIDs.TURN_LEFT.item()): ACTION_SET["LEFT"],
        int(TorchActionIDs.TURN_RIGHT.item()): ACTION_SET["RIGHT"],
    }

    spawn_separation_cap = float(args.spawn_max_separation_m)
    logging.info(
        "[spawn] agent 2 within [%.2f, %.2f]m geodesic of agent 1",
        float(args.spawn_min_separation_m), spawn_separation_cap,
    )
    comms_enabled = not args.no_comm
    comms_manager = FusedFeatureExchangeManager(
        drop_probability=args.comm_packet_drop_prob if comms_enabled else 1.0,
        seed=args.seed,
        found_only=args.comm_found_only == 'on',
    )
    frontier_coordination_enabled = comms_enabled and args.comm_frontier_coordination == 'on'
    appearance_coordination_enabled = (
        comms_enabled and args.comm_frontier_coordination == 'appearance'
    )
    # The same-start split hands robot 1's frontier coordinates to robot 2, which only
    # means anything when both robots share a frame.
    same_start_split_enabled = comms_enabled and args.gps_origin == 'episode'
    frontier_coordinator = (
        FrontierCoordinator(
            conflict_radius=args.comm_frontier_conflict_radius,
            claim_ttl_steps=args.comm_frontier_claim_ttl,
        )
        if frontier_coordination_enabled
        else NoOpFrontierCoordinator()
    )
    novelty_gate_enabled = args.comm_novelty_gate == 'on' and (
        frontier_coordination_enabled or appearance_coordination_enabled
    )
    if args.comm_novelty_gate == 'on' and not novelty_gate_enabled and comms_enabled:
        logging.warning(
            "[novelty-gate] disabled: --comm_novelty_gate needs "
            "--comm_frontier_coordination on|appearance to observe peers"
        )
    logging.info(
        "[frontier-coord] enabled=%s conflict_radius=%.2f cost_weight=%.3f "
        "coverage_weight=%.3f claim_ttl=%s novelty_gate=%s progress_m=%.2f views=%s",
        frontier_coordination_enabled, args.comm_frontier_conflict_radius,
        args.comm_frontier_cost_weight, args.comm_frontier_coverage_weight,
        args.comm_frontier_claim_ttl, novelty_gate_enabled,
        args.comm_independence_progress_m, args.comm_independence_views,
    )
    policy_weights_path = resolve_pointnav_weights_path(repo_root)
    policies: List[HabitatDSInCPolicy] = []
    for agent_idx in range(num_agents):
        policies.append(
            HabitatDSInCPolicy(
                camera_height=args.camera_height,
                min_depth=args.min_depth,
                max_depth=args.max_depth,
                camera_fov=args.hfov,
                image_width=args.env_frame_width,
                text_prompt="Seems like there is a target_object ahead.",
                use_max_confidence=False,
                pointnav_policy_path=str(policy_weights_path),
                depth_image_shape=tuple(args.pointnav_depth_hw),
                pointnav_stop_radius=0.5,
                pointnav_stop_enable_radius=1.0,
                pointnav_stop_consecutive_required=3,
                pointnav_stop_close_tracking_radius=2.0,
                pointnav_stop_overshoot_radius=3.0,
                pointnav_stagnation_radius=3.0,
                pointnav_stagnation_steps=10,
                object_map_erosion_size=5,
                visualize=False,
                obstacle_map_area_threshold=1.5,
                min_obstacle_height=0.3,
                max_obstacle_height=0.5,
                hole_area_thresh=100000,
                use_vqa=False,
                vqa_prompt="Is this ",
                coco_threshold=args.det_coco_threshold,
                non_coco_threshold=args.det_non_coco_threshold,
                agent_radius=0.15,
                robot_id=agent_idx + 1,
                comms_manager=comms_manager,
                comm_feature_fifo_size=args.max_episode_length,
                comm_fuse_window=args.comm_fuse_window,
                comm_novelty_threshold=args.comm_novelty_threshold,
                comm_novelty_beta=args.comm_novelty_beta,
                comm_schedule=args.comm_schedule,
                comm_fusion_mode=args.comm_fusion_mode,
                comm_fusion_mu=args.comm_fusion_mu,
                comm_fusion_beta=args.comm_fusion_beta,
                comm_redundancy_patience=args.comm_redundancy_patience,
                comm_embedding_log_dir=args.comm_embedding_log_dir,
                frontier_coordinator=frontier_coordinator,
                comm_frontier_coordination=frontier_coordination_enabled,
                comm_appearance_coordination=appearance_coordination_enabled,
                comm_intent_threshold=args.comm_intent_threshold,
                comm_intent_ttl=args.comm_intent_ttl,
                comm_candidate_hold=comms_enabled and args.comm_candidate_hold == 'on',
                comm_hold_steps=args.comm_hold_steps,
                comm_frontier_conflict_radius=args.comm_frontier_conflict_radius,
                comm_frontier_cost_weight=args.comm_frontier_cost_weight,
                comm_frontier_coverage_weight=args.comm_frontier_coverage_weight,
                comm_novelty_gate=novelty_gate_enabled,
                comm_independence_progress_m=args.comm_independence_progress_m,
                comm_independence_views=args.comm_independence_views,
                comm_descriptor=args.comm_descriptor,
            )
        )
        # COCO targets go to YOLOv7 unless --det_coco_route open_vocab (then the open-vocab
        # detector behind GROUNDING_DINO_PORT handles every class at --det_non_coco_threshold).
        policies[-1]._load_yolo = args.det_coco_route == "yolo"
        policies[-1]._frontier_select = args.frontier_select
        policies[-1]._peer_seen_enabled = args.comm_peer_seen == "on" and not args.no_comm
        policies[-1]._peer_seen_threshold = args.comm_peer_seen_threshold
        policies[-1]._peer_seen_beta = args.comm_peer_seen_beta
        policies[-1]._peer_seen_weight = args.comm_peer_seen_weight
    logging.info("[detector] open-vocab port=%s non_coco_thr=%.2f coco_route=%s coco_thr=%.2f",
                os.environ.get("GROUNDING_DINO_PORT", "12181"), args.det_non_coco_threshold,
                args.det_coco_route, args.det_coco_threshold)
    logging.info("[frontier] select=%s peer_seen=%s thr=%.2f beta=%.3f weight=%.2f",
                 args.frontier_select, policies[0]._peer_seen_enabled, args.comm_peer_seen_threshold,
                 args.comm_peer_seen_beta, args.comm_peer_seen_weight)

    m3_index = M3Index(args.m3_episodes) if args.m3_episodes else None
    M3_FIELDS = ["m3_id", "m3_modalities", "m3_budget_geo", "m3_oracle_makespan",
                 "m3_path_lengths", "m3_stratum", "m3_start_spacing"]
    t0 = time.time()
    steps_total = 0
    episodes_success = 0
    episodes_with_spl = 0
    spl_total = 0.0
    habitat_successes = 0
    habitat_spl_total = 0.0
    mcoconav_successes = 0
    mcoconav_spl_total = 0.0

    for ep in range(num_episodes):
        display_episode_index = resume_episode_offset + ep + 1
        os.environ["VLFM_EPISODE_NUM"] = str(display_episode_index)
        obs = env.reset()
        scene_id, episode_id = get_scene_and_episode(env)
        frontier_coordinator.reset()
        obs_list = ensure_agent_obs_list(obs)
        reset_metrics = get_eval_metrics(env)
        min_path_values = collect_metric_values(reset_metrics, "distance_to_goal")
        episode_min_path_length = max(min_path_values) if min_path_values else None

        global_seed = int(config_env.SEED)
        per_ep_seed = make_stable_episode_seed(global_seed, str(scene_id), str(episode_id))
        seed_generators(per_ep_seed)
        comms_manager.reset(seed=per_ep_seed)
        logging.info("[episode-seed] episode=%s run_seed=%s episode_seed=%s", display_episode_index, args.seed, per_ep_seed)
        if overlap_logger is not None:
            overlap_logger.start_episode(args.seed, display_episode_index, scene_id, episode_id)

        m3ep = m3_index.lookup(scene_id, episode_id) if m3_index is not None else None
        if m3ep is not None and len(m3ep["agents"]) == num_agents:
            # HM3D-M3 start poses for every robot (replaces the random spawn below).
            from habitat_sim.utils.common import quat_from_coeffs
            _sim0 = get_sim(env)
            for agent_idx, a in enumerate(m3ep["agents"]):
                st = _sim0.get_agent_state(agent_idx)
                st.position = np.asarray(a["start_position"], dtype=np.float32)
                st.rotation = quat_from_coeffs(np.asarray(a["start_rotation"], dtype=np.float64))
                _sim0.get_agent(agent_idx).set_state(st, True)
            setattr(env, "_last_spawn_randomization", {"used_tier": "m3", "same_location": False})
            logging.info("[m3] episode=%s K=%d M=%d stratum=%s", m3ep["episode_id"], len(m3ep["agents"]),
                         len(m3ep["goals_set"]), m3ep.get("stratum"))
        for agent_idx in range(1, num_agents if (m3ep is None or len(m3ep["agents"]) != num_agents) else 1):
            spawn_seed = make_stable_episode_seed(
                global_seed,
                str(scene_id),
                f"{episode_id}::spawn:{agent_idx}",
            )
            randomize_agent_after_reset(
                env,
                agent_index=agent_idx,
                anchor_agent_index=0,
                same_floor_eps=0.35,
                max_tries=15,
                episode_seed=spawn_seed,
                max_separation=spawn_separation_cap,
                min_separation=float(args.spawn_min_separation_m),
            )
        agent_origin_frames = set_agent_origins(env, num_agents, args.gps_origin)
        if num_agents > 1:
            # env.reset() rendered the spawned agents at habitat's pre-spawn pose;
            # re-take observations so step 0 sees the actual spawn pose (and, with
            # per-agent origins, step-0 GPS/compass in the robot's own frame).
            obs_list = refresh_agent_observations(env, num_agents)

        same_start_mode = False
        if num_agents == 2:
            spawn_info = getattr(env, "_last_spawn_randomization", {})
            same_start_mode = bool(spawn_info.get("same_location", False))
            sim_after_spawn = get_sim(env)
            pos0 = get_agent_position(sim_after_spawn, agent_idx=0)
            pos1 = get_agent_position(sim_after_spawn, agent_idx=1)
            if pos0 is not None and pos1 is not None:
                same_start_mode = same_start_mode or (
                    float(np.linalg.norm(pos0 - pos1)) <= 0.25
                )

        hidden_states: List[Any] = [None] * num_agents
        prev_actions: List[Any] = [None] * num_agents
        masks: List[torch.Tensor] = [torch.zeros((1, 1), dtype=torch.float32) for _ in range(num_agents)]
        for policy in policies:
            if is_mp3d:
                setattr(policy, "_non_coco_caption", MP3D_CAPTION)
            setattr(policy, "_same_start_mode", same_start_mode)
            setattr(policy, "_same_start_post_init_steps", args.comm_same_start_post_init_steps)
            setattr(
                policy, "_same_start_first_split_pending",
                same_start_mode and same_start_split_enabled,
            )
            setattr(policy, "_same_start_partner_frontier", None)
            setattr(policy, "_same_start_last_selected_frontier", None)
            setattr(policy, "_same_start_split_applied", False)
            setattr(policy, "_episode_step_budget", int(args.max_episode_length))
            setattr(policy, "_shadow_logger", shadow_logger)
            setattr(policy, "_gate_threshold", args.comm_gate_threshold)
            setattr(policy, "_coord_descriptor", args.comm_coord_descriptor)
            setattr(policy, "_match_mode", args.comm_match_mode)
            setattr(policy, "_match_margin", args.comm_match_margin)
            setattr(policy, "_stop_veto_cfg", {
                "mode": args.comm_stop_veto if comms_enabled else "off",
                "tau": args.comm_veto_tau, "margin": args.comm_veto_margin,
                "strong_conf": args.comm_veto_strong_conf, "max_vetoes": args.comm_veto_max,
                "min_frames": args.stop_min_frames, "verify_steps": args.stop_verify_steps,
                "corroborate": args.comm_corroborate_pos, "peer": bool(comms_enabled),
                "arb_margin": args.comm_stop_arb_margin, "arb_steps": args.comm_stop_arb_steps,
            })
        if shadow_logger is not None:
            shadow_logger.start_episode(
                f"{args.exp_name}:{display_episode_index}", str(scene_id), str(episode_id)
            )

        log_spawn_states(env, logging)
        episode_steps = 0
        episode_success = False
        termination_reason = "unknown"
        success_distance_m = 0.5
        episode_object_found = False
        agent_object_found = [False] * num_agents
        agent_no_frontiers = [False] * num_agents
        agent_policy_stop_called = [False] * num_agents
        agent_geodesic_success = [False] * num_agents
        accepted_navigate_stop_flags = [False] * num_agents
        winner_agent_idx: Optional[int] = None
        sim = get_sim(env)
        if args.gt_perception == "on":
            _id2cat = {}
            for _o in sim.semantic_scene.objects:
                try:
                    _id2cat[int(_o.semantic_id)] = _o.category.name().strip().lower()
                except Exception:
                    pass
            logging.info("[gt-perception] scene=%s semantic objects=%d", scene_id, len(_id2cat))
            for policy in policies:
                policy._gt_target_ids = {}
                policy._gt_id2cat = _id2cat
                policy._gt_min_px = int(args.gt_min_px)
                policy._gt_sem = None
        agent_episodes = [get_episode_for_agent(env, i) for i in range(num_agents)]
        agent_goal_view_points = [extract_goal_view_points(env, i) for i in range(num_agents)]
        agent_goal_centers = [extract_goal_centers(env, i) for i in range(num_agents)]
        if goals_fh is not None:
            import json as _json
            goals_fh.write(_json.dumps({
                "episode": f"{args.exp_name}:{display_episode_index}", "scene": str(scene_id),
                "episode_id": str(episode_id),
                "goal_centers": [np.asarray(c, dtype=float).tolist() for c in agent_goal_centers[0]],
                "view_points": [np.asarray(v, dtype=float).tolist()[:3] for v in agent_goal_view_points[0]][:400],
            }) + "\n")
            goals_fh.flush()
            traj_fh.flush()
        mo: Optional[MultiObjectEpisode] = None
        m3_path = [0.0] * num_agents
        m3_last_pos = [get_agent_position(get_sim(env), agent_idx=i) for i in range(num_agents)]
        if args.mo_targets > 0 and m3_index is not None:
            m3_ok = m3ep is not None and len(m3ep["agents"]) == num_agents
            if m3_ok:
                # carrier <-> HM3D-M3 episode check: the carrier holds agent 0's start pose
                carrier_start = np.asarray(getattr(agent_episodes[0], "start_position", [np.nan] * 3), dtype=float)
                if not np.allclose(carrier_start, m3ep["agents"][0]["start_position"], atol=1e-3):
                    logging.error("[m3] carrier %s/%s start %s != %s start %s; skipping", scene_id, episode_id,
                                  carrier_start.tolist(), m3ep["episode_id"], m3ep["agents"][0]["start_position"])
                    m3_ok = False
            goals_m3 = m3ep["goals_set"] if m3ep is not None else []
            pursue_mods = {m.strip() for m in args.m3_pursue.split(",") if m.strip()}
            mo = MultiObjectEpisode(
                [g["object_category"] for g in goals_m3], [g["object_category"] for g in goals_m3],
                [[np.asarray(p, dtype=np.float32) for p in g["reach_points"]] for g in goals_m3],
                [[np.asarray(g["position"], dtype=np.float32)] for g in goals_m3],
                num_agents, args.mo_order, args.mo_success_dist, bool(m3_ok and goals_m3),
                defer=(args.mo_on_msg == "defer"), own_sight=(args.mo_defer_own_sight == "on"),
                pursue=[g["modality"] in pursue_mods for g in goals_m3],
            )
            # Only the searched-for goals are named to the robots (an IIN goal's category is not
            # given by the benchmark, so it is never detected, claimed or put in the prompt).
            searched = list(dict.fromkeys(mo.names[t] for t in sorted(mo.pursued)))
            caption = " . ".join(searched) + " ." if searched else ""
            for policy in policies:
                setattr(policy, "_non_coco_caption", caption)
            logging.info("[mo] m3 targets=%s modalities=%s valid=%s order=%s", mo.cats,
                         [g["modality"] for g in goals_m3], mo.valid, args.mo_order)
        elif args.mo_targets > 0:
            base_ep = agent_episodes[0]
            mo_goals = scene_categories(env, base_ep)
            mo_start = get_agent_position(sim, agent_idx=0)

            # episode=None: habitat caches the goal set on the episode object, so passing
            # it would measure every target against the dataset target's view points.
            def _mo_reachable(vps, _s=mo_start):
                d = compute_geodesic_distance(sim, _s, vps, None)
                return d is not None and bool(np.isfinite(d))

            mo_cats, mo_valid = select_targets(
                mo_goals, str(getattr(base_ep, "object_category", "")),
                np.asarray(mo_start, dtype=np.float32), args.mo_targets, _mo_reachable,
                f"{scene_id}:{episode_id}:mo",
            )
            mo = MultiObjectEpisode(
                mo_cats, [GOAL_NAME_MAP.get(c, c) for c in mo_cats],
                [_view_points(mo_goals.get(c, [])) for c in mo_cats],
                [_centers(mo_goals.get(c, [])) for c in mo_cats],
                num_agents, args.mo_order, args.mo_success_dist, mo_valid,
                defer=(args.mo_on_msg == "defer"), own_sight=(args.mo_defer_own_sight == "on"),
            )
            logging.info("[mo] targets=%s valid=%s order=%s", mo_cats, mo_valid, args.mo_order)
        if args.gt_perception == "on" and mo is not None and m3_index is not None and m3ep is not None:
            # Which instances count as each searched target (M3 reach semantics): an ON goal is any
            # instance of its category (category_union), a TN goal only the described instance.
            _objs = {o.id: o for o in sim.semantic_scene.objects}
            _tids: Dict[str, set] = {}
            for _t in sorted(mo.pursued):
                _g = m3ep["goals_set"][_t]
                _o = _objs.get(_g.get("object_id"))
                if _o is None:
                    logging.warning("[gt-perception] goal %s not in semantic scene", _g.get("object_id"))
                    continue
                if _g.get("reach_semantics") == "category_union":
                    _cat = _o.category.name()
                    _ids = {int(x.semantic_id) for x in _objs.values() if x.category.name() == _cat}
                else:
                    _ids = {int(_o.semantic_id)}
                _tids.setdefault(mo.names[_t], set()).update(_ids)
            for policy in policies:
                policy._gt_target_ids = _tids
            logging.info("[gt-perception] target instances %s", {k: len(v) for k, v in _tids.items()})
        elif args.gt_perception == "on" and mo is None:
            # Single-target ObjectNav: the episode's goal objects (goal.object_id is the semantic
            # instance id). Raw HM3D labels ("armchair", "dining chair") would miss by name.
            _ids = {int(g.object_id) for g in (getattr(agent_episodes[0], "goals", None) or [])
                    if getattr(g, "object_id", None) is not None}
            for policy in policies:
                policy._gt_target_ids = {"*": _ids} if _ids else {}
            logging.info("[gt-perception] single-target goal instances=%d", len(_ids))
        for policy in policies:
            setattr(policy, "_mo_other_targets",
                    list(dict.fromkeys(mo.names[t] for t in sorted(mo.pursued))) if mo is not None else [])
            if mo is not None:
                # The policy resets itself on its first act(); clear the state the MO loop reads
                # before that, so nothing carries over from the previous episode.
                policy._object_map.reset()
                policy._mo_seen_frames = {}
                policy._reset_target_evidence()

        def _mo_known(i):
            return lambda t: bool(policies[i]._object_map.has_object(mo.names[t]))

        def _mo_advance(i):
            nxt = mo.advance(i, _mo_known(i))
            if nxt is not None:
                policies[i].mo_switch_target(mo.names[nxt])
                logging.info("[mo] robot=%d step=%d switch target=%s", i + 1, episode_steps, mo.cats[nxt])
            return nxt

        # Offline-only label for the [stop-veto] log line (is the candidate a real target?);
        # the policy never uses it for decisions.
        for agent_idx, policy in enumerate(policies):
            setattr(policy, "_debug_goal_dist", (
                lambda xy, _f=agent_origin_frames[agent_idx], _c=agent_goal_centers[agent_idx]:
                xz_distance_to_nearest(policy_xy_to_world(xy, _f), _c)
            ))
        agent_start_distances = [
            compute_agent_goal_distance(
                sim,
                i,
                agent_goal_view_points[i],
                agent_episodes[i],
            )
            for i in range(num_agents)
        ]
        if episode_min_path_length is None:
            valid_start_distances = [d for d in agent_start_distances if d is not None]
            if valid_start_distances:
                episode_min_path_length = max(valid_start_distances)
        agent_path_lengths = [0.0] * num_agents
        # Geodesic distance (to nearest goal view point, same as Habitat DISTANCE_TO_GOAL)
        # at the moment each agent issues its navigate STOP; lets native SR/SPL be
        # recomputed offline at any success distance.
        agent_stop_distances: List[Optional[float]] = [None] * num_agents
        # Stop diagnostics: which rule fired, straight-line x-z distance to the nearest
        # goal object centre, and steps since the robot last detected its target.
        agent_stop_rules: List[str] = [""] * num_agents
        agent_stop_object_dists: List[Optional[float]] = [None] * num_agents
        agent_stop_detect_ages: List[Optional[float]] = [None] * num_agents
        frame_check_error = 0.0
        agent_prev_positions = [get_agent_position(sim, agent_idx=i) for i in range(num_agents)]
        agent_start_goal_geodesics: List[List[Optional[float]]] = []
        for agent_idx in range(num_agents):
            geodesic_rows = precompute_agent_start_geodesics(
                sim,
                [agent_prev_positions[agent_idx]],
                agent_goal_centers[agent_idx],
                agent_episodes[agent_idx],
            )
            if geodesic_rows:
                agent_start_goal_geodesics.append(geodesic_rows[0])
            else:
                agent_start_goal_geodesics.append(
                    [None] * len(agent_goal_centers[agent_idx])
                )
        habitat_success = 0
        habitat_spl = 0.0
        habitat_stop_distance_xy: Optional[float] = None
        habitat_success_agent: Optional[int] = None
        habitat_success_step: Optional[int] = None
        habitat_path_length: Optional[float] = None
        habitat_min_path_length: Optional[float] = None
        mcoconav_success = 0
        mcoconav_spl = 0.0
        mcoconav_find_agent: Optional[int] = None
        mcoconav_find_step: Optional[int] = None
        mcoconav_path_length: Optional[float] = None
        mcoconav_min_path_length: Optional[float] = None
        mcoconav_frozen = False
        while True:
            agent_positions = [get_agent_position(sim, agent_idx=i) for i in range(num_agents)]
            agent_distances = [
                compute_agent_goal_distance(
                    sim,
                    i,
                    agent_goal_view_points[i],
                    agent_episodes[i],
                )
                for i in range(num_agents)
            ]
            if mo is not None:
                if not mo.valid:
                    termination_reason = "mo_invalid"
                    break
                mo_d = [
                    [
                        None if agent_positions[i] is None
                        else compute_geodesic_distance(sim, agent_positions[i], vps, None)
                        for vps in mo.view_points
                    ]
                    for i in range(num_agents)
                ]
                mo.observe_distances(mo_d)
                if m3_index is not None:
                    budget = float(m3ep.get("budget_geo") or 0.0) if m3ep is not None else 0.0
                    for i in range(num_agents):
                        if agent_positions[i] is not None and m3_last_pos[i] is not None:
                            m3_path[i] += float(np.linalg.norm(
                                np.asarray(agent_positions[i]) - np.asarray(m3_last_pos[i])))
                        m3_last_pos[i] = agent_positions[i]
                        if (args.m3_path_budget == "on" and budget > 0 and m3_path[i] >= budget
                                and not mo.stopped[i]):
                            mo.stop(i)
                            logging.info("[m3] robot=%d step=%d path budget %.1fm reached",
                                         i + 1, episode_steps, budget)
                for i in range(num_agents):
                    for msg in comms_manager.retrieve_found(i + 1):
                        t_msg, sender = int(msg["target"]), int(msg["robot_id"]) - 1
                        if msg.get("unclaim"):
                            if mo.unreceive(i, t_msg, episode_steps):
                                logging.info("[mo] robot=%d step=%d teammate withdrew claim, retake %s",
                                             i + 1, episode_steps, mo.cats[t_msg])
                                if mo.current[i] is None:
                                    _mo_advance(i)
                            continue
                        if msg.get("claim") and mo.keeps_own_claim(i, t_msg, sender):
                            continue
                        if (args.mo_keep_if_seen == "on" and args.mo_on_msg == "drop"
                                and t_msg not in mo.done_by[i] and _mo_known(i)(t_msg)):
                            logging.info("[mo] robot=%d step=%d keeps own sighting of %s despite teammate",
                                         i + 1, episode_steps, mo.cats[t_msg])
                            continue
                        mo.receive(i, t_msg, episode_steps, via_claim=bool(msg.get("claim")))
                    if mo.needs_advance(i, _mo_known(i)):
                        _mo_advance(i)
                if args.mo_switch_on_sight == "on":
                    for i in range(num_agents):
                        cur = mo.current[i]
                        if cur is not None and not _mo_known(i)(cur):
                            if mo.switch_to_known(i, _mo_known(i)) is not None:
                                policies[i].mo_switch_target(mo.names[mo.current[i]])
                                logging.info("[mo] robot=%d step=%d seen target=%s, switch from %s",
                                             i + 1, episode_steps, mo.cats[mo.current[i]], mo.cats[cur])
                if args.mo_claim_frames > 0:
                    for i in range(num_agents):
                        pol = policies[i]
                        if args.mo_keep_if_seen == "on":
                            for t in sorted(mo.my_claims[i]):
                                if not _mo_known(i)(t) and mo.retract(i, t):
                                    comms_manager.push_found(i + 1, {"robot_id": i + 1, "target": t, "unclaim": True})
                                    logging.info("[mo] robot=%d step=%d withdraw claim %s (candidate gone)",
                                                 i + 1, episode_steps, mo.cats[t])
                        for t in range(mo.k):
                            if t in mo.done_by[i] or t in mo.my_claims[i] or not _mo_known(i)(t):
                                continue
                            frames = (int(getattr(pol, "_target_detect_frames", 0)) if t == mo.current[i]
                                      else int(getattr(pol, "_mo_seen_frames", {}).get(mo.names[t], 0)))
                            if frames >= args.mo_claim_frames and mo.claim(i, t, episode_steps):
                                comms_manager.push_found(i + 1, {"robot_id": i + 1, "target": t, "claim": True})
                                logging.info("[mo] robot=%d step=%d claim target=%s frames=%d",
                                             i + 1, episode_steps, mo.cats[t], frames)
                agent_distances = [
                    None if mo.current[i] is None else mo_d[i][mo.current[i]]
                    for i in range(num_agents)
                ]
                if mo.all_found():
                    termination_reason = "mo_all_found"
                    break
                if all(mo.finished[i] or agent_no_frontiers[i] for i in range(num_agents)):
                    termination_reason = "mo_all_done"
                    break
            if all(agent_no_frontiers):
                termination_reason = "all_agents_no_frontier"
                break
            if episode_steps >= args.max_episode_length:
                termination_reason = f"max_steps_{args.max_episode_length}"
                break
            if env.episode_over:
                termination_reason = "env_episode_over"
                break

            actions: List[int] = []
            if len(obs_list) < num_agents:
                print(f"WARNING: Expected {num_agents} obs but got {len(obs_list)}. Duplicating last obs.")
                while len(obs_list) < num_agents:
                    obs_list.append(obs_list[-1])

            if args.oracle_map_merge == "on" and episode_steps >= 1:
                # ANALYSIS ONLY (privileged): map stitching with ground-truth poses (all robots
                # reset at step 0, so the shared object store starts empty each episode).
                stitch_maps(policies)
            success_stop_emitted = False
            for agent_idx in range(num_agents):
                if agent_no_frontiers[agent_idx] or (mo is not None and mo.finished[agent_idx]):
                    actions.append(ACTION_SET["WAIT"])
                    prev_actions[agent_idx] = torch.tensor(
                        [[int(TorchActionIDs.TURN_LEFT.item())]], dtype=torch.long
                    )
                    masks[agent_idx] = torch.ones_like(masks[agent_idx])
                    continue

                if args.oracle_shared_explored == "on":
                    # ANALYSIS ONLY: peers' explored areas, all maps in the shared episode frame.
                    _peer = None
                    for _j, _p in enumerate(policies):
                        _ex = getattr(getattr(_p, "_obstacle_map", None), "explored_area", None)
                        if _j == agent_idx or _ex is None:
                            continue
                        _peer = _ex.copy() if _peer is None else (_peer | _ex)
                    policies[agent_idx]._oracle_peer_explored = _peer
                agent_obs = obs_list[agent_idx]
                if args.gt_perception == "on":
                    # ANALYSIS ONLY: perfect detection from the semantic sensor (see policy _gt_detections).
                    # Instance ids: env.reset/step remap "semantic" to category indices and keep the
                    # raw frame as "semantic_instance"; refresh_agent_observations returns raw ids.
                    _sem = agent_obs.get("semantic_instance", agent_obs.get("semantic"))
                    if _sem is None:
                        raise KeyError("--gt_perception on needs the semantic sensor in the observation")
                    _sem = np.asarray(_sem)
                    policies[agent_idx]._gt_sem = _sem[..., 0] if _sem.ndim == 3 else _sem
                policy_input = prepare_policy_obs(agent_obs, args, env, agent_idx)
                if mo is not None:
                    policy_input["objectgoal"] = mo.names[mo.current[agent_idx]]
                with torch.no_grad():
                    action_tensor, hidden_states[agent_idx] = policies[agent_idx].act(
                        policy_input,
                        hidden_states[agent_idx],
                        prev_actions[agent_idx],
                        masks[agent_idx],
                    )
                if os.environ.get("GT_DEBUG") and mo is not None and mo.current[agent_idx] is not None:
                    # Debug only: where does this robot think its current target is (world frame)?
                    _pol = policies[agent_idx]
                    _t = mo.current[agent_idx]
                    _om = _pol._object_map
                    if _om.has_object(mo.names[_t]):
                        _cloud = _om.get_target_cloud(mo.names[_t])
                        _fr = agent_origin_frames[agent_idx]
                        _wc = policy_xy_to_world(np.median(_cloud[:, :2], axis=0), _fr)
                        _wt = policy_xy_to_world(_om.last_target_coord, _fr)
                        _wr = policy_xy_to_world(getattr(_pol, "_last_robot_xy", None), _fr)
                        logging.info(
                            "[gt-debug] robot=%d step=%d target=%s pts=%d cloud_to_goal=%s nav_to_goal=%s "
                            "robot_err=%s mode=%s",
                            agent_idx + 1, episode_steps, mo.cats[_t], len(_cloud),
                            format_optional_float(xz_distance_to_nearest(_wc, list(mo.centers[_t]))),
                            format_optional_float(xz_distance_to_nearest(_wt, list(mo.centers[_t]))),
                            format_optional_float(xz_distance_to_nearest(_wr, [agent_positions[agent_idx]])
                                                  if agent_positions[agent_idx] is not None else None),
                            str(getattr(_pol, "_policy_info", {}).get("mode", "")),
                        )
                policy_info = getattr(policies[agent_idx], "_policy_info", {})
                policy_mode = (
                    str(policy_info.get("mode", "")).lower()
                    if isinstance(policy_info, dict)
                    else ""
                )
                if isinstance(policy_info, dict) and bool(policy_info.get("target_detected", False)):
                    agent_object_found[agent_idx] = True
                    if not mcoconav_frozen and policy_mode != "initialize":
                        matched_goal = match_nearest_goal_center_xy(
                            agent_positions[agent_idx],
                            agent_goal_centers[agent_idx],
                            GOAL_DISTANCE_AXES[args.goal_distance_axes],
                        )
                        mcoconav_success = 1
                        mcoconav_find_agent = agent_idx + 1
                        mcoconav_find_step = episode_steps
                        mcoconav_path_length = float(agent_path_lengths[agent_idx])
                        if matched_goal is not None:
                            matched_goal_idx, _, _ = matched_goal
                            mcoconav_min_path_length = get_precomputed_goal_geodesic(
                                agent_start_goal_geodesics[agent_idx],
                                matched_goal_idx,
                            )
                        mcoconav_spl = compute_event_spl(
                            mcoconav_success,
                            mcoconav_min_path_length,
                            mcoconav_path_length,
                        )
                        mcoconav_frozen = True
                action_flat = torch.as_tensor(action_tensor).view(-1)
                if action_flat.numel() != 1:
                    raise ValueError(
                        "Expected PointNav to output one discrete action id, "
                        f"but got shape {tuple(action_tensor.shape)} with {action_flat.numel()} values."
                    )
                action_value = int(action_flat[0].item())
                is_stop_action = action_value == int(TorchActionIDs.STOP.item())
                distance_success = (
                    agent_distances[agent_idx] is not None
                    and float(agent_distances[agent_idx]) <= success_distance_m
                )
                agent_geodesic_success[agent_idx] = distance_success
                agent_policy_stop_called[agent_idx] = bool(
                    isinstance(policy_info, dict) and policy_info.get("stop_called", False)
                )
                frontier_stop = is_stop_action and is_no_frontier_signal(
                    policies[agent_idx], action_value
                )
                success_stop = (
                    is_stop_action
                    and policy_mode == "navigate"
                )
                stopping_policy = policies[agent_idx]
                robot_world = policy_xy_to_world(
                    getattr(stopping_policy, "_last_robot_xy", None), agent_origin_frames[agent_idx]
                )
                if robot_world is not None and agent_positions[agent_idx] is not None:
                    actual = np.asarray(agent_positions[agent_idx], dtype=np.float64)
                    frame_check_error = max(
                        frame_check_error,
                        float(np.hypot(robot_world[0] - actual[0], robot_world[2] - actual[2])),
                    )
                if success_stop and mo is not None:
                    # Multi-object: the STOP declares this robot's current target; the
                    # episode goes on (WAIT, not habitat STOP) and the robot moves on.
                    t = mo.declare(agent_idx, episode_steps, agent_distances[agent_idx])
                    logging.info(
                        "[mo] robot=%d step=%d declare target=%s dist=%s",
                        agent_idx + 1, episode_steps, mo.cats[t], format_optional_float(agent_distances[agent_idx]),
                    )
                    # --mo_msg_oracle (analysis only, offline label): broadcast only declarations
                    # the evaluator would accept, i.e. comm with perfectly precise messages.
                    if args.mo_msg_oracle != "on" or (
                            agent_distances[agent_idx] is not None
                            and agent_distances[agent_idx] <= mo.success_dist):
                        comms_manager.push_found(agent_idx + 1, {"robot_id": agent_idx + 1, "target": int(t)})
                    _mo_advance(agent_idx)
                    sim_action = ACTION_SET["WAIT"]
                elif frontier_stop and mo is not None and mo.switch_to_known(agent_idx, _mo_known(agent_idx)) is not None:
                    policies[agent_idx].mo_switch_target(mo.names[mo.current[agent_idx]])
                    logging.info("[mo] robot=%d step=%d no frontiers, switch to seen target=%s",
                                 agent_idx + 1, episode_steps, mo.cats[mo.current[agent_idx]])
                    sim_action = ACTION_SET["WAIT"]
                elif success_stop:
                    sim_action = stop_action
                    accepted_navigate_stop_flags[agent_idx] = True
                    agent_stop_distances[agent_idx] = agent_distances[agent_idx]
                    agent_stop_rules[agent_idx] = str(
                        policy_info.get("navigate_stop_reason", "unknown")
                        if isinstance(policy_info, dict) else "unknown"
                    )
                    agent_stop_object_dists[agent_idx] = xz_distance_to_nearest(
                        None if agent_positions[agent_idx] is None
                        else np.asarray(agent_positions[agent_idx], dtype=np.float64),
                        agent_goal_centers[agent_idx],
                    )
                    last_seen = getattr(stopping_policy, "_target_last_detect_step", None)
                    if last_seen is not None:
                        agent_stop_detect_ages[agent_idx] = float(
                            int(getattr(stopping_policy, "_num_steps", 0)) - 1 - int(last_seen)
                        )
                    if winner_agent_idx is None:
                        winner_agent_idx = agent_idx
                    success_stop_emitted = True
                elif frontier_stop:
                    agent_no_frontiers[agent_idx] = True
                    sim_action = ACTION_SET["WAIT"]
                else:
                    if is_stop_action:
                        sim_action = ACTION_SET["WAIT"]
                    else:
                        sim_action = torch_to_habitat.get(action_value, ACTION_SET["WAIT"])
                actions.append(sim_action)
                prev_actions[agent_idx] = torch.tensor([[action_value]], dtype=torch.long)
                masks[agent_idx] = torch.ones_like(masks[agent_idx])
                if (
                    same_start_split_enabled
                    and same_start_mode
                    and num_agents == 2
                    and agent_idx == 0
                    and getattr(policies[0], "_same_start_first_split_pending", False)
                ):
                    primary_frontier = getattr(
                        policies[0], "_same_start_last_selected_frontier", None
                    )
                    if primary_frontier is not None:
                        setattr(
                            policies[1],
                            "_same_start_partner_frontier",
                            np.asarray(primary_frontier, dtype=np.float32).copy(),
                        )
                if (
                    same_start_split_enabled
                    and same_start_mode
                    and num_agents == 2
                    and agent_idx == 1
                ):
                    if not bool(getattr(policies[1], "_same_start_first_split_pending", False)):
                        setattr(policies[0], "_same_start_first_split_pending", False)

            if overlap_logger is not None:
                overlap_logger.observe(policies, agent_origin_frames, episode_steps)
            if traj_writer is not None:
                for agent_idx, policy in enumerate(policies):
                    pos = agent_positions[agent_idx]
                    try:
                        rot = sim.agents[agent_idx].get_state().rotation
                        yaw = float(2.0 * np.arctan2(rot.y, rot.w))
                    except Exception:
                        yaw = float("nan")
                    frontier = getattr(policy, "_last_frontier", None)
                    fw = (policy_xy_to_world(frontier, agent_origin_frames[agent_idx])
                          if frontier is not None and np.any(np.asarray(frontier) != 0) else None)
                    dist = agent_distances[agent_idx]
                    traj_writer.writerow([
                        f"{args.exp_name}:{display_episode_index}", episode_steps, agent_idx,
                        "" if pos is None else f"{pos[0]:.3f}", "" if pos is None else f"{pos[2]:.3f}",
                        f"{yaw:.3f}", getattr(policy, "_last_mode", ""),
                        "" if fw is None else f"{fw[0]:.3f}", "" if fw is None else f"{fw[2]:.3f}",
                        "" if dist is None or not np.isfinite(dist) else f"{dist:.3f}",
                        f"{float(getattr(policy, '_frame_target_conf', 0.0)):.3f}",
                        "" if pos is None else f"{pos[1]:.3f}",
                    ])

            if any(agent_object_found):
                episode_object_found = True

            if success_stop_emitted:
                obs = env.step(actions)
                obs_list = ensure_agent_obs_list(obs)
                steps_total += 1
                episode_steps += 1
                update_agent_path_lengths(sim, agent_prev_positions, agent_path_lengths)
                episode_success = True
                winning_agent = winner_agent_idx if winner_agent_idx is not None else 0
                matched_goal = match_nearest_goal_center_xy(
                    agent_prev_positions[winning_agent],
                    agent_goal_centers[winning_agent],
                    GOAL_DISTANCE_AXES[args.goal_distance_axes],
                )
                if matched_goal is not None:
                    matched_goal_idx, _, matched_goal_dist_xy = matched_goal
                    matched_goal_dist_xy = matched_goal_dist_xy
                    habitat_stop_distance_xy = matched_goal_dist_xy
                    if matched_goal_dist_xy <= habitat_success_distance_xy_m:
                        habitat_success = 1
                        habitat_success_agent = winning_agent + 1
                        habitat_success_step = episode_steps
                        habitat_path_length = float(agent_path_lengths[winning_agent])
                        habitat_min_path_length = get_precomputed_goal_geodesic(
                            agent_start_goal_geodesics[winning_agent],
                            matched_goal_idx,
                        )
                        habitat_spl = compute_event_spl(
                            habitat_success,
                            habitat_min_path_length,
                            habitat_path_length,
                        )
                termination_reason = (
                    f"navigate_stop_agent_{winning_agent+1}"
                )
                break

            if all(agent_no_frontiers):
                termination_reason = "all_agents_no_frontier"
                break

            obs = env.step(actions)
            obs_list = ensure_agent_obs_list(obs)
            steps_total += 1
            episode_steps += 1
            update_agent_path_lengths(sim, agent_prev_positions, agent_path_lengths)

        if mo is not None:
            episode_success = mo.all_found()
            logging.info("[mo] result " + " ".join(f"{k}={v}" for k, v in zip(MultiObjectEpisode.FIELDS, mo.csv_row())))
        metrics = get_eval_metrics(env)
        spl_values = collect_metric_values(metrics, "spl")
        native_success_values = collect_metric_values(metrics, "success")
        if any(agent_object_found):
            episode_object_found = True
        for policy in policies:
            try:
                target_name = getattr(policy, "_target_object", "")
                obj_map = getattr(policy, "_object_map", None)
                if target_name and obj_map is not None and bool(obj_map.has_object(target_name)):
                    episode_object_found = True
                    break
            except Exception:
                continue
        if episode_success:
            episodes_success += 1
        habitat_successes += habitat_success
        habitat_spl_total += habitat_spl
        mcoconav_successes += mcoconav_success
        mcoconav_spl_total += mcoconav_spl
        if winner_agent_idx is not None:
            episode_path_length = agent_path_lengths[winner_agent_idx]
            winner_min_path = agent_start_distances[winner_agent_idx]
            if winner_min_path is not None:
                episode_min_path_length = winner_min_path
        else:
            episode_path_length = agent_path_lengths[0] if agent_path_lengths else 0.0
        episode_spl = max(spl_values) if spl_values else None
        habitat_success_metric = max(native_success_values) if native_success_values else None
        if episode_spl is not None:
            episodes_with_spl += 1
            spl_total += float(episode_spl)

        target_category = str(getattr(policies[0], "_target_object", "") or "")
        agent_commit_steps: List[Optional[float]] = []
        agent_commit_confs: List[Optional[float]] = []
        agent_commit_frames: List[Optional[float]] = []
        agent_commit_object_dists: List[Optional[float]] = []
        agent_detect_frames: List[Optional[float]] = []
        agent_max_confs: List[Optional[float]] = []
        agent_first_detect_steps: List[Optional[float]] = []
        agent_final_modes: List[str] = []
        for agent_idx, policy in enumerate(policies):
            commit_step = getattr(policy, "_target_commit_step", None)
            agent_commit_steps.append(None if commit_step is None else float(commit_step))
            agent_commit_confs.append(getattr(policy, "_target_commit_conf", None))
            frames = getattr(policy, "_target_commit_frames", None)
            agent_commit_frames.append(None if frames is None else float(frames))
            # Whether the object the robot committed to is a real target: x-z distance
            # from the committed map point (mapped to world) to the nearest goal centre.
            agent_commit_object_dists.append(xz_distance_to_nearest(
                policy_xy_to_world(getattr(policy, "_target_commit_xy", None),
                                   agent_origin_frames[agent_idx]),
                agent_goal_centers[agent_idx],
            ))
            agent_detect_frames.append(float(getattr(policy, "_target_detect_frames", 0)))
            agent_max_confs.append(float(getattr(policy, "_target_max_conf", 0.0)))
            first = getattr(policy, "_target_first_detect_step", None)
            agent_first_detect_steps.append(None if first is None else float(first))
            agent_final_modes.append(str(getattr(policy, "_last_mode", "") or ""))
        sr_pass_by_steps = int(episode_success and episode_steps <= args.max_episode_length)
        outcome = "success" if episode_success else "failure"
        steps_to_target = episode_steps if episode_success else "NA"
        spl_str = f"{episode_spl:.3f}" if episode_spl is not None else "NA"
        habitat_success_str = (
            f"{habitat_success_metric:.3f}" if habitat_success_metric is not None else "NA"
        )
        min_path_str = f"{episode_min_path_length:.3f}" if episode_min_path_length is not None else "NA"
        object_found_str = "yes" if episode_object_found else "no"
        no_frontier_agents = sum(agent_no_frontiers)
        comm_stats = comms_manager.stats()
        msg = (
            f"[episode {display_episode_index}/{total_selected_episodes}] "
            f"outcome={outcome} episode_steps={episode_steps} "
            f"path_length={episode_path_length:.3f} min_path_length={min_path_str} "
            f"steps_to_target={steps_to_target} spl={spl_str} sr_pass_by_steps={sr_pass_by_steps} "
            f"accepted_navigate_stop={accepted_navigate_stop_flags} "
            f"policy_stop_called={agent_policy_stop_called} "
            f"geodesic_success={agent_geodesic_success} "
            f"habitat_success={habitat_success_str} "
            f"same_start_mode={same_start_mode} "
            f"object_found={object_found_str} "
            f"termination={termination_reason} no_frontier_agents={no_frontier_agents}/{num_agents} "
            f"habitat_explicit_success={habitat_success} "
            f"habitat_explicit_spl={habitat_spl:.3f} "
            f"habitat_stop_distance_xy={format_optional_float(habitat_stop_distance_xy)} "
            f"habitat_success_agent={format_optional_int(habitat_success_agent)} "
            f"habitat_success_step={format_optional_int(habitat_success_step)} "
            f"habitat_path_length={format_optional_float(habitat_path_length)} "
            f"habitat_min_path_length={format_optional_float(habitat_min_path_length)} "
            f"mcoconav_success={mcoconav_success} "
            f"mcoconav_spl={mcoconav_spl:.3f} "
            f"mcoconav_find_agent={format_optional_int(mcoconav_find_agent)} "
            f"mcoconav_find_step={format_optional_int(mcoconav_find_step)} "
            f"mcoconav_path_length={format_optional_float(mcoconav_path_length)} "
            f"mcoconav_min_path_length={format_optional_float(mcoconav_min_path_length)} "
            f"comm_packets_attempted={comm_stats['attempted']} "
            f"comm_packets_dropped={comm_stats['dropped']} "
            f"comm_packet_deliveries={comm_stats['deliveries']} "
            f"comm_intent_deliveries={comm_stats['intent_deliveries']} "
            f"scene={scene_id} episode_id={episode_id}"
        )
        print(msg)
        logging.info(msg)
        with open(episode_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not csv_header_written:
                writer.writerow(
                    [
                        "episode_index",
                        "num_episodes",
                        "scene",
                        "episode_id",
                        "outcome",
                        "success_metric",
                        "sr_pass_by_steps",
                        "episode_steps",
                        "steps_to_target",
                        "path_length",
                        "min_path_length",
                        "spl_metric",
                        "accepted_navigate_stop",
                        "policy_stop_called",
                        "geodesic_success",
                        "habitat_success_metric",
                        "same_start_mode",
                        "object_found",
                        "habitat_success",
                        "habitat_spl",
                        "habitat_stop_distance_xy",
                        "habitat_success_agent",
                        "habitat_success_step",
                        "habitat_path_length",
                        "habitat_min_path_length",
                        "mcoconav_success",
                        "mcoconav_spl",
                        "mcoconav_find_agent",
                        "mcoconav_find_step",
                        "mcoconav_path_length",
                        "mcoconav_min_path_length",
                        "termination_reason",
                        "no_frontier_agents",
                        "run_seed",
                        "episode_seed",
                        "comm_packets_attempted",
                        "comm_packets_dropped",
                        "comm_packet_deliveries",
                        "native_stop_dist",
                        "native_final_dist",
                        "native_start_dist",
                        "native_path_length",
                        "target_category",
                        "stop_rule",
                        "stop_object_dist_xz",
                        "stop_detect_age",
                        "commit_step",
                        "commit_conf",
                        "commit_detect_frames",
                        "commit_object_dist_xz",
                        "detect_frames",
                        "max_detect_conf",
                        "first_detect_step",
                        "final_mode",
                        "frame_check_error",
                    ] + (GRID_FIELDS if overlap_logger is not None else [])
                    + (MultiObjectEpisode.FIELDS if args.mo_targets > 0 else [])
                    + (M3_FIELDS if m3_index is not None else [])
                )
                csv_header_written = True
            row = [
                display_episode_index,
                total_selected_episodes,
                scene_id,
                episode_id,
                outcome,
                float(episode_success),
                sr_pass_by_steps,
                episode_steps,
                steps_to_target,
                f"{episode_path_length:.6f}",
                "" if episode_min_path_length is None else f"{float(episode_min_path_length):.6f}",
                "" if episode_spl is None else f"{float(episode_spl):.6f}",
                "|".join(str(int(flag)) for flag in accepted_navigate_stop_flags),
                "|".join(str(int(flag)) for flag in agent_policy_stop_called),
                "|".join(str(int(flag)) for flag in agent_geodesic_success),
                "" if habitat_success_metric is None else f"{float(habitat_success_metric):.6f}",
                int(same_start_mode),
                object_found_str,
                int(habitat_success),
                f"{habitat_spl:.6f}",
                "" if habitat_stop_distance_xy is None else f"{float(habitat_stop_distance_xy):.6f}",
                "" if habitat_success_agent is None else str(int(habitat_success_agent)),
                "" if habitat_success_step is None else str(int(habitat_success_step)),
                "" if habitat_path_length is None else f"{float(habitat_path_length):.6f}",
                "" if habitat_min_path_length is None else f"{float(habitat_min_path_length):.6f}",
                int(mcoconav_success),
                f"{mcoconav_spl:.6f}",
                "" if mcoconav_find_agent is None else str(int(mcoconav_find_agent)),
                "" if mcoconav_find_step is None else str(int(mcoconav_find_step)),
                "" if mcoconav_path_length is None else f"{float(mcoconav_path_length):.6f}",
                "" if mcoconav_min_path_length is None else f"{float(mcoconav_min_path_length):.6f}",
                termination_reason,
                no_frontier_agents,
                args.seed,
                per_ep_seed,
                comm_stats["attempted"],
                comm_stats["dropped"],
                comm_stats["deliveries"],
                fmt_agent_floats(agent_stop_distances),
                fmt_agent_floats(agent_distances),
                fmt_agent_floats(agent_start_distances),
                fmt_agent_floats(agent_path_lengths),
                target_category,
                "|".join(agent_stop_rules),
                fmt_agent_floats(agent_stop_object_dists),
                fmt_agent_floats(agent_stop_detect_ages),
                fmt_agent_floats(agent_commit_steps),
                fmt_agent_floats(agent_commit_confs),
                fmt_agent_floats(agent_commit_frames),
                fmt_agent_floats(agent_commit_object_dists),
                fmt_agent_floats(agent_detect_frames),
                fmt_agent_floats(agent_max_confs),
                fmt_agent_floats(agent_first_detect_steps),
                "|".join(agent_final_modes),
                f"{frame_check_error:.4f}",
            ]
            if overlap_logger is not None:
                row.extend(overlap_logger.latest[field] for field in GRID_FIELDS)
            if args.mo_targets > 0:
                row.extend(mo.csv_row())
            if m3_index is not None:
                row.extend([
                    "" if m3ep is None else m3ep["episode_id"],
                    "" if m3ep is None else "|".join(g["modality"] for g in m3ep["goals_set"]),
                    "" if m3ep is None else f"{float(m3ep.get('budget_geo') or 0):.3f}",
                    "" if m3ep is None else f"{float(m3ep['routing']['oracle_makespan']):.3f}",
                    "|".join(f"{x:.3f}" for x in m3_path),
                    "" if m3ep is None else m3ep.get("stratum", ""),
                    "" if m3ep is None else m3ep["difficulty"].get("start_spacing_bucket", ""),
                ])
            writer.writerow(row)

    dt = time.time() - t0
    sr = episodes_success / max(num_episodes, 1)
    avg_spl = spl_total / max(episodes_with_spl, 1)
    habitat_sr = habitat_successes / max(num_episodes, 1)
    habitat_avg_spl = habitat_spl_total / max(num_episodes, 1)
    mcoconav_sr = mcoconav_successes / max(num_episodes, 1)
    mcoconav_avg_spl = mcoconav_spl_total / max(num_episodes, 1)
    summary = (
        f"[multi-eval] Done in {dt:.1f}s, FPS ~ {steps_total/max(dt,1e-6):.2f} "
        f"SR={sr:.3f} avg_SPL={avg_spl:.3f} "
        f"Habitat_SR={habitat_sr:.3f} Habitat_SPL={habitat_avg_spl:.3f} "
        f"MCoCoNav_SR={mcoconav_sr:.3f} MCoCoNav_SPL={mcoconav_avg_spl:.3f}"
    )
    print(summary)
    logging.info(summary)


if __name__ == "__main__":
    main()

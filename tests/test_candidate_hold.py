"""Single-holder candidate hold and the navigate STOP rules."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/vlfm"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vlfm.chrono_env.communication_manager import FusedFeatureExchangeManager  # noqa: E402
from test_frontier_coordination import make_policy  # noqa: E402

STOP, FORWARD, TURN_LEFT = 0, 1, 2
TARGET = "chair"


def make_robot(robot_id, manager, hold=True, hold_steps=5, frames=3, conf=0.7):
    p = make_policy(robot_id=robot_id, coordination=False)
    p._comm_manager = manager
    manager.register_agent(robot_id)
    p._candidate_hold_enabled = hold
    p._hold_steps = hold_steps
    p._hold = None
    p._peer_status = {}
    p._policy_info = {}
    p._stop_action = torch.tensor([[STOP]], dtype=torch.long)
    p._target_object = TARGET
    p._target_detect_frames = frames
    p._target_max_conf = conf
    p._target_blacklist = []
    p._object_map = SimpleNamespace(
        clouds={TARGET: np.array([[2.0, 0.0, 0.5, 1.0], [2.1, 0.1, 0.5, 1.0], [8.0, 0.0, 0.5, 1.0]])},
        last_target_coord=np.array([2.0, 0.0]),
    )
    p._pointnav_policy = Mock()
    p._last_goal = np.array([2.0, 0.0])
    p._reset_navigate_stop_gate()
    p._episode_step_budget = 500
    p._last_mode = "navigate"
    return p


def action_id(t):
    return int(torch.as_tensor(t).view(-1)[0].item())


GOAL = np.array([2.0, 0.0])


class CandidateHoldTests(unittest.TestCase):
    def setUp(self):
        self.manager = FusedFeatureExchangeManager()

    def test_disabled_hold_stops_as_before(self):
        a = make_robot(1, self.manager, hold=False)
        self.assertIsNone(a._weak_stop_override("stagnation_within_radius", GOAL))

    def test_weak_stop_holds_then_stops_after_fixed_steps(self):
        a = make_robot(1, self.manager, hold_steps=5)
        self.assertEqual(action_id(a._weak_stop_override("stagnation_within_radius", GOAL)), TURN_LEFT)
        for _ in range(4):
            a._num_steps += 1
            self.assertEqual(action_id(a._continue_hold(GOAL, 2.5)), TURN_LEFT)
        a._num_steps += 1
        self.assertEqual(action_id(a._continue_hold(GOAL, 2.5)), STOP)
        self.assertEqual(a._policy_info["navigate_stop_reason"], "stagnation_within_radius_hold_expired")

    def test_weaker_candidate_is_dropped_while_a_stronger_one_is_held(self):
        a = make_robot(1, self.manager, frames=6)
        b = make_robot(2, self.manager, frames=2)
        a._weak_stop_override("stagnation_within_radius", GOAL)
        a._after_act()                                   # announces the hold
        self.assertEqual(action_id(b._weak_stop_override("stagnation_within_radius", GOAL)), TURN_LEFT)
        self.assertIsNone(b._hold)
        self.assertEqual(len(b._object_map.clouds[TARGET]), 1)   # only the far point survives
        self.assertEqual(b._policy_info["navigate_stop_reason"], "released_to_peer")

    def test_stronger_new_candidate_takes_over_the_hold(self):
        a = make_robot(1, self.manager, frames=2)
        b = make_robot(2, self.manager, frames=6)
        a._weak_stop_override("stagnation_within_radius", GOAL)
        a._after_act()
        b._weak_stop_override("stagnation_within_radius", GOAL)  # B is stronger: B holds
        self.assertIsNotNone(b._hold)
        b._after_act()
        a._num_steps += 1
        self.assertEqual(action_id(a._continue_hold(GOAL, 2.5)), TURN_LEFT)
        self.assertIsNone(a._hold)                                # A released, explores
        a._after_act()
        self.assertEqual(self.manager.retrieve_status(2), [])     # only one holder announces

    def test_hold_never_runs_past_the_step_budget(self):
        a = make_robot(1, self.manager, hold_steps=30)
        a._num_steps = 497
        self.assertIsNone(a._weak_stop_override("stagnation_within_radius", GOAL))

    def test_released_candidate_is_not_readopted(self):
        a = make_robot(1, self.manager)
        a._release_target_candidate(GOAL)
        a._object_map.clouds[TARGET] = np.concatenate(
            [a._object_map.clouds[TARGET], [[2.05, 0.0, 0.5, 1.0]]])
        a._prune_blacklisted_targets()
        self.assertEqual(len(a._object_map.clouds[TARGET]), 1)


class FakePointNav:
    device = torch.device("cpu")

    def __init__(self, action):
        self.action = action

    def act_with_action_preferences(self, obs, masks, deterministic=True):
        prefs = torch.full((4,), -1.0)
        prefs[self.action] = 1.0
        return torch.tensor([[self.action]]), prefs, None

    def commit_action(self, *args):
        pass

    def reset(self):
        pass


def make_navigator(goal_distance, predicted):
    p = make_robot(1, FusedFeatureExchangeManager(), hold=False)
    p._pointnav_policy = FakePointNav(predicted)
    p._depth_image_shape = (224, 224)
    p._pointnav_stop_radius = 0.5
    p._pointnav_stop_enable_radius = 1.0
    p._pointnav_stop_consecutive_required = 3
    p._pointnav_stagnation_radius = 3.0
    p._pointnav_stagnation_steps = 10
    p._pointnav_stop_close_tracking_radius = 2.0
    p._pointnav_stop_overshoot_radius = 3.0
    p._called_stop = False
    p._last_goal = np.zeros(2)
    p._observations_cache = {
        "robot_xy": np.zeros(2), "robot_heading": 0.0,
        "nav_depth": torch.zeros(1, 64, 64, 1),
    }
    return p, np.array([goal_distance, 0.0])


class NavigateStopRuleTests(unittest.TestCase):
    def test_learned_stop_fires_after_three_consecutive_predictions(self):
        p, goal = make_navigator(0.8, STOP)
        reasons = []
        for _ in range(3):
            action = p._pointnav(goal, stop=True)
            reasons.append(p._policy_info.get("navigate_stop_reason"))
        self.assertEqual(reasons[:2], ["learned_stop_rejected"] * 2)
        self.assertEqual(reasons[2], "consecutive_learned_stop")
        self.assertEqual(action_id(action), STOP)

    def test_learned_stop_wins_over_a_stall_on_the_same_tick(self):
        p, goal = make_navigator(0.8, STOP)
        p._navigate_best_rho_recent = 0.8
        p._navigate_steps_since_rho_improvement = 9      # stall would fire this tick
        p._navigate_consecutive_stop_predictions = 2
        p._last_goal = goal.copy()
        p._pointnav(goal, stop=True)
        self.assertEqual(p._policy_info["navigate_stop_reason"], "consecutive_learned_stop")

    def test_stall_without_learned_stop_is_a_weak_stop(self):
        p, goal = make_navigator(2.5, FORWARD)
        p._last_goal = goal.copy()
        for _ in range(11):
            action = p._pointnav(goal, stop=True)
        self.assertEqual(p._policy_info["navigate_stop_reason"], "stagnation_within_radius")
        self.assertEqual(action_id(action), STOP)

    def test_stall_is_held_when_hold_is_enabled(self):
        p, goal = make_navigator(2.5, FORWARD)
        p._candidate_hold_enabled = True
        p._last_goal = goal.copy()
        for _ in range(11):
            action = p._pointnav(goal, stop=True)
        self.assertEqual(action_id(action), TURN_LEFT)
        self.assertEqual(p._policy_info["navigate_stop_reason"], "stagnation_within_radius_held")


if __name__ == "__main__":
    unittest.main()

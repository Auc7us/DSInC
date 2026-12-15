"""Appearance coordination: robots settle frontiers by comparing view descriptors only.

Each robot lives in its own odometry frame; nothing positional crosses the channel.
"""
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/vlfm"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vlfm.chrono_env.communication_manager import FusedFeatureExchangeManager  # noqa: E402
from test_frontier_coordination import make_policy  # noqa: E402


def descriptor(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(32, 256, generator=g), dim=-1)


def make_robot(robot_id, manager, ttl=5):
    p = make_policy(robot_id=robot_id, coordination=False)
    p._comm_manager = manager
    manager.register_agent(robot_id)
    p._appearance_coordination_enabled = True
    p._intent_threshold = 0.85
    p._intent_ttl = ttl
    p._camera_fov = math.radians(79.0)
    p._max_depth = 5.0
    p._view_memory = []
    p._peer_intents = {}
    p._yielded_to = {}
    p._intent_generation = 0
    p._last_intent_frontier = None
    p._observations_cache = {}
    return p


def look(p, xy, yaw, desc):
    p._observations_cache = {"robot_xy": np.asarray(xy, dtype=np.float32), "robot_heading": yaw}
    p._remember_view(desc)


def choose(p, pts, values, preferred=0):
    pts = np.asarray(pts, dtype=np.float32)
    robot_xy = p._observations_cache["robot_xy"]
    idx, _ = p._coordinate_frontier_choice(pts, list(values), robot_xy, preferred, tuple(values[:2]))
    p._broadcast_intent(pts[idx], values[idx], pts, list(values))
    return idx


HALL, KITCHEN = descriptor(1), descriptor(2)


class FrontierViewDescriptorTests(unittest.TestCase):
    def test_picks_latest_frame_whose_fov_covers_the_frontier(self):
        p = make_robot(1, FusedFeatureExchangeManager())
        look(p, (0, 0), 0.0, HALL)            # facing +x
        look(p, (0, 0), math.pi, KITCHEN)     # facing -x
        self.assertIs(p._frontier_view_descriptor(np.array([3.0, 0.5])), p._view_memory[0][2])
        self.assertIs(p._frontier_view_descriptor(np.array([-3.0, 0.0])), p._view_memory[1][2])
        self.assertIsNone(p._frontier_view_descriptor(np.array([0.0, 3.0])))   # never looked
        self.assertIsNone(p._frontier_view_descriptor(np.array([20.0, 0.0])))  # beyond range


class SettlementTests(unittest.TestCase):
    def setUp(self):
        self.manager = FusedFeatureExchangeManager()
        self.r1 = make_robot(1, self.manager)
        self.r2 = make_robot(2, self.manager)
        # Same start, but robot 2's odometry frame is rotated 90 deg and shifted:
        # the hall it sees lies along its own +y, the kitchen along its -y.
        look(self.r1, (0, 0), 0.0, HALL)
        look(self.r1, (0, 0), math.pi, KITCHEN)
        look(self.r2, (5, 5), math.pi / 2, HALL)
        look(self.r2, (5, 5), -math.pi / 2, KITCHEN)
        self.r1_pts = [(3, 0), (-3, 0)]       # hall, kitchen in robot 1's frame
        self.r2_pts = [(5, 8), (5, 2)]        # hall, kitchen in robot 2's frame

    def test_lower_value_robot_yields_to_peer_seen_through_appearance_only(self):
        self.assertEqual(choose(self.r1, self.r1_pts, [0.9, 0.5]), 0)
        self.assertEqual(choose(self.r2, self.r2_pts, [0.8, 0.5]), 1)   # yields the hall
        self.assertEqual(choose(self.r1, self.r1_pts, [0.9, 0.5]), 0)   # winner unaffected

    def test_equal_values_fall_to_lower_robot_id(self):
        choose(self.r1, self.r1_pts, [0.9, 0.5])
        self.assertEqual(choose(self.r2, self.r2_pts, [0.9, 0.5]), 1)

    def test_no_ping_pong_after_values_flip(self):
        choose(self.r1, self.r1_pts, [0.9, 0.5])
        self.assertEqual(choose(self.r2, self.r2_pts, [0.8, 0.5]), 1)
        for _ in range(4):
            # Robot 2's map now rates the hall higher than robot 1's intent value,
            # but it already yielded to robot 1 and keeps doing so while that intent is live.
            self.assertEqual(choose(self.r1, self.r1_pts, [0.7, 0.5]), 0)
            self.assertEqual(choose(self.r2, self.r2_pts, [0.95, 0.5]), 1)

    def test_robot_with_more_to_lose_keeps_the_frontier(self):
        # Robot 1 barely prefers the hall (.90 vs .89); robot 2 has a poor fallback.
        self.assertEqual(choose(self.r1, self.r1_pts, [0.90, 0.89]), 0)
        self.assertEqual(choose(self.r2, self.r2_pts, [0.80, 0.25]), 0)   # keeps the hall
        self.assertEqual(choose(self.r1, self.r1_pts, [0.90, 0.89]), 1)   # robot 1 yields
        self.assertEqual(choose(self.r2, self.r2_pts, [0.80, 0.25]), 0)

    def test_robot_without_alternative_keeps_the_frontier(self):
        choose(self.r1, self.r1_pts, [0.9, 0.5])
        self.assertEqual(choose(self.r2, self.r2_pts[:1], [0.1]), 0)
        self.assertEqual(choose(self.r1, self.r1_pts, [0.9, 0.5]), 1)

    def test_lock_releases_when_owner_changes_intent(self):
        choose(self.r1, self.r1_pts, [0.9, 0.5])
        self.assertEqual(choose(self.r2, self.r2_pts, [0.8, 0.5]), 1)
        self.assertIn(1, self.r2._yielded_to)
        look(self.r1, (0, 0), math.pi / 2, descriptor(9))        # robot 1 turns to a new area
        choose(self.r1, [(0, 3)], [0.95])                        # and commits elsewhere
        self.assertEqual(choose(self.r2, self.r2_pts, [0.8, 0.5]), 0)
        self.assertNotIn(1, self.r2._yielded_to)

    def test_distinct_views_do_not_conflict(self):
        r3 = make_robot(3, self.manager)
        look(r3, (0, 0), 0.0, descriptor(7))
        look(r3, (0, 0), math.pi, descriptor(8))
        choose(self.r1, self.r1_pts, [0.9, 0.5])
        self.assertEqual(choose(r3, self.r1_pts, [0.2, 0.1]), 0)
        self.assertIn(1, r3._peer_intents)   # it did hear robot 1, the views just differ

    def test_dropped_intents_mean_no_coordination(self):
        manager = FusedFeatureExchangeManager(drop_probability=1.0)
        r1, r2 = make_robot(1, manager), make_robot(2, manager)
        look(r1, (0, 0), 0.0, HALL)
        look(r2, (0, 0), 0.0, HALL)
        look(r2, (0, 0), math.pi, KITCHEN)
        choose(r1, [(3, 0)], [0.9])
        self.assertEqual(choose(r2, [(3, 0), (-3, 0)], [0.8, 0.5]), 0)
        self.assertEqual(manager.stats()["intents_dropped"], 2)

    def test_expired_intent_releases_the_yield(self):
        choose(self.r1, self.r1_pts, [0.9, 0.5])
        self.assertEqual(choose(self.r2, self.r2_pts, [0.8, 0.5]), 1)
        self.r2._num_steps += self.r2._intent_ttl + 1   # robot 1 went quiet
        self.assertEqual(choose(self.r2, self.r2_pts, [0.8, 0.5]), 0)
        self.assertEqual(self.r2._yielded_to, {})


class AppearanceNoveltyGateTests(unittest.TestCase):
    """The novelty gate decides 'split from the peer' from view descriptors alone."""

    def setUp(self):
        self.manager = FusedFeatureExchangeManager()
        self.r1 = make_robot(1, self.manager)
        self.r2 = make_robot(2, self.manager)
        for r in (self.r1, self.r2):
            r._novelty_gate_enabled = True
        look(self.r1, (0, 0), 0.0, HALL)
        look(self.r1, (0, 0), math.pi, KITCHEN)
        self.hall, self.kitchen = np.array([5.0, 0.0]), np.array([-5.0, 0.0])

    def peer_intends(self, desc):
        look(self.r2, (9, 9), 0.0, desc)
        self.r2._broadcast_intent(np.array([12.0, 9.0]), 0.8)
        self.r1._refresh_peer_intents()

    def gather_views(self, count):
        p = self.r1
        for _ in range(count + 1):
            p._obstacle_map.explored_area[0, int(p._independence_explored_cells or 0)] = True
            p._count_new_view()

    def advance(self, frontier, start_xy, end_xy):
        p = self.r1
        p._update_independence_evidence(frontier, np.asarray(start_xy, dtype=np.float32))
        self.gather_views(5)
        p._observations_cache["robot_xy"] = np.asarray(end_xy, dtype=np.float32)
        p._update_independence_evidence(frontier, np.asarray(end_xy, dtype=np.float32))

    def test_no_peer_intent_keeps_suppression_off(self):
        self.advance(self.hall, (0, 0), (2, 0))
        self.assertFalse(self.r1._novelty_suppression_active())

    def test_heading_for_the_place_the_peer_intends_keeps_it_off(self):
        self.peer_intends(HALL)
        self.advance(self.hall, (0, 0), (2, 0))
        self.assertFalse(self.r1._novelty_suppression_active())

    def test_distinct_view_plus_progress_plus_new_views_turns_it_on(self):
        self.peer_intends(HALL)
        with self.assertLogs(level="INFO") as logs:
            self.advance(self.kitchen, (0, 0), (-2, 0))
        self.assertTrue(self.r1._novelty_suppression_active())
        self.assertTrue(any("peer_view_similarity" in line and "state=active" in line
                            for line in logs.output))

    def test_distinct_view_without_progress_keeps_it_off(self):
        self.peer_intends(HALL)
        self.advance(self.kitchen, (0, 0), (0, 0))
        self.assertFalse(self.r1._novelty_suppression_active())

    def test_gate_off_means_suppression_from_the_start(self):
        self.r1._novelty_gate_enabled = False
        self.assertTrue(self.r1._novelty_suppression_active())


class DescriptorChoiceAndGateThresholdTests(unittest.TestCase):
    def setUp(self):
        self.manager = FusedFeatureExchangeManager()
        self.r1, self.r2 = make_robot(1, self.manager), make_robot(2, self.manager)

    def remember(self, p, xy, yaw, qseed, vit):
        p._observations_cache = {"robot_xy": np.asarray(xy, dtype=np.float32), "robot_heading": yaw}
        p._remember_view(descriptor(qseed), {"vit_mean": vit, "vit_cls": vit})

    def test_vit_descriptor_drives_matching_when_selected(self):
        shared_vit = torch.nn.functional.normalize(torch.ones(8), dim=-1)
        for r in (self.r1, self.r2):
            r._coord_descriptor = "vit_mean"
        # Different Q-Former tokens, identical ViT view: robots should see a conflict.
        self.remember(self.r1, (0, 0), 0.0, 1, shared_vit)
        self.remember(self.r1, (0, 0), math.pi, 2, torch.nn.functional.normalize(-torch.arange(8.0), dim=-1))
        self.remember(self.r2, (0, 0), 0.0, 3, shared_vit)
        self.remember(self.r2, (0, 0), math.pi, 4, torch.nn.functional.normalize(torch.arange(8.0) - 3, dim=-1))
        choose(self.r1, [(3, 0), (-3, 0)], [0.9, 0.5])
        self.assertEqual(choose(self.r2, [(3, 0), (-3, 0)], [0.8, 0.5]), 1)
        self.assertEqual(tuple(self.r1._view_memory[0][2].shape), (1, 8))

    def test_default_descriptor_is_qformer_tokens(self):
        self.remember(self.r1, (0, 0), 0.0, 1, torch.ones(8))
        self.assertEqual(tuple(self.r1._view_memory[0][2].shape), (32, 256))

    def test_gate_threshold_is_separate_from_intent_threshold(self):
        r = self.r1
        r._novelty_gate_enabled = True
        r._intent_threshold = 0.85
        look(r, (0, 0), 0.0, HALL)
        r._peer_intents = {2: ({"descriptor": HALL, "robot_id": 2}, r._num_steps)}
        frontier = np.array([3.0, 0.0])
        r._gate_threshold = 1.01          # everything counts as split
        r._update_independence_evidence(frontier, np.zeros(2, dtype=np.float32))
        self.assertIsNotNone(r._independence_anchor_xy)
        r._reset_independence_evidence()
        r._gate_threshold = None          # falls back to 0.85: identical view => not split
        r._update_independence_evidence(frontier, np.zeros(2, dtype=np.float32))
        self.assertIsNone(r._independence_anchor_xy)


class RelativeMatchTests(unittest.TestCase):
    def setUp(self):
        self.manager = FusedFeatureExchangeManager()
        self.r1, self.r2 = make_robot(1, self.manager), make_robot(2, self.manager)
        look(self.r1, (0, 0), 0.0, HALL)
        look(self.r1, (0, 0), math.pi, KITCHEN)
        look(self.r2, (5, 5), math.pi / 2, HALL)
        look(self.r2, (5, 5), -math.pi / 2, KITCHEN)
        self.r2._match_mode = "relative"

    def test_most_peer_like_candidate_is_yielded(self):
        self.r2._match_margin = 0.1
        choose(self.r1, [(3, 0), (-3, 0)], [0.9, 0.5])
        self.assertEqual(choose(self.r2, [(5, 8), (5, 2)], [0.8, 0.5]), 1)

    def test_no_yield_when_nothing_stands_out(self):
        self.r2._match_margin = 5.0                       # impossible margin
        choose(self.r1, [(3, 0), (-3, 0)], [0.9, 0.5])
        self.assertEqual(choose(self.r2, [(5, 8), (5, 2)], [0.8, 0.5]), 0)

    def test_needs_two_candidates_to_compare(self):
        self.r2._match_margin = 0.0
        choose(self.r1, [(3, 0), (-3, 0)], [0.9, 0.5])
        self.assertEqual(choose(self.r2, [(5, 8)], [0.8]), 0)


if __name__ == "__main__":
    unittest.main()

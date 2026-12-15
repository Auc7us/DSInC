"""--comm_peer_seen and --frontier_select utility.

peer-seen: a frontier whose own view matches a peer-broadcast place descriptor counts as
explored by that peer (position-free analog of the oracle's shared explored area).
utility: every decision takes argmax(value + coverage - travel), the oracle arm's rule.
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
from vlfm.utils.feature_fusion import compute_cosine_similarity  # noqa: E402
from test_appearance_coordination import descriptor, look, make_robot  # noqa: E402

HALL, KITCHEN, BEDROOM = descriptor(1), descriptor(2), descriptor(3)


def robot(peer_seen=True, select="value"):
    p = make_robot(1, FusedFeatureExchangeManager())
    p._appearance_coordination_enabled = False      # isolate the new mechanisms
    p._peer_seen_enabled = peer_seen
    p._peer_seen_threshold, p._peer_seen_beta, p._peer_seen_weight = 0.80, 0.02, 1.0
    p._frontier_select = select
    p._peer_feats_index = []
    p._frontier_cost_weight = 0.0
    p._frontier_coverage_weight = 0.0
    look(p, (0, 0), 0.0, HALL)            # frontier (3, 0) seen as HALL
    look(p, (0, 0), math.pi, KITCHEN)     # frontier (-3, 0) seen as KITCHEN
    return p


PTS = np.asarray([(3, 0), (-3, 0)], dtype=np.float32)


def choose(p, values, preferred=0):
    idx, _ = p._coordinate_frontier_choice(PTS, list(values), np.zeros(2, np.float32), preferred,
                                           tuple(values[:2]))
    return idx


class PeerSeenTests(unittest.TestCase):
    def test_no_peer_features_keeps_choice(self):
        self.assertEqual(choose(robot(), [0.9, 0.5]), 0)

    def test_frontier_matching_a_peer_place_is_given_up(self):
        p = robot()
        p._peer_feats_index = [HALL.clone(), BEDROOM.clone()]
        self.assertEqual(choose(p, [0.9, 0.5]), 1)
        self.assertGreater(p._peer_seen_last_sims[0], 0.99)
        self.assertLess(p._peer_seen_last_sims[1], 0.5)

    def test_unrelated_peer_places_do_not_change_choice(self):
        p = robot()
        p._peer_feats_index = [BEDROOM.clone()]
        self.assertEqual(choose(p, [0.9, 0.5]), 0)

    def test_all_frontiers_peer_seen_falls_back_to_value(self):
        p = robot()
        p._peer_feats_index = [HALL.clone(), KITCHEN.clone()]
        self.assertEqual(choose(p, [0.9, 0.5]), 0)

    def test_similarity_matches_compute_cosine_similarity(self):
        p = robot()
        mixed = torch.nn.functional.normalize(HALL + 0.7 * BEDROOM, dim=-1)
        p._peer_feats_index = [mixed]
        p._peer_seen_penalties(PTS)
        self.assertAlmostEqual(p._peer_seen_last_sims[0], compute_cosine_similarity(HALL, mixed), places=5)

    def test_disabled_is_a_no_op(self):
        p = robot(peer_seen=False)
        p._peer_feats_index = [HALL.clone()]
        self.assertEqual(choose(p, [0.9, 0.5]), 0)

    def test_unknown_view_gets_no_penalty(self):
        p = robot()
        p._peer_feats_index = [HALL.clone()]
        self.assertEqual(p._peer_seen_penalties(np.asarray([(0, 3)], np.float32)), [0.0])


class UtilitySelectTests(unittest.TestCase):
    def test_utility_rule_prefers_closer_frontier(self):
        p = robot(peer_seen=False, select="utility")
        p._frontier_cost_weight = 0.1
        pts = np.asarray([(10, 0), (-3, 0)], dtype=np.float32)
        idx, _ = p._coordinate_frontier_choice(pts, [0.9, 0.5], np.zeros(2, np.float32), 0, (0.9, 0.5))
        self.assertEqual(idx, 1)       # 0.9 - 1.0 < 0.5 - 0.3

    def test_value_rule_keeps_preferred(self):
        p = robot(peer_seen=False, select="value")
        p._frontier_cost_weight = 0.1
        pts = np.asarray([(10, 0), (-3, 0)], dtype=np.float32)
        idx, _ = p._coordinate_frontier_choice(pts, [0.9, 0.5], np.zeros(2, np.float32), 0, (0.9, 0.5))
        self.assertEqual(idx, 0)


if __name__ == "__main__":
    unittest.main()

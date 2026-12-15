"""Peer stop veto: view exchange, evidence scores and the veto decision."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/vlfm"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vlfm.chrono_env.communication_manager import FusedFeatureExchangeManager  # noqa: E402
from test_candidate_hold import make_robot, action_id, GOAL, TURN_LEFT  # noqa: E402


def desc(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(32, 256, generator=g)


def cfg(mode="on", tau=0.9, margin=0.0, strong=1.01, max_v=2):
    return {"mode": mode, "tau": tau, "margin": margin, "strong_conf": strong, "max_vetoes": max_v}


class StopVetoTests(unittest.TestCase):
    def setUp(self):
        self.m = FusedFeatureExchangeManager()
        self.a = make_robot(1, self.m, hold=False)
        self.b = make_robot(2, self.m, hold=False)
        for p in (self.a, self.b):
            p._reset_stop_veto_state()
            p._stop_veto_cfg = cfg()
            p._num_steps = 10

    def step(self, p, d, conf):
        p._last_view_desc = d
        p._frame_target_conf = conf
        p._exchange_views()

    def test_off_never_vetoes_or_sends(self):
        self.a._stop_veto_cfg = cfg("off")
        self.step(self.a, desc(1), 0.8)
        self.assertEqual(self.m.views_attempted, 0)
        self.assertIsNone(self.a._stop_veto(GOAL, "force_stop_radius"))

    def test_veto_when_peer_saw_same_view_without_detection(self):
        d = desc(1)
        self.step(self.b, d + 0.01 * desc(2), 0.0)   # peer: same view, no detection
        self.step(self.a, d, 0.7)                     # own detection view
        out = self.a._stop_veto(GOAL, "force_stop_radius")
        self.assertIsNotNone(out)
        self.assertEqual(action_id(out), TURN_LEFT)
        self.assertEqual(self.a._vetoes_used, 1)
        self.assertEqual(self.a._target_blacklist[0][0].tolist(), GOAL.tolist())
        self.assertIsNone(self.a._target_best_desc)

    def test_no_veto_when_peer_also_detected_it(self):
        d = desc(1)
        self.step(self.b, d + 0.01 * desc(2), 0.6)   # peer saw it and detected too
        self.step(self.a, d, 0.7)
        self.assertIsNone(self.a._stop_veto(GOAL, "force_stop_radius"))

    def test_no_veto_for_unrelated_peer_views(self):
        self.step(self.b, desc(5), 0.0)
        self.step(self.a, desc(1), 0.7)
        self.assertIsNone(self.a._stop_veto(GOAL, "force_stop_radius"))

    def test_shadow_logs_but_stops(self):
        self.a._stop_veto_cfg = cfg("shadow")
        self.b._stop_veto_cfg = cfg("shadow")
        d = desc(1)
        self.step(self.b, d, 0.0)
        self.step(self.a, d, 0.7)
        self.assertIsNone(self.a._stop_veto(GOAL, "force_stop_radius"))
        self.assertEqual(self.a._vetoes_used, 0)

    def test_budget_and_strong_conf(self):
        d = desc(1)
        self.step(self.b, d, 0.0)
        self.a._stop_veto_cfg = cfg(max_v=1)
        self.step(self.a, d, 0.7)
        self.assertIsNotNone(self.a._stop_veto(GOAL, "force_stop_radius"))
        self.step(self.a, d, 0.7)
        self.assertIsNone(self.a._stop_veto(GOAL, "force_stop_radius"))   # budget spent
        c = make_robot(3, FusedFeatureExchangeManager(), hold=False)
        c._reset_stop_veto_state(); c._stop_veto_cfg = cfg(strong=0.8)
        c._peer_view_descs, c._peer_view_dets = [d], [False]
        c._target_best_desc, c._target_max_conf = d, 0.85
        self.assertIsNone(c._stop_veto(GOAL, "force_stop_radius"))

    def test_force_stop_path_uses_veto(self):
        d = desc(1)
        self.step(self.b, d, 0.0)
        self.step(self.a, d, 0.7)
        self.a._observations_cache = {"robot_xy": GOAL.copy(), "robot_heading": 0.0,
                                      "nav_depth": torch.zeros(1, 224, 224, 1)}
        self.a._pointnav_policy.device = "cpu"
        self.a._depth_image_shape = (224, 224)
        self.a._pointnav_stop_radius = 0.5
        self.a._called_stop = False
        out = self.a._pointnav(GOAL, stop=True)
        self.assertEqual(action_id(out), TURN_LEFT)
        self.assertFalse(self.a._called_stop)


if __name__ == "__main__":
    unittest.main()


class EvidenceGateTests(unittest.TestCase):
    def setUp(self):
        self.m = FusedFeatureExchangeManager()
        self.a = make_robot(1, self.m, hold=False)
        self.b = make_robot(2, self.m, hold=False)
        for p in (self.a, self.b):
            p._reset_stop_veto_state()
            p._num_steps = 10

    def gate(self, mode="off", F=4, K=3, P=0.8, peer=False):
        c = cfg(mode, tau=2.0)
        c.update(min_frames=F, verify_steps=K, corroborate=P, peer=peer)
        return c

    def test_gate_off_by_default(self):
        self.a._stop_veto_cfg = cfg("off")
        self.a._target_detect_frames = 1
        self.assertIsNone(self.a._stop_veto(GOAL, "force_stop_radius"))

    def test_nocomm_holds_then_releases(self):
        self.a._stop_veto_cfg = self.gate()
        self.a._target_detect_frames = 2
        for _ in range(3):
            self.assertEqual(action_id(self.a._stop_veto(GOAL, "force_stop_radius")), TURN_LEFT)
            self.assertEqual(len(self.a._target_blacklist), 0)
        self.assertEqual(action_id(self.a._stop_veto(GOAL, "force_stop_radius")), TURN_LEFT)
        self.assertEqual(self.a._target_blacklist[0][0].tolist(), GOAL.tolist())
        self.assertEqual(self.a._verify_steps, 0)

    def test_nocomm_passes_once_frames_accumulate(self):
        self.a._stop_veto_cfg = self.gate()
        self.a._target_detect_frames = 2
        self.assertIsNotNone(self.a._stop_veto(GOAL, "force_stop_radius"))
        self.a._target_detect_frames = 4
        self.assertIsNone(self.a._stop_veto(GOAL, "force_stop_radius"))
        self.assertEqual(self.a._verify_steps, 0)

    def test_peer_corroboration_passes_gate(self):
        for p in (self.a, self.b):
            p._stop_veto_cfg = self.gate("on", peer=True)
        d = desc(1)
        self.b._last_view_desc, self.b._frame_target_conf = d + 0.01 * desc(2), 0.6
        self.b._exchange_views()
        self.a._last_view_desc, self.a._frame_target_conf = d, 0.7
        self.a._exchange_views()
        self.a._target_detect_frames = 1
        self.assertIsNone(self.a._stop_veto(GOAL, "force_stop_radius"))

    def test_uncorroborated_comm_robot_is_gated(self):
        for p in (self.a, self.b):
            p._stop_veto_cfg = self.gate("on", peer=True)
        self.b._last_view_desc, self.b._frame_target_conf = desc(5), 0.6
        self.b._exchange_views()
        self.a._last_view_desc, self.a._frame_target_conf = desc(1), 0.7
        self.a._exchange_views()
        self.a._target_detect_frames = 1
        self.assertEqual(action_id(self.a._stop_veto(GOAL, "force_stop_radius")), TURN_LEFT)


class StopArbitrationTests(unittest.TestCase):
    def setUp(self):
        self.m = FusedFeatureExchangeManager()
        self.a = make_robot(1, self.m, hold=False)
        self.b = make_robot(2, self.m, hold=False)
        for p in (self.a, self.b):
            p._reset_stop_veto_state()
            p._num_steps = 10
            c = cfg("on", tau=2.0)
            c.update(min_frames=0, peer=True, arb_margin=3, arb_steps=2)
            p._stop_veto_cfg = c

    def peer_state(self, cand, frames):
        self.b._last_mode = "navigate" if cand else "explore"
        self.b._target_detect_frames = frames
        self.b._last_view_desc = None
        self.b._exchange_views()
        self.a._last_view_desc = None
        self.a._exchange_views()

    def test_defers_to_stronger_peer_then_gives_up(self):
        self.peer_state(True, 9)
        self.a._target_detect_frames = 5
        self.assertEqual(action_id(self.a._stop_veto(GOAL, "force_stop_radius")), TURN_LEFT)
        self.assertEqual(action_id(self.a._stop_veto(GOAL, "force_stop_radius")), TURN_LEFT)
        self.assertIsNone(self.a._stop_veto(GOAL, "force_stop_radius"))
        self.assertEqual(len(self.a._target_blacklist), 0)

    def test_no_defer_when_peer_weaker_or_exploring(self):
        self.peer_state(True, 6)
        self.a._target_detect_frames = 5
        self.assertIsNone(self.a._stop_veto(GOAL, "force_stop_radius"))
        self.peer_state(False, 20)
        self.assertIsNone(self.a._stop_veto(GOAL, "force_stop_radius"))

    def test_off_without_margin(self):
        self.a._stop_veto_cfg["arb_margin"] = 0
        self.peer_state(True, 20)
        self.a._target_detect_frames = 1
        self.assertIsNone(self.a._stop_veto(GOAL, "force_stop_radius"))

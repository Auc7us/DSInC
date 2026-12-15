"""Offline calibration log: cosines next to true frontier distances; policy-invisible."""
import csv
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/vlfm"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vlfm.chrono_env.communication_manager import FusedFeatureExchangeManager  # noqa: E402
from vlfm.policy.shadow_match import ShadowMatchLogger, descriptor_cosines  # noqa: E402
from test_appearance_coordination import make_robot, descriptor  # noqa: E402


def vit(seed, dim=16):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(dim, generator=g), dim=-1)


def look(p, xy, yaw, seed):
    p._observations_cache = {"robot_xy": np.asarray(xy, dtype=np.float32), "robot_heading": yaw}
    p._remember_view(descriptor(seed), {"vit_cls": vit(seed), "vit_mean": vit(seed + 100)})


class ShadowMatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "shadow_pairs.csv"
        self.logger = ShadowMatchLogger(str(self.path), top_k=2)
        manager = FusedFeatureExchangeManager()
        self.r1, self.r2 = make_robot(1, manager), make_robot(2, manager)
        for r in (self.r1, self.r2):
            r._appearance_coordination_enabled = False   # privileged run: appearance off
            r._shadow_logger = self.logger
        self.logger.start_episode("s0:1", "scene", "7")

    def tearDown(self):
        self.tmp.cleanup()

    def rows(self):
        self.logger._fh.flush()
        return list(csv.DictReader(open(self.path)))

    def test_same_view_same_place_gives_cos_one_and_small_distance(self):
        look(self.r1, (0, 0), 0.0, 1)
        look(self.r2, (0, 1), 0.0, 1)
        pts = np.array([[3.0, 0.0], [-3.0, 0.0]])
        self.r1._shadow_record(pts, [0.9, 0.1], 0)
        self.r2._shadow_record(np.array([[3.0, 0.5], [0.0, -3.0]]), [0.8, 0.2], 0)
        rows = self.rows()
        self.assertEqual(len(rows), 2)                      # r2's 2 candidates vs r1's choice
        chosen = [r for r in rows if r["is_chosen"] == "1"][0]
        self.assertAlmostEqual(float(chosen["dist_frontiers"]), 0.5, places=3)
        for key in ("q", "q_pooled", "vit_cls", "vit_mean"):
            self.assertAlmostEqual(float(chosen[f"cos_{key}"]), 1.0, places=4)
        other = [r for r in rows if r["is_chosen"] == "0"][0]
        self.assertEqual(other["own_desc"], "0")            # r2 never looked at (0,-3)
        self.assertTrue(math.isnan(float(other["cos_q"])))

    def test_board_is_policy_invisible_and_cleared_per_episode(self):
        look(self.r1, (0, 0), 0.0, 1)
        self.r1._shadow_record(np.array([[3.0, 0.0]]), [0.9], 0)
        self.assertEqual(self.r2._peer_intents, {})
        self.logger.start_episode("s0:2", "scene", "8")
        self.assertEqual(self.logger.board, {})

    def test_stale_peer_entries_are_skipped(self):
        look(self.r1, (0, 0), 0.0, 1)
        look(self.r2, (0, 0), 0.0, 2)
        self.r1._shadow_record(np.array([[3.0, 0.0]]), [0.9], 0)
        self.r2._num_steps = self.r1._num_steps + 6
        self.r2._shadow_record(np.array([[3.0, 0.0]]), [0.9], 0)
        self.assertEqual(self.rows(), [])

    def test_cosines_handle_missing_descriptors(self):
        out = descriptor_cosines({"q": descriptor(1)}, None)
        self.assertTrue(all(math.isnan(v) for v in out.values()))


if __name__ == "__main__":
    unittest.main()

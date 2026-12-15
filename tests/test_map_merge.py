"""--oracle_map_merge: privileged map stitching (utils/map_merge.py)."""
from pathlib import Path
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/vlfm"))

from utils.map_merge import merge_obstacle_maps, share_object_maps, stitch  # noqa: E402
from vlfm.mapping.obstacle_map import ObstacleMap  # noqa: E402
from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap  # noqa: E402


def omap():
    m = ObstacleMap(min_height=0.15, max_height=0.88, area_thresh=1.5, agent_radius=0.18,
                    hole_area_thresh=100000, size=200)
    m.reset()
    return m


def cloud(x, n=5):
    pts = np.zeros((n, 4), np.float32)
    pts[:, 0], pts[:, 3] = x, 1.0
    return pts


class ObstacleMergeTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = omap(), omap()
        self.a._map[50, 50] = True
        self.b._map[150, 150] = True
        self.a.explored_area[10:20, 10:20] = True
        self.b.explored_area[100:110, 100:110] = True

    def test_union_of_obstacles_and_explored(self):
        merge_obstacle_maps([self.a, self.b])
        for m in (self.a, self.b):
            self.assertTrue(m._map[50, 50] and m._map[150, 150])
            self.assertTrue(m.explored_area[15, 15] and m.explored_area[105, 105])

    def test_navigable_recomputed_around_merged_obstacles(self):
        merge_obstacle_maps([self.a, self.b])
        self.assertFalse(self.a._navigable_map[150, 150])     # b's obstacle blocks a too
        self.assertTrue(self.a._navigable_map[100, 30])

    def test_maps_are_independent_copies(self):
        merge_obstacle_maps([self.a, self.b])
        self.a._map[5, 5] = True
        self.assertFalse(self.b._map[5, 5])

    def test_idempotent(self):
        merge_obstacle_maps([self.a, self.b])
        before = self.a.explored_area.copy()
        merge_obstacle_maps([self.a, self.b])
        np.testing.assert_array_equal(before, self.a.explored_area)

    def test_single_map_is_a_no_op(self):
        before = self.a._map.copy()
        merge_obstacle_maps([self.a])
        np.testing.assert_array_equal(before, self.a._map)


class ObjectShareTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = ObjectPointCloudMap(erosion_size=5), ObjectPointCloudMap(erosion_size=5)
        self.a.reset()
        self.b.reset()

    def test_peer_detection_becomes_known(self):
        self.b.clouds["bed"] = cloud(3.0)
        share_object_maps([self.a, self.b])
        self.assertTrue(self.a.has_object("bed"))
        self.assertIs(self.a.clouds, self.b.clouds)

    def test_same_class_clouds_concatenated_once(self):
        self.a.clouds["tv"] = cloud(1.0, 4)
        self.b.clouds["tv"] = cloud(2.0, 6)
        share_object_maps([self.a, self.b])
        share_object_maps([self.a, self.b])           # second call: already shared, no duplicates
        self.assertEqual(len(self.a.clouds["tv"]), 10)

    def test_later_detections_reach_everyone(self):
        share_object_maps([self.a, self.b])
        self.b.clouds["sofa"] = cloud(4.0)
        self.assertTrue(self.a.has_object("sofa"))

    def test_last_target_coord_stays_per_robot(self):
        share_object_maps([self.a, self.b])
        self.a.last_target_coord = np.array([1.0, 2.0])
        self.assertIsNone(self.b.last_target_coord)

    def test_reset_unlinks_for_the_next_episode(self):
        self.b.clouds["bed"] = cloud(3.0)
        share_object_maps([self.a, self.b])
        self.a.reset()
        self.b.reset()
        self.assertFalse(self.a.has_object("bed") or self.b.has_object("bed"))
        self.assertIsNot(self.a.clouds, self.b.clouds)


class StitchTests(unittest.TestCase):
    def test_stitch_merges_both(self):
        pols = [types.SimpleNamespace(_obstacle_map=omap(), _object_map=ObjectPointCloudMap(5)) for _ in range(3)]
        for p in pols:
            p._object_map.reset()
        pols[2]._obstacle_map.explored_area[60, 60] = True
        pols[1]._object_map.clouds["chair"] = cloud(2.0)
        stitch(pols)
        self.assertTrue(all(p._obstacle_map.explored_area[60, 60] for p in pols))
        self.assertTrue(all(p._object_map.has_object("chair") for p in pols))


if __name__ == "__main__":
    unittest.main()

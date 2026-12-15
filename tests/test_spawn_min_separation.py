import unittest
from types import SimpleNamespace

import numpy as np

from utils.spawn_additional_agent import _spawn_within_separation


class _PF:
    """Navigable points along the x axis; geodesic = |x - anchor x|."""

    def __init__(self, xs):
        self.xs = list(xs)

    def get_random_navigable_point(self):
        return np.array([self.xs.pop(0), 0.0, 0.0], dtype=np.float32)

    def get_random_navigable_point_near(self, circle_center, radius, max_tries):
        return np.array([0.5, 0.0, 0.0], dtype=np.float32)

    def is_navigable(self, p):
        return True

    def find_path(self, sp):
        sp.geodesic_distance = float(abs(sp.requested_end[0] - sp.requested_start[0]))
        return True


class _Sim:
    def __init__(self):
        self.state = SimpleNamespace(position=np.zeros(3, dtype=np.float32))

    def get_agent_state(self, i):
        return self.state

    def get_agent(self, i):
        return SimpleNamespace(set_state=lambda s, reset: None)


def _run(xs, lo, hi):
    env = SimpleNamespace()
    sp = SimpleNamespace(requested_start=np.zeros(3, dtype=np.float32), requested_end=None, geodesic_distance=0.0)
    p, d = _spawn_within_separation(env=env, sim=_Sim(), pf=_PF(xs), spath=sp, agent_index=1,
                                    anchor_position=np.zeros(3, dtype=np.float32), y_anchor=0.0,
                                    max_separation=hi, same_floor_eps=0.35, max_tries=len(xs),
                                    min_separation=lo)
    return d, env._last_spawn_randomization


class SpawnMinSeparationTests(unittest.TestCase):
    def test_first_point_in_band(self):
        d, info = _run([1.0, 3.0, 7.0, 9.0], 6.0, 30.0)
        self.assertEqual(d, 7.0)
        self.assertFalse(info["used_relaxed_best"])

    def test_closest_to_band_when_none_inside(self):
        d, info = _run([1.0, 4.0, 2.0], 6.0, 30.0)
        self.assertEqual(d, 4.0)
        self.assertTrue(info["used_relaxed_best"])

    def test_default_keeps_near_spawn(self):
        d, _ = _run([9.0], 0.0, 2.0)
        self.assertAlmostEqual(d, 0.5)


if __name__ == "__main__":
    unittest.main()

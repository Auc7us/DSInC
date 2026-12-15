import unittest
from types import SimpleNamespace

import numpy as np

from utils.multi_object import MultiObjectEpisode, select_targets


def _goal(y):
    vp = SimpleNamespace(agent_state=SimpleNamespace(position=[0.0, y, 0.0]))
    return SimpleNamespace(view_points=[vp], position=[0.0, y, 0.0])


def _episode(order="split", k=3, defer=False, own_sight=False):
    vps = [[np.zeros(3, dtype=np.float32)] for _ in range(k)]
    return MultiObjectEpisode(
        [f"c{i}" for i in range(k)], [f"n{i}" for i in range(k)], vps, vps,
        num_agents=2, order=order, success_dist=1.0, valid=True, defer=defer, own_sight=own_sight,
    )


class SelectTargetsTests(unittest.TestCase):
    def test_keeps_base_first_and_skips_other_floor(self):
        cats = {"bed": [_goal(0.0)], "chair": [_goal(0.1)], "tv": [_goal(3.0)], "sofa": [_goal(0.0)]}
        targets, valid = select_targets(cats, "bed", np.zeros(3), 3, lambda v: True, "s:1")
        self.assertTrue(valid)
        self.assertEqual(targets[0], "bed")
        self.assertEqual(sorted(targets[1:]), ["chair", "sofa"])

    def test_invalid_when_too_few_reachable(self):
        cats = {"bed": [_goal(0.0)], "tv": [_goal(3.0)]}
        _, valid = select_targets(cats, "bed", np.zeros(3), 2, lambda v: True, "s:1")
        self.assertFalse(valid)

    def test_deterministic(self):
        cats = {c: [_goal(0.0)] for c in ["a", "b", "c", "d", "e"]}
        t1, _ = select_targets(cats, "a", np.zeros(3), 3, lambda v: True, "s:7")
        t2, _ = select_targets(cats, "a", np.zeros(3), 3, lambda v: True, "s:7")
        self.assertEqual(t1, t2)


class MultiObjectEpisodeTests(unittest.TestCase):
    def test_split_order(self):
        mo = _episode("split")
        self.assertEqual(mo.current, [0, 2])
        self.assertEqual(_episode("same").current, [0, 0])

    def test_correct_and_wrong_declarations(self):
        mo = _episode()
        mo.declare(0, 10, 0.4)
        mo.declare(1, 12, 3.0)
        self.assertEqual(set(mo.found), {0})
        self.assertEqual(mo.csv_row()[MultiObjectEpisode.FIELDS.index("mo_wrong_decls")], 1)
        # the robot that declared wrongly still considers that target done
        self.assertIn(2, mo.done_by[1])

    def test_advance_prefers_seen_target(self):
        mo = _episode()
        mo.declare(0, 5, 0.2)
        self.assertEqual(mo.advance(0, lambda t: t == 2), 2)

    def test_received_target_is_dropped(self):
        mo = _episode()
        mo.receive(1, 2, 7)
        self.assertEqual(mo.advance(1, lambda t: False), 1)
        mo.receive(1, 1, 8)
        mo.receive(1, 0, 9)
        self.assertIsNone(mo.advance(1, lambda t: False))
        self.assertTrue(mo.finished[1])

    def test_all_found_and_min_dist(self):
        mo = _episode(k=2)
        mo.observe_distances([[5.0, None], [2.0, 0.5]])
        self.assertEqual(mo.min_dist, [2.0, 0.5])
        mo.declare(0, 3, 0.1)
        mo.advance(0, lambda t: False)
        mo.declare(0, 9, 0.9)
        self.assertTrue(mo.all_found())

    def test_switch_to_known(self):
        mo = _episode()
        self.assertIsNone(mo.switch_to_known(0, lambda t: False))
        self.assertEqual(mo.switch_to_known(0, lambda t: t == 1), 1)

    def test_claims(self):
        mo = _episode()
        self.assertTrue(mo.claim(0, 1, 4))
        self.assertFalse(mo.claim(0, 1, 5))
        mo.claim(1, 1, 4)
        self.assertTrue(mo.keeps_own_claim(0, 1, sender=1))
        self.assertFalse(mo.keeps_own_claim(1, 1, sender=0))
        row = mo.csv_row()
        self.assertEqual(row[MultiObjectEpisode.FIELDS.index("mo_claims")], "1:1:4;2:1:4")
        self.assertEqual(len(row), len(MultiObjectEpisode.FIELDS))

    def test_unclaim_restores_target(self):
        mo = _episode()
        mo.receive(0, 1, 3, via_claim=True)
        mo.receive(0, 2, 3)
        self.assertTrue(mo.unreceive(0, 1, 9))
        self.assertNotIn(1, mo.done_by[0])
        self.assertFalse(mo.unreceive(0, 2, 9))  # dropped for a declaration, not a claim
        mo.claim(1, 0, 2)
        self.assertTrue(mo.retract(1, 0))
        self.assertFalse(mo.retract(1, 0))

    def test_defer_keeps_target_last(self):
        mo = _episode(defer=True)
        mo.receive(0, 0, 3)
        self.assertNotIn(0, mo.done_by[0])
        self.assertTrue(mo.needs_advance(0))
        self.assertEqual(mo.advance(0, lambda t: False), 1)
        mo.declare(0, 5, 0.3)
        self.assertEqual(mo.advance(0, lambda t: False), 2)
        mo.declare(0, 9, 0.3)
        # only the deferred target is left: the robot goes back for it
        self.assertEqual(mo.advance(0, lambda t: False), 0)
        self.assertFalse(mo.needs_advance(0))
        self.assertFalse(mo.finished[0])

    def test_defer_switch_to_known_skips_deferred(self):
        mo = _episode(defer=True)
        mo.receive(0, 1, 2)
        self.assertIsNone(mo.switch_to_known(0, lambda t: t == 1))
        self.assertEqual(mo.switch_to_known(0, lambda t: t == 2), 2)

    def test_own_sight_keeps_seen_deferred_target(self):
        mo = _episode(defer=True, own_sight=True)
        mo.receive(0, 0, 3)
        # robot 1 has seen target 0 itself: the teammate message does not push it back
        self.assertFalse(mo.needs_advance(0, lambda t: t == 0))
        self.assertTrue(mo.needs_advance(0, lambda t: False))
        self.assertEqual(mo.advance(0, lambda t: t == 0), 0)
        self.assertEqual(mo.advance(0, lambda t: False), 1)
        # a deferred target it later sees itself is a switch-on-sight candidate again
        self.assertEqual(mo.switch_to_known(0, lambda t: t == 0), 0)

    def test_own_sight_off_unchanged(self):
        mo = _episode(defer=True)
        mo.receive(0, 0, 3)
        self.assertTrue(mo.needs_advance(0, lambda t: t == 0))
        self.assertEqual(mo.advance(0, lambda t: t == 0), 1)

    def test_defer_unclaim_restores(self):
        mo = _episode(defer=True)
        mo.receive(0, 2, 1, via_claim=True)
        self.assertTrue(mo.unreceive(0, 2, 4))
        self.assertNotIn(2, mo.deferred[0])

    def test_three_robot_queues(self):
        vps = [[np.zeros(3, dtype=np.float32)] for _ in range(4)]
        mo = MultiObjectEpisode([f"c{i}" for i in range(4)], [f"n{i}" for i in range(4)], vps, vps,
                                num_agents=3, order="split", success_dist=1.0, valid=True)
        self.assertEqual(mo.queues, [[0, 1, 2, 3], [3, 2, 1, 0], [2, 3, 0, 1]])
        self.assertEqual(mo.current, [0, 3, 2])

    def test_pursue_mask_and_stop(self):
        vps = [[np.zeros(3, dtype=np.float32)] for _ in range(4)]
        mo = MultiObjectEpisode([f"c{i}" for i in range(4)], [f"n{i}" for i in range(4)], vps, vps,
                                num_agents=2, order="split", success_dist=1.0, valid=True,
                                pursue=[True, False, True, True])
        self.assertEqual(mo.queues, [[0, 2, 3], [3, 2, 0]])
        mo.declare(0, 3, 0.1); mo.declare(1, 4, 0.1)
        self.assertFalse(mo.all_found())  # the unpursued goal still counts
        mo.receive(1, 2, 5, via_claim=True)
        mo.stop(1)
        self.assertTrue(mo.unreceive(1, 2, 6))
        self.assertTrue(mo.finished[1])
        self.assertIsNone(mo.advance(1, lambda t: False))
        self.assertFalse(mo.claim(1, 2, 7))
        self.assertFalse(mo.claim(0, 1, 7))          # not searched for: never claimed
        mo.receive(0, 1, 8)
        self.assertNotIn(1, mo.done_by[0])

    def test_nothing_to_pursue(self):
        vps = [[np.zeros(3, dtype=np.float32)]]
        mo = MultiObjectEpisode(["c"], ["n"], vps, vps, num_agents=2, order="split",
                                success_dist=1.0, valid=True, pursue=[False])
        self.assertEqual(mo.current, [None, None])
        self.assertTrue(all(mo.finished))


if __name__ == "__main__":
    unittest.main()

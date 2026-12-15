"""--comm_found_only: only category-only found-messages reach peers (descriptor ablation)."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/vlfm"))

from vlfm.chrono_env.communication_manager import FusedFeatureExchangeManager  # noqa: E402


def mgr(found_only):
    m = FusedFeatureExchangeManager(found_only=found_only)
    for a in (1, 2, 3):
        m.register_agent(a)
    return m


class FoundOnlyTests(unittest.TestCase):
    def test_descriptor_channels_cut(self):
        m = mgr(True)
        self.assertFalse(m.push(1, "feat"))
        self.assertFalse(m.push_intent(1, "intent"))
        self.assertFalse(m.push_status(1, "status"))
        self.assertFalse(m.push_view(1, "view"))
        for a in (2, 3):
            self.assertEqual(m.retrieve(a), [])
            self.assertEqual(m.retrieve_intents(a), [])
            self.assertEqual(m.retrieve_status(a), [])
            self.assertEqual(m.retrieve_views(a), [])
        self.assertEqual((m.packets_dropped, m.intents_dropped, m.status_dropped, m.views_dropped), (1, 1, 1, 1))

    def test_found_messages_still_delivered(self):
        m = mgr(True)
        self.assertTrue(m.push_found(1, {"robot_id": 1, "target": 2}))
        self.assertEqual(m.retrieve_found(2), [{"robot_id": 1, "target": 2}])
        self.assertEqual(m.retrieve_found(3), [{"robot_id": 1, "target": 2}])
        self.assertEqual(m.retrieve_found(1), [])

    def test_default_unchanged(self):
        m = mgr(False)
        self.assertTrue(m.push(1, "feat"))
        self.assertEqual(m.retrieve(2), ["feat"])
        self.assertTrue(m.push_intent(1, "i"))
        self.assertEqual(m.retrieve_intents(3), ["i"])

    def test_survives_reset(self):
        m = mgr(True)
        m.reset(seed=3)
        self.assertFalse(m.push(1, "feat"))
        self.assertEqual(m.retrieve(2), [])


if __name__ == "__main__":
    unittest.main()

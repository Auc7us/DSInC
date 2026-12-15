import gzip
import json
import os
import tempfile
import unittest

from utils.m3 import M3Index, convert


def _ep(eid, scene="hm3d/val//00862-ABC/ABC.basis.glb"):
    return {"episode_id": eid, "scene_id": scene, "num_agents": 2,
            "agents": [{"start_position": [1.0, 0.1, 2.0], "start_rotation": [0, 0, 0, 1]},
                       {"start_position": [3.0, 0.1, 2.0], "start_rotation": [0, 0, 0, 1]}],
            "goals_set": []}


class M3Tests(unittest.TestCase):
    def test_convert_and_lookup(self):
        with tempfile.TemporaryDirectory() as d:
            m3 = os.path.join(d, "m3.json.gz")
            with gzip.open(m3, "wt") as fh:
                json.dump({"episodes": [_ep("ABC_00009"), _ep("ABC_00002")]}, fh)
            src = os.path.join(d, "val", "content")
            os.makedirs(src)
            with gzip.open(os.path.join(src, "ABC.json.gz"), "wt") as fh:
                json.dump({"episodes": [{"episode_id": "5", "scene_id": "hm3d_v0.2/val/00862-ABC/ABC.basis.glb",
                                         "start_position": [0, 0, 0], "start_rotation": [0, 0, 0, 1],
                                         "object_category": "bed"}], "goals_by_category": {}}, fh)
            with gzip.open(os.path.join(d, "val", "val.json.gz"), "wt") as fh:
                json.dump({"episodes": [], "category_to_task_category_id": {"bed": 1}}, fh)
            out = os.path.join(d, "out")
            self.assertEqual(convert(m3, src, out), {"ABC": 2})
            with gzip.open(os.path.join(out, "content", "ABC.json.gz"), "rt") as fh:
                eps = json.load(fh)["episodes"]
            self.assertEqual([e["episode_id"] for e in eps], ["0", "1"])
            idx = M3Index(os.path.join(out, "m3_episodes.json.gz"))
            self.assertEqual(idx.lookup("hm3d_v0.2/val/00862-ABC/ABC.basis.glb", "0")["episode_id"], "ABC_00002")
            self.assertEqual(idx.lookup("x/ABC.basis.glb", 1)["episode_id"], "ABC_00009")
            self.assertIsNone(idx.lookup("x/OTHER.basis.glb", "0"))
            self.assertIsNone(idx.lookup("x/ABC.basis.glb", "2"))
            out2 = os.path.join(d, "out2")
            self.assertEqual(convert(m3, src, out2, keep=lambda e: e["episode_id"] != "ABC_00002"), {"ABC": 1})
            idx2 = M3Index(os.path.join(out2, "m3_episodes.json.gz"))
            self.assertEqual(idx2.lookup("x/ABC.basis.glb", "0")["episode_id"], "ABC_00009")


if __name__ == "__main__":
    unittest.main()

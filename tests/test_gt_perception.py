"""GT perception (analysis only): detections and masks from the semantic frame."""
from pathlib import Path
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/vlfm"))

from vlfm.policy.base_objectnav_policy_DSInC import BaseObjectNavPolicy  # noqa: E402


class FakeSAM:
    calls = 0

    def segment_bbox(self, rgb, bbox):
        FakeSAM.calls += 1
        return np.zeros(rgb.shape[:2], dtype=bool)


def robot(sem, id2cat, min_px=4):
    r = types.SimpleNamespace(_gt_sem=sem, _gt_id2cat=id2cat, _gt_min_px=min_px, _mobile_sam=FakeSAM())
    r._gt_detections = types.MethodType(BaseObjectNavPolicy._gt_detections, r)
    r._segment_bbox = types.MethodType(BaseObjectNavPolicy._segment_bbox, r)
    return r


class GTPerceptionTests(unittest.TestCase):
    def setUp(self):
        sem = np.zeros((10, 20), dtype=np.int32)
        sem[2:5, 3:7] = 7      # chair, 12 px
        sem[6:8, 10:12] = 8    # chair, 4 px
        sem[0:1, 0:2] = 9      # chair, 2 px (below min)
        sem[5:9, 15:20] = 3    # sofa
        self.sem = sem
        self.id2cat = {7: "chair", 8: "chair", 9: "chair", 3: "sofa"}
        self.rgb = np.zeros((10, 20, 3), dtype=np.uint8)

    def test_one_box_per_visible_instance(self):
        r = robot(self.sem, self.id2cat)
        d = r._gt_detections(self.rgb, ["chair"])
        self.assertEqual(d.phrases, ["chair", "chair"])
        boxes = sorted(tuple(np.round(b.numpy() * [20, 10, 20, 10]).astype(int)) for b in d.boxes)
        self.assertEqual(boxes, [(3, 2, 7, 5), (10, 6, 12, 8)])
        self.assertTrue(bool((d.logits == 1).all()))

    def test_mask_is_instance_mask_not_sam(self):
        r = robot(self.sem, self.id2cat)
        d = r._gt_detections(self.rgb, ["sofa"])
        FakeSAM.calls = 0
        m = r._segment_bbox(self.rgb, (d.boxes[0].numpy() * [20, 10, 20, 10]).tolist())
        self.assertEqual(FakeSAM.calls, 0)
        self.assertEqual(m.dtype, np.uint8)
        self.assertTrue(np.array_equal(m, (self.sem == 3).astype(np.uint8)))

    def test_single_target_goal_instances_override_names(self):
        r = robot(self.sem, {7: "armchair", 8: "dining chair", 9: "chair", 3: "sofa"})
        r._gt_target_ids = {"*": {7, 8}}
        d = r._gt_detections(self.rgb, ["chair"])
        self.assertEqual(len(d.phrases), 2)           # both goal instances, despite raw labels
        r._gt_target_ids = {"*": {3}}
        self.assertEqual(r._gt_detections(self.rgb, ["couch"]).phrases, ["couch"])

    def test_named_target_ids_take_precedence_over_star(self):
        r = robot(self.sem, self.id2cat)
        r._gt_target_ids = {"chair": {8}, "*": {7, 3}}
        self.assertEqual(r._gt_detections(self.rgb, ["chair"]).num_detections, 1)

    def test_absent_category_and_resize(self):
        r = robot(self.sem, self.id2cat)
        self.assertEqual(r._gt_detections(self.rgb, ["bed"]).num_detections, 0)
        big = np.zeros((20, 40, 3), dtype=np.uint8)
        d = r._gt_detections(big, ["sofa"])
        self.assertEqual(d.num_detections, 1)

    def test_target_instances_override_names(self):
        r = robot(self.sem, self.id2cat)
        r._gt_target_ids = {"chair": {8}, "sofa_alias": {3}}
        d = r._gt_detections(self.rgb, ["chair"])
        self.assertEqual(d.num_detections, 1)          # only the described instance
        self.assertEqual(r._gt_detections(self.rgb, ["sofa_alias"]).phrases, ["sofa_alias"])

    def test_new_frame_resets_cache(self):
        r = robot(self.sem, self.id2cat)
        r._gt_detections(self.rgb, ["chair"])
        r._gt_sem = np.zeros_like(self.sem)
        self.assertEqual(r._gt_detections(self.rgb, ["chair"]).num_detections, 0)
        self.assertEqual(r._gt_masks, {})


if __name__ == "__main__":
    unittest.main()

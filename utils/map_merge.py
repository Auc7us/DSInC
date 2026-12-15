"""ANALYSIS ONLY (privileged): map stitching with ground-truth poses.

Every robot's maps live in the shared episode frame (--gps_origin episode), so stitching is a
cell-wise union: obstacles and explored area are OR-ed into every robot's obstacle map (its
navigable map recomputed from the merged obstacles), and all robots share one object-detection
store, so a target any robot has seen is known to all. Value maps stay per robot (each robot
scores frontiers for its own current target). Frontiers are recomputed from the merged map at
each robot's next map update.
"""
from typing import Sequence

import cv2
import numpy as np


def merge_obstacle_maps(maps: Sequence) -> None:
    """OR obstacles and explored area of all maps into each map (in place)."""
    if len(maps) < 2:
        return
    obstacles = np.logical_or.reduce([np.asarray(m._map, dtype=bool) for m in maps])
    explored = np.logical_or.reduce([np.asarray(m.explored_area, dtype=bool) for m in maps])
    for m in maps:
        m._map = obstacles.copy()
        m._navigable_map = 1 - cv2.dilate(
            obstacles.astype(np.uint8), m._navigable_kernel, iterations=1).astype(bool)
        m.explored_area = explored.copy()
        m.explored_area[m._navigable_map == 0] = 0


def share_object_maps(object_maps: Sequence) -> None:
    """Point every object map at one detection store (the first map's), adding the others'
    detections to it once. Call only after all robots have reset for the episode, or a stale
    store from the previous episode would be merged in."""
    if len(object_maps) < 2:
        return
    shared = object_maps[0].clouds
    for om in object_maps[1:]:
        if om.clouds is shared:
            continue
        for name, pts in om.clouds.items():
            if len(pts) == 0:
                continue
            shared[name] = np.concatenate((shared[name], pts), axis=0) if name in shared else pts
        om.clouds = shared


def stitch(policies: Sequence) -> None:
    merge_obstacle_maps([p._obstacle_map for p in policies])
    share_object_maps([p._object_map for p in policies])

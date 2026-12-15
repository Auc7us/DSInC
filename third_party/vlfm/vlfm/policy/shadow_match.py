"""Offline-only calibration log for appearance matching.

Runs alongside any comm configuration. Each robot publishes, on a board that only
this logger reads, the frontier it chose plus its own-view descriptors of it. Each
step every robot compares its top candidates against the peers' latest entries and
writes one row per pair: the descriptor cosines (Q-Former as deployed, pooled
Q-Former, ViT CLS, ViT patch mean) next to the true distance between the two
frontiers. The policy never reads the board; distances are only meaningful when the
robots share a frame (--gps_origin episode), which the run must guarantee.
"""
from __future__ import annotations

import csv
import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from vlfm.utils.feature_fusion import compute_cosine_similarity

DESCRIPTOR_KEYS = ("q", "q_pooled", "vit_cls", "vit_mean")
COLUMNS = [
    "shard_episode", "scene", "episode_id", "step", "robot", "peer", "peer_age",
    "cand_rank", "is_chosen", "cand_value", "peer_value", "dist_frontiers",
    "dist_robots", "own_desc", "peer_desc",
] + [f"cos_{k}" for k in DESCRIPTOR_KEYS]


def descriptor_cosines(a: Optional[Dict], b: Optional[Dict]) -> Dict[str, float]:
    out = {k: math.nan for k in DESCRIPTOR_KEYS}
    if not a or not b:
        return out
    if a.get("q") is not None and b.get("q") is not None:
        out["q"] = float(compute_cosine_similarity(a["q"], b["q"]))
        pa = F.normalize(a["q"].float().mean(dim=0), dim=-1)
        pb = F.normalize(b["q"].float().mean(dim=0), dim=-1)
        out["q_pooled"] = float((pa * pb).sum())
    for key in ("vit_cls", "vit_mean"):
        if a.get(key) is not None and b.get(key) is not None:
            out[key] = float((a[key].float().view(-1) * b[key].float().view(-1)).sum())
    return out


class ShadowMatchLogger:
    def __init__(self, path: str, top_k: int = 6, peer_ttl: int = 5):
        self.top_k = int(top_k)
        self.peer_ttl = int(peer_ttl)
        self.board: Dict[int, Dict] = {}
        self.episode = {"shard_episode": "", "scene": "", "episode_id": ""}
        self._fh = open(path, "a", newline="")
        self._writer = csv.writer(self._fh)
        if self._fh.tell() == 0:
            self._writer.writerow(COLUMNS)
        self.rows = 0

    def start_episode(self, shard_episode: str, scene: str, episode_id: str) -> None:
        self.board.clear()
        self.episode = {"shard_episode": shard_episode, "scene": scene, "episode_id": episode_id}
        self._fh.flush()

    def record(self, robot_id: int, step: int, robot_xy, sorted_pts, sorted_values,
               chosen_idx: int, lookup) -> None:
        """lookup(frontier_xy) -> descriptor dict or None (own most recent view of it)."""
        pts = np.asarray(sorted_pts, dtype=np.float32)[:, :2]
        idxs = list(range(min(self.top_k, len(pts))))
        if chosen_idx not in idxs:
            idxs.append(int(chosen_idx))
        own = {i: lookup(pts[i]) for i in idxs}
        robot_xy = np.asarray(robot_xy, dtype=np.float32)[:2]
        for peer_id, entry in self.board.items():
            if peer_id == robot_id or step - entry["step"] > self.peer_ttl:
                continue
            for rank, i in enumerate(idxs):
                cos = descriptor_cosines(own[i], entry["desc"])
                self._writer.writerow([
                    self.episode["shard_episode"], self.episode["scene"], self.episode["episode_id"],
                    step, robot_id, peer_id, step - entry["step"], i, int(i == chosen_idx),
                    f"{float(sorted_values[i]):.5f}", f"{entry['value']:.5f}",
                    f"{float(np.linalg.norm(pts[i] - entry['frontier'])):.3f}",
                    f"{float(np.linalg.norm(robot_xy - entry['robot_xy'])):.3f}",
                    int(own[i] is not None), int(entry["desc"] is not None),
                ] + [f"{cos[k]:.5f}" for k in DESCRIPTOR_KEYS])
                self.rows += 1
        self.board[robot_id] = {
            "step": step,
            "frontier": pts[chosen_idx].copy(),
            "value": float(sorted_values[chosen_idx]),
            "robot_xy": robot_xy.copy(),
            "desc": own[chosen_idx],
        }

    def close(self) -> None:
        self._fh.flush()
        self._fh.close()

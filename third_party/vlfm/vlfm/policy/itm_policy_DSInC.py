# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

import os
import math
import logging
from typing import Any, Dict, List, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from vlfm.mapping.frontier_map import FrontierMap
from vlfm.mapping.value_map import ValueMap
from vlfm.policy.base_objectnav_policy_DSInC import BaseObjectNavPolicy
from vlfm.policy.utils.acyclic_enforcer import AcyclicEnforcer
from vlfm.utils.geometry_utils import closest_point_within_threshold
from vlfm.utils.feature_fusion import FusionWindow, per_query_gated_fusion, compute_cosine_similarity
from vlfm.vlm.blip2itm import BLIP2ITMClient
from vlfm.vlm.detections import ObjectDetections
import matplotlib.pyplot as plt
import time

try:
    from habitat_baselines.common.tensor_dict import TensorDict
except Exception:
    pass

PROMPT_SEPARATOR = "|"


class BaseITMPolicy(BaseObjectNavPolicy):
    _target_object_color: Tuple[int, int, int] = (0, 255, 0)
    _selected__frontier_color: Tuple[int, int, int] = (0, 255, 255)
    _frontier_color: Tuple[int, int, int] = (0, 0, 255)
    _circle_marker_thickness: int = 2
    _circle_marker_radius: int = 5
    _last_value: float = float("-inf")
    _last_frontier: np.ndarray = np.zeros(2)

    @staticmethod
    def _vis_reduce_fn(i: np.ndarray) -> np.ndarray:
        return np.max(i, axis=-1)

    def __init__(
        self,
        text_prompt: str,
        use_max_confidence: bool = True,
        sync_explored_areas: bool = False,
        comm_fuse_window: int = 8,
        comm_novelty_threshold: float = 0.85,
        comm_novelty_beta: float = 0.003,
        comm_schedule: str = "legacy",
        comm_fusion_mode: str = "legacy",
        comm_fusion_mu: float = None,
        comm_fusion_beta: float = None,
        comm_redundancy_patience: int = 5,
        comm_embedding_log_dir: str = "",
        comm_frontier_coordination: bool = False,
        comm_frontier_conflict_radius: float = 2.0,
        comm_frontier_cost_weight: float = 0.1,
        comm_frontier_coverage_weight: float = 0.5,
        comm_novelty_gate: bool = False,
        comm_independence_progress_m: float = 1.5,
        comm_independence_views: int = 5,
        comm_descriptor: str = "blip2",
        comm_appearance_coordination: bool = False,
        comm_intent_threshold: float = 0.85,
        comm_intent_ttl: int = 5,
        comm_candidate_hold: bool = False,
        comm_hold_steps: int = 30,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self._itm = BLIP2ITMClient(port=int(os.environ.get("BLIP2ITM_PORT", "12182")))
        if comm_descriptor not in ("blip2", "eigenplaces"):
            raise ValueError(f"Unknown comm_descriptor: {comm_descriptor}")
        # Descriptor used for inter-agent matching/fusion/broadcast. The BLIP-2 text score
        # always drives the value map; only the shared image descriptor is swapped.
        self._comm_descriptor = comm_descriptor
        self._place_encoder = None
        if comm_descriptor == "eigenplaces":
            from vlfm.vlm.eigenplaces import EigenPlacesEncoder
            self._place_encoder = EigenPlacesEncoder()
        self._comm_fuse_window = max(int(comm_fuse_window), 1)
        self._comm_novelty_threshold = float(comm_novelty_threshold)
        self._comm_novelty_beta = max(float(comm_novelty_beta), 1e-12)
        if comm_schedule not in ("legacy", "fixed") or comm_fusion_mode not in (
            "legacy", "cosine", "mean", "latest"
        ):
            raise ValueError("Unknown communication schedule or fusion mode")
        if comm_fusion_mode in ("mean", "latest") and comm_schedule != "fixed":
            raise ValueError("Mean and latest aggregation require the fixed schedule")
        if comm_fusion_mode == "cosine" and (
            comm_fusion_mu is None or comm_fusion_beta is None
            or not math.isfinite(comm_fusion_mu) or not math.isfinite(comm_fusion_beta)
            or comm_fusion_beta <= 0
        ):
            raise ValueError("Cosine fusion requires finite comm_fusion_mu and positive comm_fusion_beta")
        if comm_redundancy_patience < 1:
            raise ValueError("comm_redundancy_patience must be positive")
        if not math.isfinite(comm_frontier_conflict_radius) or comm_frontier_conflict_radius <= 0:
            raise ValueError("comm_frontier_conflict_radius must be positive and finite")
        if not math.isfinite(comm_frontier_cost_weight) or comm_frontier_cost_weight < 0:
            raise ValueError("comm_frontier_cost_weight must be nonnegative and finite")
        if not math.isfinite(comm_frontier_coverage_weight) or comm_frontier_coverage_weight < 0:
            raise ValueError("comm_frontier_coverage_weight must be nonnegative and finite")
        if not math.isfinite(comm_independence_progress_m) or comm_independence_progress_m < 0:
            raise ValueError("comm_independence_progress_m must be nonnegative and finite")
        if comm_independence_views < 0:
            raise ValueError("comm_independence_views must be nonnegative")
        self._frontier_coordination_enabled = bool(comm_frontier_coordination)
        if self._frontier_coordination_enabled and comm_appearance_coordination:
            raise ValueError("Claim-based and appearance coordination are mutually exclusive")
        if not -1.0 <= float(comm_intent_threshold) <= 1.0 or int(comm_intent_ttl) < 1:
            raise ValueError("comm_intent_threshold must be a cosine and comm_intent_ttl positive")
        self._appearance_coordination_enabled = bool(comm_appearance_coordination)
        self._intent_threshold = float(comm_intent_threshold)
        self._intent_ttl = int(comm_intent_ttl)
        if int(comm_hold_steps) < 1:
            raise ValueError("comm_hold_steps must be positive")
        self._candidate_hold_enabled = bool(comm_candidate_hold)
        self._hold_steps = int(comm_hold_steps)
        self._frontier_conflict_radius = float(comm_frontier_conflict_radius)
        self._frontier_cost_weight = float(comm_frontier_cost_weight)
        self._frontier_coverage_weight = float(comm_frontier_coverage_weight)
        self._novelty_gate_enabled = bool(comm_novelty_gate)
        self._independence_progress_m = float(comm_independence_progress_m)
        self._independence_view_steps = int(comm_independence_views)
        self._comm_schedule = comm_schedule
        self._comm_fusion_mode = comm_fusion_mode
        self._comm_fusion_mu = comm_fusion_mu
        self._comm_fusion_beta = comm_fusion_beta
        self._comm_redundant_frame_limit = comm_redundancy_patience
        self._comm_embedding_log_dir = comm_embedding_log_dir
        self._comm_log_session = f"{os.getpid()}_{time.time_ns()}"
        self._text_prompt = text_prompt
        self._value_map: ValueMap = ValueMap(
            value_channels=len(text_prompt.split(PROMPT_SEPARATOR)),
            use_max_confidence=use_max_confidence,
            obstacle_map=self._obstacle_map if sync_explored_areas else None,
        )
        self._acyclic_enforcer = AcyclicEnforcer()

    @staticmethod
    def _sigmoid_scalar(value: float) -> float:
        if value >= 0.0:
            return 1.0 / (1.0 + math.exp(-value))
        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)

    def _reset(self) -> None:
        super()._reset()
        self._value_map.reset()
        self._acyclic_enforcer = AcyclicEnforcer()
        self._last_value = float("-inf")
        self._last_frontier = np.zeros(2)
        self._fuse_state = {}
        self._fusion_windows = {}
        self._comm_observation_step = 0
        self._comm_log_frames = {}
        self._same_start_split_applied = False
        self._same_start_last_selected_frontier = None
        self._same_start_origin = None
        self._last_coordination_log = None
        self._reset_independence_evidence()
        # Appearance coordination state. Poses in _view_memory are this robot's own
        # odometry frame and never leave the robot; only descriptors are sent.
        self._view_memory = []
        self._view_extras = []
        self._peer_intents = {}
        self._yielded_to = {}
        self._intent_generation = 0
        self._last_intent_frontier = None
        self._hold = None
        self._peer_status = {}
        self._reset_stop_veto_state()

    def _on_target_switch(self) -> None:
        # Multi-object: the value map scores frontiers for the old target's text prompt.
        self._value_map.reset()
        self._acyclic_enforcer = AcyclicEnforcer()
        self._last_value = float("-inf")
        self._last_frontier = np.zeros(2)
        self._hold = None
        self._reset_stop_veto_state()

    # ---- Peer stop veto -------------------------------------------------------------
    # Each step a robot broadcasts its current view descriptor and whether its detector
    # fired on the target in that frame. Before stopping on a candidate, a robot compares
    # the descriptor of its best detection view with the peer's views: a near-identical
    # peer view in which the peer's detector did NOT fire (and no comparable peer view
    # where it did) marks the detection as inconsistent across robots -> likely a false
    # positive. The robot then blacklists the candidate and keeps exploring.
    def _reset_stop_veto_state(self) -> None:
        self._peer_view_descs = []
        self._peer_view_dets = []
        self._target_best_desc = None
        self._target_best_desc_conf = -1.0
        self._last_view_desc = None
        self._frame_target_conf = 0.0
        self._vetoes_used = 0
        self._verify_steps = 0
        self._peer_cand = {}
        self._defer_steps = 0

    def _stop_veto_mode(self) -> str:
        return str(getattr(self, "_stop_veto_cfg", {}).get("mode", "off"))

    def _record_detection_view(self) -> None:
        conf = float(getattr(self, "_frame_target_conf", 0.0))
        desc = getattr(self, "_last_view_desc", None)
        if conf > 0.0 and desc is not None and conf >= self._target_best_desc_conf:
            self._target_best_desc = desc
            self._target_best_desc_conf = conf

    def _exchange_views(self) -> None:
        # Not gated on _sharing_enabled(): the same-start warm-up guards value-map
        # novelty, while overlapping early views are exactly what the veto needs.
        if self._stop_veto_mode() == "off":
            return
        self._record_detection_view()
        desc = getattr(self, "_last_view_desc", None)
        rt = self._policy_info.get("rho_theta") if isinstance(getattr(self, "_policy_info", None), dict) else None
        cand = {
            "cand": getattr(self, "_last_mode", "") == "navigate",
            "frames": int(getattr(self, "_target_detect_frames", 0)),
            "conf": float(getattr(self, "_target_max_conf", 0.0)),
            "rho": float(rt[0]) if rt is not None and getattr(self, "_last_mode", "") == "navigate" else -1.0,
        }
        self._comm_manager.push_view(self._robot_id, {
            "robot_id": int(self._robot_id),
            "desc": desc,
            "det": bool(getattr(self, "_frame_target_conf", 0.0) > 0.0),
            "cand": cand,
        })
        for view in self._comm_manager.retrieve_views(self._robot_id):
            if view.get("desc") is not None:
                self._peer_view_descs.append(view["desc"])
                self._peer_view_dets.append(bool(view["det"]))
            if view.get("cand") is not None:
                self._peer_cand = dict(view["cand"])
        self._frame_target_conf = 0.0

    def _peer_view_evidence(self, desc: Tensor):
        """(best cosine to a peer view without a target detection, best cosine to a peer
        view with one); -1.0 when the peer has no view of that kind."""
        if not self._peer_view_descs:
            return -1.0, -1.0
        bank = torch.stack([d.float().view(-1, d.shape[-1]) for d in self._peer_view_descs])
        q = F.normalize(desc.float().view(-1, desc.shape[-1]), dim=-1)
        sims = (F.normalize(bank, dim=-1) * q[None]).sum(-1).mean(-1)
        dets = torch.tensor(self._peer_view_dets, dtype=torch.bool)
        s_neg = float(sims[~dets].max()) if (~dets).any() else -1.0
        s_pos = float(sims[dets].max()) if dets.any() else -1.0
        return s_neg, s_pos

    def _release_after_veto(self, goal: np.ndarray, reason: str):
        self._release_target_candidate(goal)
        self._target_detect_frames = 0
        self._target_max_conf = 0.0
        self._target_commit_step = None
        self._target_commit_xy = None
        self._target_commit_conf = None
        self._target_commit_frames = None
        self._target_best_desc = None
        self._target_best_desc_conf = -1.0
        self._verify_steps = 0
        self._policy_info["navigate_stop_reason"] = f"{reason}_vetoed"
        return self._turn_in_place()

    def _evidence_gate(self, goal: np.ndarray, reason: str, s_pos: float):
        """Stop needs >= min_frames detection frames, or (with comms) a peer view of the
        same place in which the peer's detector also fired (s_pos >= corroborate). Short of
        that, turn in place up to verify_steps to collect views, then release the candidate."""
        cfg = getattr(self, "_stop_veto_cfg", {})
        need = int(cfg.get("min_frames", 0))
        if need <= 0:
            return None
        frames = int(getattr(self, "_target_detect_frames", 0))
        corroborated = bool(cfg.get("peer")) and s_pos >= float(cfg.get("corroborate", 2.0))
        label = getattr(self, "_debug_goal_dist", None)
        goal_dist = label(goal) if callable(label) else None
        if frames >= need or corroborated:
            if self._verify_steps:
                logging.info("[ev-gate] robot=%s step=%s pass frames=%s corroborated=%s s_pos=%.4f verify=%s goal_dist=%s",
                             self._robot_id, self._num_steps, frames, int(corroborated), s_pos,
                             self._verify_steps, "nan" if goal_dist is None else f"{goal_dist:.3f}")
            self._verify_steps = 0
            return None
        self._verify_steps += 1
        if self._verify_steps <= int(cfg.get("verify_steps", 12)):
            if self._verify_steps == 1:
                logging.info("[ev-gate] robot=%s step=%s hold reason=%s frames=%s s_pos=%.4f goal_dist=%s",
                             self._robot_id, self._num_steps, reason, frames, s_pos,
                             "nan" if goal_dist is None else f"{goal_dist:.3f}")
            return self._turn_in_place()
        logging.info("[ev-gate] robot=%s step=%s release frames=%s goal_dist=%s", self._robot_id,
                     self._num_steps, frames, "nan" if goal_dist is None else f"{goal_dist:.3f}")
        return self._release_after_veto(goal, reason)

    def _stop_arbitration(self, goal: np.ndarray, reason: str):
        """Team stop protocol: the first STOP ends the episode for the team, so a robot about
        to stop holds while its teammate reports an approach to a candidate with clearly more
        detection evidence. Only the teammate's own candidate summary is shared (has-candidate,
        frames, confidence, its own distance to it), never positions."""
        cfg = getattr(self, "_stop_veto_cfg", {})
        margin = int(cfg.get("arb_margin", 0))
        if margin <= 0 or not cfg.get("peer"):
            return None
        pc = getattr(self, "_peer_cand", {}) or {}
        mine = int(getattr(self, "_target_detect_frames", 0))
        label = getattr(self, "_debug_goal_dist", None)
        goal_dist = label(goal) if callable(label) else None
        defer = (bool(pc.get("cand")) and int(pc.get("frames", 0)) >= mine + margin
                 and self._defer_steps < int(cfg.get("arb_steps", 20)))
        logging.info(
            "[stop-arb] robot=%s step=%s reason=%s my_frames=%s my_conf=%.3f peer_cand=%s peer_frames=%s "
            "peer_conf=%.3f peer_rho=%.2f deferred=%s defer=%s goal_dist=%s",
            self._robot_id, self._num_steps, reason, mine, float(getattr(self, "_target_max_conf", 0.0)),
            int(bool(pc.get("cand"))), pc.get("frames", -1), float(pc.get("conf", -1.0)),
            float(pc.get("rho", -1.0)), self._defer_steps, int(defer),
            "nan" if goal_dist is None else f"{goal_dist:.3f}")
        if not defer:
            self._defer_steps = 0
            return None
        self._defer_steps += 1
        return self._turn_in_place()

    def _stop_veto(self, goal: np.ndarray, reason: str):
        mode = self._stop_veto_mode()
        if mode == "off":
            return self._evidence_gate(goal, reason, -1.0)
        cfg = self._stop_veto_cfg
        self._record_detection_view()
        desc = self._target_best_desc
        if desc is None:
            gated = self._evidence_gate(goal, reason, -1.0)
            return gated if gated is not None else self._stop_arbitration(goal, reason)
        s_neg, s_pos = self._peer_view_evidence(desc)
        own_conf = float(getattr(self, "_target_max_conf", 0.0))
        veto = (
            s_neg >= cfg["tau"]
            and s_neg - s_pos >= cfg["margin"]
            and own_conf < cfg["strong_conf"]
            and self._vetoes_used < cfg["max_vetoes"]
        )
        label = getattr(self, "_debug_goal_dist", None)
        goal_dist = label(goal) if callable(label) else None
        logging.info(
            "[stop-veto] robot=%s step=%s reason=%s s_neg=%.4f s_pos=%.4f conf=%.3f frames=%s "
            "peer_views=%s used=%s act=%s goal_dist=%s",
            self._robot_id, self._num_steps, reason, s_neg, s_pos, own_conf,
            getattr(self, "_target_detect_frames", 0), len(self._peer_view_descs),
            self._vetoes_used, int(veto and mode == "on"),
            "nan" if goal_dist is None else f"{goal_dist:.3f}",
        )
        if not veto or mode != "on":
            gated = self._evidence_gate(goal, reason, s_pos)
            if gated is not None:
                return gated
            return self._stop_arbitration(goal, reason)
        self._vetoes_used += 1
        return self._release_after_veto(goal, reason)

    def _reset_independence_evidence(self) -> None:
        self._independence_confirmed = False
        self._independence_anchor_xy = None
        self._independence_anchor_frontier = None
        self._independence_anchor_goal_dist = None
        self._independence_new_view_steps = 0
        self._independence_explored_cells = None
        self._independence_last_log_step = None

    def _ensure_same_start_origin(self, robot_xy: np.ndarray) -> np.ndarray:
        origin = getattr(self, "_same_start_origin", None)
        if origin is None:
            origin = np.asarray(robot_xy, dtype=np.float32).copy()
            self._same_start_origin = origin
        return np.asarray(origin, dtype=np.float32)

    def _select_same_start_split_frontier(
        self,
        sorted_pts: np.ndarray,
        sorted_values: List[float],
        robot_xy: np.ndarray,
    ) -> Union[int, None]:
        if not bool(getattr(self, "_same_start_mode", False)):
            return None
        if not bool(getattr(self, "_same_start_first_split_pending", False)):
            return None
        if int(getattr(self, "_robot_id", 0)) != 2:
            return None

        partner_frontier = getattr(self, "_same_start_partner_frontier", None)
        if partner_frontier is None or len(sorted_pts) < 2:
            return None

        if self._coordination_active():
            logging.info(
                "[frontier-coord] robot=%s step=%s action=supersede_same_start_split "
                "partner_frontier=(%.2f, %.2f)",
                self._robot_id, int(getattr(self, "_num_steps", 0)),
                float(partner_frontier[0]), float(partner_frontier[1]),
            )
            return None

        origin = self._ensure_same_start_origin(robot_xy)
        primary = np.asarray(partner_frontier, dtype=np.float32)[:2]
        primary_vec = primary - origin
        primary_norm = float(np.linalg.norm(primary_vec))
        if primary_norm <= 1e-6:
            return None

        best_idx = None
        best_angle = -1.0
        best_value = float("-inf")
        best_dist = float("-inf")
        for idx, frontier in enumerate(sorted_pts):
            frontier_xy = np.asarray(frontier, dtype=np.float32)[:2]
            if float(np.linalg.norm(frontier_xy - primary)) <= 0.25:
                continue
            frontier_vec = frontier_xy - origin
            frontier_norm = float(np.linalg.norm(frontier_vec))
            if frontier_norm <= 1e-6:
                continue
            cosine = float(
                np.clip(
                    np.dot(primary_vec, frontier_vec) / (primary_norm * frontier_norm),
                    -1.0,
                    1.0,
                )
            )
            angle = float(np.degrees(np.arccos(cosine)))
            if angle <= 0.0:
                continue
            frontier_value = float(sorted_values[idx])
            if (
                angle > best_angle + 1e-6
                or (
                    abs(angle - best_angle) <= 1e-6
                    and (
                        frontier_value > best_value + 1e-9
                        or (
                            abs(frontier_value - best_value) <= 1e-9
                            and frontier_norm > best_dist
                        )
                    )
                )
            ):
                best_idx = idx
                best_angle = angle
                best_value = frontier_value
                best_dist = frontier_norm
        return best_idx

    def _coordination_active(self) -> bool:
        coordinator = getattr(self, "_frontier_coordinator", None)
        return coordinator is not None and bool(
            getattr(self, "_frontier_coordination_enabled", False)
        )

    def _frontier_coverage_gain(self, frontier_xy: np.ndarray) -> float:
        obstacle_map = getattr(self, "_obstacle_map", None)
        explored = getattr(obstacle_map, "explored_area", None)
        navigable = getattr(obstacle_map, "_navigable_map", None)
        if explored is None or navigable is None:
            return 0.0
        point = np.asarray(frontier_xy, dtype=np.float32).reshape(1, -1)[:, :2]
        px = obstacle_map._xy_to_px(point)[0]
        radius = max(int(round(self._frontier_conflict_radius * obstacle_map.pixels_per_meter)), 1)
        height, width = explored.shape[:2]
        row_lo, row_hi = max(int(px[1]) - radius, 0), min(int(px[1]) + radius + 1, height)
        col_lo, col_hi = max(int(px[0]) - radius, 0), min(int(px[0]) + radius + 1, width)
        if row_lo >= row_hi or col_lo >= col_hi:
            return 0.0
        window_navigable = np.asarray(navigable[row_lo:row_hi, col_lo:col_hi], dtype=bool)
        window_explored = np.asarray(explored[row_lo:row_hi, col_lo:col_hi], dtype=bool)
        peer = getattr(self, "_oracle_peer_explored", None)
        if peer is not None and peer.shape == explored.shape:   # ANALYSIS ONLY (privileged)
            window_explored = window_explored | np.asarray(peer[row_lo:row_hi, col_lo:col_hi], dtype=bool)
        reachable = int(window_navigable.sum())
        if reachable == 0:
            return 0.0
        unseen = int(np.logical_and(window_navigable, ~window_explored).sum())
        return float(unseen) / float(reachable)

    def _frontier_utility(self, frontier_xy: np.ndarray, value: float, robot_xy: np.ndarray) -> float:
        frontier = np.asarray(frontier_xy, dtype=np.float32)[:2]
        travel_cost = float(np.linalg.norm(frontier - np.asarray(robot_xy, dtype=np.float32)[:2]))
        return (
            float(value)
            + self._frontier_coverage_weight * self._frontier_coverage_gain(frontier)
            - self._frontier_cost_weight * travel_cost
        )

    def _peer_overlap_penalty(
        self, frontier_xy: np.ndarray, utility: float, peer_claims: List[Any]
    ) -> Tuple[float, Any]:
        frontier = np.asarray(frontier_xy, dtype=np.float32)[:2]
        radius = self._frontier_conflict_radius
        scale = 1.0 + self._frontier_coverage_weight
        worst_penalty = 0.0
        blocking_claim = None
        for claim in peer_claims:
            distance = float(np.linalg.norm(frontier - np.asarray(claim.frontier, dtype=np.float32)[:2]))
            if distance >= radius:
                continue
            if not claim.outranks(utility, int(getattr(self, "_robot_id", 0))):
                continue
            penalty = (1.0 - distance / radius) * scale
            if penalty > worst_penalty:
                worst_penalty = penalty
                blocking_claim = claim
        return worst_penalty, blocking_claim

    def _should_log_coordination(self, key: Tuple, step: int) -> bool:
        last = getattr(self, "_last_coordination_log", None)
        if last is not None and last[0] == key and step - last[1] < 10:
            return False
        self._last_coordination_log = (key, step)
        return True

    def _peer_seen_penalties(self, sorted_pts: np.ndarray) -> List[float]:
        """--comm_peer_seen: position-free stand-in for the oracle's peer-explored coverage.
        A frontier whose own view (the robot's latest frame that looked at it) matches a place
        descriptor a peer has broadcast is treated as explored by that peer:
        penalty = weight * sigmoid((max cosine - threshold) / beta). Checked at every
        decision, so places a peer reaches after this robot last looked are caught too."""
        n = len(sorted_pts)
        feats = getattr(self, "_peer_feats_index", [])
        if not feats:
            return [0.0] * n
        cache = getattr(self, "_peer_seen_bank", None)
        if cache is None or cache[0] != len(feats) or cache[1] is not feats[-1]:
            bank = torch.stack([torch.nn.functional.normalize(f.detach().float().cpu(), dim=-1, eps=1e-8)
                                for f in feats])                      # (P, 32, 256)
            cache = (len(feats), feats[-1], bank)
            self._peer_seen_bank = cache
        bank = cache[2]
        thr = float(getattr(self, "_peer_seen_threshold", 0.80))
        beta = max(float(getattr(self, "_peer_seen_beta", 0.02)), 1e-6)
        weight = float(getattr(self, "_peer_seen_weight", 1.0))
        out, sims = [], []
        for pt in sorted_pts:
            desc = self._frontier_view_descriptor(pt)
            if desc is None:
                out.append(0.0); sims.append(float("nan"))
                continue
            d = torch.nn.functional.normalize(desc.detach().float().cpu(), dim=-1, eps=1e-8)
            if d.shape != bank.shape[1:]:
                out.append(0.0); sims.append(float("nan"))
                continue
            sim = float((bank * d.unsqueeze(0)).sum(-1).mean(-1).max())   # same rule as compute_cosine_similarity
            sims.append(sim)
            out.append(weight * self._sigmoid_scalar((sim - thr) / beta))
        self._peer_seen_last_sims = sims
        return out

    def _coordinate_frontier_choice(
        self,
        sorted_pts: np.ndarray,
        sorted_values: List[float],
        robot_xy: np.ndarray,
        preferred_idx: int,
        top_two_values: Tuple,
    ) -> Tuple[int, float]:
        utilities = [
            self._frontier_utility(pt, value, robot_xy)
            for pt, value in zip(sorted_pts, sorted_values)
        ]
        utility_select = getattr(self, "_frontier_select", "value") == "utility"
        peer_seen = bool(getattr(self, "_peer_seen_enabled", False))
        if utility_select or peer_seen:
            penalties = self._peer_seen_penalties(sorted_pts) if peer_seen else [0.0] * len(sorted_pts)
            if utility_select or penalties[preferred_idx] > 0.05:
                candidates = [
                    idx for idx in range(len(sorted_pts))
                    if idx == preferred_idx
                    or not self._acyclic_enforcer.check_cyclic(robot_xy, sorted_pts[idx], top_two_values)
                ]
                chosen = max(candidates, key=lambda idx: (utilities[idx] - penalties[idx], -idx))
                if peer_seen and chosen != preferred_idx and penalties[preferred_idx] > 0.05:
                    step = int(getattr(self, "_num_steps", 0))
                    if self._should_log_coordination(("peer-seen", preferred_idx, chosen), step):
                        logging.info(
                            "[peer-seen] robot=%s step=%s reassign from_sim=%.4f to_sim=%.4f "
                            "from_penalty=%.3f to_penalty=%.3f from_utility=%.4f to_utility=%.4f",
                            getattr(self, "_robot_id", 0), step,
                            self._peer_seen_last_sims[preferred_idx], self._peer_seen_last_sims[chosen],
                            penalties[preferred_idx], penalties[chosen],
                            utilities[preferred_idx], utilities[chosen],
                        )
                preferred_idx = chosen
            utilities = [u - p for u, p in zip(utilities, penalties)]
        if self._appearance_active():
            return self._appearance_frontier_choice(
                sorted_pts, sorted_values, robot_xy, preferred_idx, top_two_values, utilities
            )
        if not self._coordination_active():
            return preferred_idx, utilities[preferred_idx]

        coordinator = self._frontier_coordinator
        step = int(getattr(self, "_num_steps", 0))
        peer_claims = coordinator.peer_claims(int(getattr(self, "_robot_id", 0)), step)
        oracle = getattr(self, "_oracle_peer_explored", None) is not None
        if not peer_claims and not oracle:
            return preferred_idx, utilities[preferred_idx]

        penalties = []
        blockers = []
        for idx, pt in enumerate(sorted_pts):
            penalty, blocker = self._peer_overlap_penalty(pt, utilities[idx], peer_claims)
            penalties.append(penalty)
            blockers.append(blocker)

        if penalties[preferred_idx] <= 0.0 and not oracle:
            return preferred_idx, utilities[preferred_idx]

        scores = [utilities[idx] - penalties[idx] for idx in range(len(sorted_pts))]
        candidates = [
            idx
            for idx in range(len(sorted_pts))
            if idx == preferred_idx
            or not self._acyclic_enforcer.check_cyclic(robot_xy, sorted_pts[idx], top_two_values)
        ]
        chosen_idx = max(candidates, key=lambda idx: (scores[idx], -idx))
        if chosen_idx == preferred_idx:
            if not self._should_log_coordination(
                ("hold", preferred_idx, tuple(np.round(sorted_pts[preferred_idx][:2], 2)),
                 getattr(blockers[preferred_idx], "robot_id", None)),
                step,
            ):
                return preferred_idx, utilities[preferred_idx]
            logging.info(
                "[frontier-coord] robot=%s step=%s action=hold frontier=(%.2f, %.2f) "
                "utility=%.4f penalty=%.4f peer=%s peer_utility=%.4f",
                getattr(self, "_robot_id", 0), step,
                float(sorted_pts[preferred_idx][0]), float(sorted_pts[preferred_idx][1]),
                utilities[preferred_idx], penalties[preferred_idx],
                getattr(blockers[preferred_idx], "robot_id", None),
                getattr(blockers[preferred_idx], "utility", float("nan")),
            )
            return preferred_idx, utilities[preferred_idx]

        blocker = blockers[preferred_idx]
        if blocker is None:   # oracle explored-area reassignment, no claim involved
            logging.info("[oracle-explored] robot=%s step=%s reassign from=(%.2f, %.2f) to=(%.2f, %.2f) "
                         "from_utility=%.4f to_utility=%.4f", getattr(self, "_robot_id", 0), step,
                         float(sorted_pts[preferred_idx][0]), float(sorted_pts[preferred_idx][1]),
                         float(sorted_pts[chosen_idx][0]), float(sorted_pts[chosen_idx][1]),
                         utilities[preferred_idx], utilities[chosen_idx])
            return chosen_idx, utilities[chosen_idx]
        os.environ["DEBUG_INFO"] = (
            os.environ.get("DEBUG_INFO", "") + "Frontier reassigned by coordination. "
        )
        if not self._should_log_coordination(
            ("reassign", tuple(np.round(sorted_pts[preferred_idx][:2], 2)),
             tuple(np.round(sorted_pts[chosen_idx][:2], 2)),
             getattr(blocker, "robot_id", None)),
            step,
        ):
            return chosen_idx, utilities[chosen_idx]
        logging.info(
            "[frontier-coord] robot=%s step=%s action=reassign from=(%.2f, %.2f) to=(%.2f, %.2f) "
            "from_value=%.4f to_value=%.4f from_utility=%.4f to_utility=%.4f penalty=%.4f "
            "peer=%s peer_frontier=(%.2f, %.2f) peer_utility=%.4f",
            getattr(self, "_robot_id", 0), step,
            float(sorted_pts[preferred_idx][0]), float(sorted_pts[preferred_idx][1]),
            float(sorted_pts[chosen_idx][0]), float(sorted_pts[chosen_idx][1]),
            float(sorted_values[preferred_idx]), float(sorted_values[chosen_idx]),
            utilities[preferred_idx], utilities[chosen_idx], penalties[preferred_idx],
            getattr(blocker, "robot_id", None),
            float(np.asarray(blocker.frontier)[0]), float(np.asarray(blocker.frontier)[1]),
            float(blocker.utility),
        )
        return chosen_idx, utilities[chosen_idx]

    def _appearance_active(self) -> bool:
        return bool(getattr(self, "_appearance_coordination_enabled", False))

    def _shadow_logger_active(self) -> bool:
        return getattr(self, "_shadow_logger", None) is not None

    def _remember_view(self, descriptor: Tensor, extras: Union[Dict, None] = None) -> None:
        if not (self._appearance_active() or self._shadow_logger_active()
                or bool(getattr(self, "_peer_seen_enabled", False))):
            return
        views = {"q": descriptor.detach().float().cpu()}
        views.update({k: v.detach().float().cpu() for k, v in (extras or {}).items()})
        self._view_memory.append((
            np.asarray(self._observations_cache["robot_xy"], dtype=np.float32)[:2].copy(),
            float(self._observations_cache["robot_heading"]),
            self._coordination_descriptor(views),
        ))
        if not hasattr(self, "_view_extras") or len(self._view_extras) != len(self._view_memory) - 1:
            self._view_extras = [None] * (len(self._view_memory) - 1)
        self._view_extras.append(views)

    def _coordination_descriptor(self, views: Dict) -> Tensor:
        """Descriptor used for appearance intents (--comm_coord_descriptor); Q-Former
        tokens by default. Falls back to Q-Former when the server sent no ViT."""
        key = getattr(self, "_coord_descriptor", "q")
        if key == "q_pooled":
            return torch.nn.functional.normalize(views["q"].mean(dim=0, keepdim=True), dim=-1)
        if key in ("vit_cls", "vit_mean") and views.get(key) is not None:
            return views[key].view(1, -1)
        return views["q"]

    def _shadow_lookup(self, frontier_xy: np.ndarray) -> Union[Dict, None]:
        """All descriptors of the same own view _lookup_frontier_view would pick."""
        frontier = np.asarray(frontier_xy, dtype=np.float32)[:2]
        half_fov = float(self._camera_fov) / 2.0
        max_range = float(self._max_depth) + 1.5
        extras = getattr(self, "_view_extras", [])
        for idx in range(len(self._view_memory) - 1, -1, -1):
            xy, yaw, _coord = self._view_memory[idx]
            offset = frontier - xy
            distance = float(np.linalg.norm(offset))
            if distance < 1e-3 or distance > max_range:
                continue
            bearing = math.atan2(float(offset[1]), float(offset[0])) - yaw
            bearing = (bearing + math.pi) % (2.0 * math.pi) - math.pi
            if abs(bearing) <= half_fov:
                return extras[idx] if idx < len(extras) and extras[idx] else None
        return None

    def _shadow_record(self, sorted_pts, sorted_values, chosen_idx: int) -> None:
        if not self._shadow_logger_active():
            return
        self._shadow_logger.record(
            int(getattr(self, "_robot_id", 0)), int(getattr(self, "_num_steps", 0)),
            self._observations_cache["robot_xy"], sorted_pts, sorted_values,
            int(chosen_idx), self._shadow_lookup,
        )

    def _frontier_view_descriptor(self, frontier_xy: np.ndarray) -> Union[Tensor, None]:
        """Descriptor of this robot's most recent own view that looked at the frontier.

        Frontiers are cut from this robot's depth, so the frame that produced one
        normally points at it. Returns None when no remembered frame covers it.
        """
        frontier = np.asarray(frontier_xy, dtype=np.float32)[:2]
        key = (int(getattr(self, "_num_steps", 0)), len(self._view_memory),
               round(float(frontier[0]), 3), round(float(frontier[1]), 3))
        cache = getattr(self, "_frontier_descriptor_cache", None)
        if cache is None or cache.get("_step") != key[:2]:
            cache = {"_step": key[:2]}
            self._frontier_descriptor_cache = cache
        if key in cache:
            return cache[key]
        cache[key] = self._lookup_frontier_view(frontier)
        return cache[key]

    def _lookup_frontier_view(self, frontier: np.ndarray) -> Union[Tensor, None]:
        half_fov = float(self._camera_fov) / 2.0
        max_range = float(self._max_depth) + 1.5
        for xy, yaw, descriptor in reversed(self._view_memory):
            offset = frontier - xy
            distance = float(np.linalg.norm(offset))
            if distance < 1e-3 or distance > max_range:
                continue
            bearing = math.atan2(float(offset[1]), float(offset[0])) - yaw
            bearing = (bearing + math.pi) % (2.0 * math.pi) - math.pi
            if abs(bearing) <= half_fov:
                return descriptor
        return None

    def _refresh_peer_intents(self) -> None:
        step = int(getattr(self, "_num_steps", 0))
        for intent in self._comm_manager.retrieve_intents(self._robot_id):
            self._peer_intents[int(intent["robot_id"])] = (intent, step)
        for peer_id in list(self._peer_intents):
            if step - self._peer_intents[peer_id][1] > self._intent_ttl:
                del self._peer_intents[peer_id]
        # A yield stays locked only while the owner keeps the same intent generation.
        for peer_id in list(self._yielded_to):
            live = self._peer_intents.get(peer_id)
            if live is None or int(live[0].get("generation", 0)) != self._yielded_to[peer_id]:
                del self._yielded_to[peer_id]

    NO_ALTERNATIVE_BID = 1e9

    def _yield_cost(
        self, idx: int, sorted_pts: np.ndarray, sorted_values: List[float],
        descriptor: Union[Tensor, None] = None,
    ) -> float:
        """What giving up candidate idx costs: its value minus the best alternative
        that is not a view of the same place (raw values, before any yield penalty)."""
        if descriptor is None:
            descriptor = self._frontier_view_descriptor(sorted_pts[idx])
        best_other = None
        for other in range(len(sorted_pts)):
            if other == idx:
                continue
            if descriptor is not None:
                other_desc = self._frontier_view_descriptor(sorted_pts[other])
                if (
                    other_desc is not None
                    and compute_cosine_similarity(descriptor, other_desc) >= self._intent_threshold
                ):
                    continue
            value = float(sorted_values[other])
            if best_other is None or value > best_other:
                best_other = value
        if best_other is None:
            return self.NO_ALTERNATIVE_BID
        return float(sorted_values[idx]) - best_other

    def _broadcast_intent(
        self, frontier_xy: np.ndarray, value: float,
        sorted_pts: np.ndarray = None, sorted_values: List[float] = None,
    ) -> None:
        descriptor = self._frontier_view_descriptor(frontier_xy)
        if descriptor is None:
            return
        frontier = np.asarray(frontier_xy, dtype=np.float32)[:2]
        if (
            self._last_intent_frontier is None
            or float(np.linalg.norm(frontier - self._last_intent_frontier)) > 0.5
        ):
            self._intent_generation += 1
            self._last_intent_frontier = frontier.copy()
        bid = float(value)
        if sorted_pts is not None and sorted_values is not None:
            idx = int(np.argmin(np.linalg.norm(
                np.asarray(sorted_pts, dtype=np.float32)[:, :2] - frontier[None, :], axis=1
            )))
            bid = self._yield_cost(idx, sorted_pts, sorted_values, descriptor)
        self._comm_manager.push_intent(self._robot_id, {
            "robot_id": int(self._robot_id),
            "descriptor": descriptor,
            "value": float(value),
            "bid": bid,
            "generation": int(self._intent_generation),
        })

    RELATIVE_MATCH_CANDIDATES = 6

    def _relative_view_matches(self, sorted_pts: np.ndarray) -> Union[Dict[int, set], None]:
        """--comm_match_mode relative: per peer, the one candidate (among the top
        RELATIVE_MATCH_CANDIDATES with an own view) that looks most like the peer's
        intent, if it stands out from the least similar by at least the margin.
        Absolute cosine levels drift across scenes; the within-decision ranking does not."""
        if getattr(self, "_match_mode", "absolute") != "relative":
            return None
        margin = float(getattr(self, "_match_margin", 0.1))
        idxs = [
            i for i in range(min(self.RELATIVE_MATCH_CANDIDATES, len(sorted_pts)))
            if self._frontier_view_descriptor(sorted_pts[i]) is not None
        ]
        matches: Dict[int, set] = {}
        if len(idxs) < 2:
            return matches
        for peer_id, (intent, _received) in self._peer_intents.items():
            sims = {
                i: float(compute_cosine_similarity(
                    self._frontier_view_descriptor(sorted_pts[i]), intent["descriptor"]))
                for i in idxs
            }
            top = max(sims, key=sims.get)
            if sims[top] - min(sims.values()) >= margin:
                matches[peer_id] = {top}
        return matches

    def _appearance_frontier_choice(
        self,
        sorted_pts: np.ndarray,
        sorted_values: List[float],
        robot_xy: np.ndarray,
        preferred_idx: int,
        top_two_values: Tuple,
        utilities: List[float],
    ) -> Tuple[int, float]:
        """Yield frontiers whose view matches a peer intent that owns the contest.

        On a view match the robot that would lose more by switching (larger value
        gap to its best genuinely different alternative) keeps the frontier; ties go
        to the lower robot id. A robot with no alternative always keeps it. Once we
        yield, the result is latched for that peer intent generation, so later bids
        (which already reflect the yield) cannot flip it back.
        """
        self._refresh_peer_intents()
        if not self._peer_intents:
            return preferred_idx, utilities[preferred_idx]
        my_id = int(self._robot_id)
        step = int(getattr(self, "_num_steps", 0))
        scale = 1.0 + self._frontier_coverage_weight
        blockers: Dict[int, Tuple[int, float]] = {}

        relative_matches = self._relative_view_matches(sorted_pts)

        def blocker_for(idx: int) -> Union[Tuple[int, float], None]:
            if idx in blockers:
                return blockers[idx]
            found = None
            descriptor = self._frontier_view_descriptor(sorted_pts[idx])
            if descriptor is not None:
                for peer_id, (intent, _received) in self._peer_intents.items():
                    similarity = compute_cosine_similarity(descriptor, intent["descriptor"])
                    if relative_matches is not None:
                        if idx not in relative_matches.get(peer_id, ()):
                            continue
                    elif similarity < self._intent_threshold:
                        continue
                    peer_bid = float(intent.get("bid", intent["value"]))
                    my_bid = self._yield_cost(idx, sorted_pts, sorted_values, descriptor)
                    outranks = (
                        self._yielded_to.get(peer_id) == int(intent.get("generation", 0))
                        or peer_bid > my_bid
                        or (peer_bid == my_bid and peer_id < my_id)
                    )
                    if outranks and (found is None or similarity > found[1]):
                        found = (peer_id, similarity)
            blockers[idx] = found
            return found

        if blocker_for(preferred_idx) is None:
            return preferred_idx, utilities[preferred_idx]

        candidates = [
            idx for idx in range(len(sorted_pts))
            if idx == preferred_idx
            or not self._acyclic_enforcer.check_cyclic(robot_xy, sorted_pts[idx], top_two_values)
        ]
        scores = {
            idx: utilities[idx] - (scale if blocker_for(idx) is not None else 0.0)
            for idx in candidates
        }
        chosen_idx = max(candidates, key=lambda idx: (scores[idx], -idx))
        peer_id, similarity = blockers[preferred_idx]
        if chosen_idx == preferred_idx:
            if self._should_log_coordination(("appearance-hold", peer_id), step):
                logging.info(
                    "[appearance-coord] robot=%s step=%s action=hold_all_blocked peer=%s "
                    "similarity=%.4f", my_id, step, peer_id, similarity,
                )
            return preferred_idx, utilities[preferred_idx]

        self._yielded_to[peer_id] = int(self._peer_intents[peer_id][0].get("generation", 0))
        os.environ["DEBUG_INFO"] = (
            os.environ.get("DEBUG_INFO", "") + "Frontier yielded on peer view match. "
        )
        if self._should_log_coordination(
            ("appearance-yield", peer_id, preferred_idx, chosen_idx), step
        ):
            logging.info(
                "[appearance-coord] robot=%s step=%s action=yield peer=%s similarity=%.4f "
                "peer_bid=%.4f my_bid=%.4f from_value=%.4f to_value=%.4f",
                my_id, step, peer_id, similarity,
                float(self._peer_intents[peer_id][0].get("bid", float("nan"))),
                self._yield_cost(preferred_idx, sorted_pts, sorted_values),
                float(sorted_values[preferred_idx]), float(sorted_values[chosen_idx]),
            )
        return chosen_idx, utilities[chosen_idx]

    TURN_LEFT_ACTION = 2

    def _hold_active(self) -> bool:
        return bool(getattr(self, "_candidate_hold_enabled", False))

    def _hold_score(self) -> float:
        """Evidence for the current candidate: detection frames, confidence as tie-break."""
        return float(getattr(self, "_target_detect_frames", 0)) + min(
            float(getattr(self, "_target_max_conf", 0.0)), 0.999
        )

    def _refresh_peer_status(self) -> None:
        step = int(getattr(self, "_num_steps", 0))
        for status in self._comm_manager.retrieve_status(self._robot_id):
            self._peer_status[int(status["robot_id"])] = (status, step)
        for peer_id in list(self._peer_status):
            if step - self._peer_status[peer_id][1] > 2:
                del self._peer_status[peer_id]

    def _stronger_peer_holder(self, score: float) -> Union[int, None]:
        my_id = int(self._robot_id)
        for peer_id, (status, _received) in self._peer_status.items():
            peer_score = float(status["score"])
            if peer_score > score or (peer_score == score and peer_id < my_id):
                return peer_id
        return None

    def _hold_budget_exhausted(self) -> bool:
        budget = getattr(self, "_episode_step_budget", None)
        return budget is not None and int(getattr(self, "_num_steps", 0)) >= int(budget) - 3

    def _turn_in_place(self) -> Tensor:
        return torch.tensor([[self.TURN_LEFT_ACTION]], dtype=torch.long)

    def _release_held(self, goal: np.ndarray, peer_id: int, why: str) -> Tensor:
        logging.info(
            "[candidate-hold] robot=%s step=%s action=release reason=%s peer=%s score=%.3f",
            self._robot_id, int(getattr(self, "_num_steps", 0)), why, peer_id,
            self._hold_score(),
        )
        self._hold = None
        self._release_target_candidate(goal)
        self._policy_info["navigate_stop_reason"] = "released_to_peer"
        return self._turn_in_place()

    def _weak_stop_override(self, reason: str, goal: np.ndarray):
        """Single-holder rule: on a fallback STOP, park at the candidate (re-observing)
        unless a teammate already holds a stronger one, in which case drop ours and
        keep exploring. At most one robot holds; the hold has a fixed length that does
        not depend on team size."""
        if not self._hold_active() or self._hold_budget_exhausted():
            return None
        self._refresh_peer_status()
        score = self._hold_score()
        stronger = self._stronger_peer_holder(score)
        if stronger is not None:
            return self._release_held(goal, stronger, f"{reason}_peer_stronger")
        self._hold = {
            "start": int(getattr(self, "_num_steps", 0)),
            "goal": np.asarray(goal, dtype=np.float64)[:2].copy(),
            "score": score,
            "reason": reason,
        }
        logging.info(
            "[candidate-hold] robot=%s step=%s action=hold reason=%s score=%.3f steps=%s",
            self._robot_id, self._hold["start"], reason, score, self._hold_steps,
        )
        self._policy_info["navigate_stop_reason"] = f"{reason}_held"
        return self._turn_in_place()

    def _continue_hold(self, goal: np.ndarray, rho: float):
        hold = getattr(self, "_hold", None)
        if hold is None:
            return None
        if float(np.linalg.norm(np.asarray(goal, dtype=np.float64)[:2] - hold["goal"])) > 1.0:
            self._hold = None  # a different candidate took over; navigate to it normally
            return None
        self._refresh_peer_status()
        stronger = self._stronger_peer_holder(hold["score"])
        if stronger is not None:
            return self._release_held(goal, stronger, "peer_stronger_during_hold")
        elapsed = int(getattr(self, "_num_steps", 0)) - hold["start"]
        if elapsed >= self._hold_steps or self._hold_budget_exhausted():
            self._called_stop = True
            self._policy_info["navigate_stop_reason"] = f"{hold['reason']}_hold_expired"
            logging.info(
                "[candidate-hold] robot=%s step=%s action=stop_after_hold elapsed=%s score=%.3f",
                self._robot_id, int(getattr(self, "_num_steps", 0)), elapsed, hold["score"],
            )
            return self._stop_action
        self._policy_info["navigate_stop_reason"] = "holding"
        return self._turn_in_place()

    def _after_act(self) -> None:
        self._exchange_views()
        if getattr(self, "_last_mode", None) != "navigate":
            self._hold = None
        hold = getattr(self, "_hold", None)
        if self._hold_active() and hold is not None:
            self._comm_manager.push_status(self._robot_id, {
                "robot_id": int(self._robot_id),
                "score": float(hold["score"]),
            })

    def _novelty_suppression_active(self) -> bool:
        if not bool(getattr(self, "_novelty_gate_enabled", False)):
            return True
        return bool(getattr(self, "_independence_confirmed", False))

    def _count_new_view(self) -> None:
        obstacle_map = getattr(self, "_obstacle_map", None)
        explored = getattr(obstacle_map, "explored_area", None)
        if explored is None:
            return
        cells = int(np.asarray(explored, dtype=bool).sum())
        previous = getattr(self, "_independence_explored_cells", None)
        self._independence_explored_cells = cells
        if previous is None or getattr(self, "_independence_anchor_xy", None) is None:
            return
        if cells > previous:
            self._independence_new_view_steps = int(
                getattr(self, "_independence_new_view_steps", 0)
            ) + 1

    def _max_peer_intent_similarity(self, frontier_xy: np.ndarray) -> Union[float, None]:
        """Highest cosine between this robot's view of the frontier and any live peer
        intent; None when there is no own view or no live peer intent to compare."""
        descriptor = self._frontier_view_descriptor(frontier_xy)
        intents = getattr(self, "_peer_intents", {})
        if descriptor is None or not intents:
            return None
        return max(
            float(compute_cosine_similarity(descriptor, intent["descriptor"]))
            for intent, _received in intents.values()
        )

    def _update_independence_evidence(
        self, assigned_frontier: np.ndarray, robot_xy: np.ndarray
    ) -> None:
        if not bool(getattr(self, "_novelty_gate_enabled", False)):
            return
        if bool(getattr(self, "_independence_confirmed", False)):
            return
        robot_id = int(getattr(self, "_robot_id", 0))
        step = int(getattr(self, "_num_steps", 0))
        frontier = np.asarray(assigned_frontier, dtype=np.float32)[:2]
        position = np.asarray(robot_xy, dtype=np.float32)[:2]
        radius = self._frontier_conflict_radius

        if self._coordination_active():
            peer_claims = self._frontier_coordinator.peer_claims(robot_id, step)
            separations = [
                float(np.linalg.norm(frontier - np.asarray(claim.frontier, dtype=np.float32)[:2]))
                for claim in peer_claims
            ]
            separated = bool(separations) and min(separations) > radius
            peer_evidence = ("peer_separation_m", min(separations) if separations else float("nan"))
        elif self._appearance_active():
            # Position-free: split from the peers once no live peer intent shows the
            # place this robot is heading for (Q-Former view descriptors only).
            similarity = self._max_peer_intent_similarity(frontier)
            gate_tau = getattr(self, "_gate_threshold", None)
            gate_tau = self._intent_threshold if gate_tau is None else gate_tau
            separated = similarity is not None and similarity < gate_tau
            peer_evidence = ("peer_view_similarity", float("nan") if similarity is None else similarity)
        else:
            return

        if not separated:
            self._independence_anchor_xy = None
            self._independence_anchor_frontier = None
            self._independence_anchor_goal_dist = None
            self._independence_new_view_steps = 0
            return

        anchor_frontier = getattr(self, "_independence_anchor_frontier", None)
        if anchor_frontier is None or float(np.linalg.norm(frontier - anchor_frontier)) > 2.0 * radius:
            self._independence_anchor_frontier = frontier.copy()
            self._independence_anchor_xy = position.copy()
            self._independence_anchor_goal_dist = float(np.linalg.norm(frontier - position))
            self._independence_new_view_steps = 0
            return

        progress = float(self._independence_anchor_goal_dist) - float(
            np.linalg.norm(frontier - position)
        )
        new_views = int(getattr(self, "_independence_new_view_steps", 0))
        if progress >= self._independence_progress_m and new_views >= self._independence_view_steps:
            self._independence_confirmed = True
            logging.info(
                "[novelty-gate] robot=%s step=%s state=active progress_m=%.2f "
                "new_view_steps=%s %s=%.2f assignment=(%.2f, %.2f)",
                robot_id, step, progress, new_views, peer_evidence[0], peer_evidence[1],
                float(frontier[0]), float(frontier[1]),
            )
            return

        last_log = getattr(self, "_independence_last_log_step", None)
        if last_log is None or step - last_log >= 10:
            self._independence_last_log_step = step
            logging.info(
                "[novelty-gate] robot=%s step=%s state=pending progress_m=%.2f/%.2f "
                "new_view_steps=%s/%s %s=%.2f",
                robot_id, step, progress, self._independence_progress_m,
                new_views, self._independence_view_steps, peer_evidence[0], peer_evidence[1],
            )

    def _explore(self, observations: Union[Dict[str, Tensor], "TensorDict"]) -> Tensor:
        frontiers = self._observations_cache["frontier_sensor"]
        if np.array_equal(frontiers, np.zeros((1, 2))) or len(frontiers) == 0:
            if self._coordination_active():
                self._frontier_coordinator.release(int(getattr(self, "_robot_id", 0)))
            print("Robot",self._robot_id,": No frontiers found during exploration, stopping.")
            return self._stop_action
        best_frontier, best_value = self._get_best_frontier(observations, frontiers)
        os.environ["DEBUG_INFO"] = f"Best value: {best_value*100:.2f}%"
        print(f"Robot{self._robot_id}: Best value: {best_value*100:.2f}%")
        pointnav_action = self._pointnav(best_frontier, stop=False)

        return pointnav_action

    def _get_best_frontier(
        self,
        observations: Union[Dict[str, Tensor], "TensorDict"],
        frontiers: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        sorted_pts, sorted_values = self._sort_frontiers_by_value(observations, frontiers)
        robot_xy = self._observations_cache["robot_xy"]
        self._ensure_same_start_origin(robot_xy)
        best_frontier_idx = None
        top_two_values = tuple(sorted_values[:2])

        os.environ["DEBUG_INFO"] = ""
        split_frontier_idx = self._select_same_start_split_frontier(
            sorted_pts, sorted_values, robot_xy
        )
        if split_frontier_idx is not None:
            best_frontier_idx = split_frontier_idx
            self._same_start_split_applied = True
            self._same_start_first_split_pending = False
            self._same_start_partner_frontier = None
            os.environ["DEBUG_INFO"] += "Same-start split. "
        elif (
            bool(getattr(self, "_same_start_mode", False))
            and bool(getattr(self, "_same_start_first_split_pending", False))
            and int(getattr(self, "_robot_id", 0)) == 2
            and getattr(self, "_same_start_partner_frontier", None) is not None
        ):
            self._same_start_split_applied = False
            self._same_start_first_split_pending = False
            self._same_start_partner_frontier = None

        if best_frontier_idx is None and not np.array_equal(self._last_frontier, np.zeros(2)):
            curr_index = None

            for idx, p in enumerate(sorted_pts):
                if np.array_equal(p, self._last_frontier):
                    curr_index = idx
                    break

            if curr_index is None:
                closest_index = closest_point_within_threshold(sorted_pts, self._last_frontier, threshold=0.5)

                if closest_index != -1:
                    curr_index = closest_index

            if curr_index is not None:
                curr_value = sorted_values[curr_index]
                if curr_value + 0.01 > self._last_value:
                    print("Sticking to last point.")
                    os.environ["DEBUG_INFO"] += "Sticking to last point. "
                    best_frontier_idx = curr_index

        if best_frontier_idx is None:
            for idx, frontier in enumerate(sorted_pts):
                cyclic = self._acyclic_enforcer.check_cyclic(robot_xy, frontier, top_two_values)
                if cyclic:
                    print("Suppressed cyclic frontier.")
                    continue
                best_frontier_idx = idx
                break

        if best_frontier_idx is None:
            print("Robot ",self._robot_id,": All frontiers are cyclic. Just choosing the closest one.")
            os.environ["DEBUG_INFO"] += "All frontiers are cyclic. "
            best_frontier_idx = max(
                range(len(frontiers)),
                key=lambda i: np.linalg.norm(frontiers[i] - robot_xy),
            )

        if split_frontier_idx is None:
            best_frontier_idx, chosen_utility = self._coordinate_frontier_choice(
                sorted_pts, sorted_values, robot_xy, best_frontier_idx, top_two_values
            )
        else:
            chosen_utility = self._frontier_utility(
                sorted_pts[best_frontier_idx], sorted_values[best_frontier_idx], robot_xy
            )

        best_frontier = sorted_pts[best_frontier_idx]
        best_value = sorted_values[best_frontier_idx]
        if self._coordination_active():
            self._frontier_coordinator.claim(
                int(getattr(self, "_robot_id", 0)),
                best_frontier,
                chosen_utility,
                int(getattr(self, "_num_steps", 0)),
            )
            self._update_independence_evidence(best_frontier, robot_xy)
        if self._appearance_active():
            self._update_independence_evidence(best_frontier, robot_xy)
            self._broadcast_intent(best_frontier, best_value, sorted_pts, sorted_values)
        self._shadow_record(sorted_pts, sorted_values, best_frontier_idx)
        self._acyclic_enforcer.add_state_action(robot_xy, best_frontier, top_two_values)
        self._last_value = best_value
        self._last_frontier = best_frontier
        self._same_start_last_selected_frontier = np.asarray(best_frontier, dtype=np.float32).copy()
        os.environ["DEBUG_INFO"] += f" Best value: {best_value*100:.2f}%"

        return best_frontier, best_value

    def _get_policy_info(self, detections: ObjectDetections) -> Dict[str, Any]:
        policy_info = super()._get_policy_info(detections)

        if not self._visualize:
            return policy_info

        markers = []

        frontiers = self._observations_cache["frontier_sensor"]
        for frontier in frontiers:
            marker_kwargs = {
                "radius": self._circle_marker_radius,
                "thickness": self._circle_marker_thickness,
                "color": self._frontier_color,
            }
            markers.append((frontier[:2], marker_kwargs))

        if not np.array_equal(self._last_goal, np.zeros(2)):
            if any(np.array_equal(self._last_goal, frontier) for frontier in frontiers):
                color = self._selected__frontier_color
            else:
                color = self._target_object_color
            marker_kwargs = {
                "radius": self._circle_marker_radius,
                "thickness": self._circle_marker_thickness,
                "color": color,
            }
            markers.append((self._last_goal, marker_kwargs))
        policy_info["value_map"] = cv2.cvtColor(
            self._value_map.visualize(markers, reduce_fn=self._vis_reduce_fn),
            cv2.COLOR_BGR2RGB,
        )

        plt.figure(figsize=(16, 8))
        plt.subplot(1, 4, 1)
        plt.title("Annotated RGB")
        plt.imshow(policy_info["annotated_rgb"])
        plt.axis('off')

        plt.subplot(1, 4, 2)
        plt.title("Annotated Depth")
        plt.imshow(policy_info["annotated_depth"])
        plt.axis('off')

        obstacle_map_rgb = policy_info["obstacle_map"]
        height, width, _ = obstacle_map_rgb.shape
        cropped_map = obstacle_map_rgb[
            height // 2 - height // 5: height // 2 + height // 5,
            width // 2 - width // 5: width // 2 + width // 5
        ]

        plt.subplot(1, 4, 3)
        plt.title("Obstacle Map")
        plt.imshow(cropped_map)
        plt.axis('off')

        value_map = policy_info["value_map"]
        height, width, _ = value_map.shape
        cropped_value_map = value_map[
            height // 2 - height // 5: height // 2 + height // 5,
            width // 2 - width // 5: width // 2 + width // 5
        ]
        plt.subplot(1, 4, 4)
        plt.title("Value Map")
        plt.imshow(cropped_value_map)
        plt.axis('off')

        timestamp = time.strftime("%Y%m%d-%H%M%S")
        target_name = self._target_object.split(PROMPT_SEPARATOR)[0] if self._target_object else "unknown"
        episode_num = os.environ.get("VLFM_EPISODE_NUM", "na")
        episode_dir = os.path.join("tmp_viz", f"episode_{episode_num}")
        os.makedirs(episode_dir, exist_ok=True)
        step_num = policy_info.get("step", "na")
        mode = policy_info.get("mode", "na")
        action = policy_info.get("action", "na")
        target_found = policy_info.get("target_detected", "na")
        blocked = policy_info.get("blocked_by_obstacle", "na")
        plt.suptitle(
            (
                f"Episode: {episode_num} | Robot: {self._robot_id} | Target: {target_name}\n"
                f"Step: {step_num} | Mode: {mode} | Action: {action} | "
                f"Target Found: {target_found} | Blocked: {blocked}"
            ),
            fontsize=12,
            y=0.99,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.90])
        plt.savefig(os.path.join(episode_dir, f"R{self._robot_id}_{step_num}_{timestamp}.png"))
        plt.close()

        return policy_info

    def _fuse_image_features(self, batch_results):
        for view_idx, results in enumerate(batch_results):
            for prompt_idx, result in enumerate(results):
                key = (view_idx, prompt_idx)
                if key not in self._fusion_windows:
                    self._fusion_windows[key] = FusionWindow(
                        self._comm_fuse_window, self._comm_redundant_frame_limit,
                        self._comm_novelty_threshold, self._comm_fusion_mode,
                        self._comm_fusion_mu, self._comm_fusion_beta,
                    )
                self._fusion_windows[key].accumulate(result[1])

    def _broadcast_fused_features(self, batch_results):
        for view_idx, results in enumerate(batch_results):
            for prompt_idx, _result in enumerate(results):
                key = (view_idx, prompt_idx)
                window = self._fusion_windows[key]
                closes_window = window.count >= window.size
                outgoing = window.finish_step(
                    self._peer_similarity_scores[key], bool(self._peer_feats_index),
                    self._sharing_enabled(),
                )
                if outgoing is not None:
                    peer_match = max(
                        (compute_cosine_similarity(outgoing, peer)
                         for peer in self._peer_feats_index),
                        default=-1.0,
                    )
                    if (
                        self._comm_fusion_mode != "latest"
                        and peer_match >= self._comm_novelty_threshold
                    ):
                        logging.info(
                            "[comm-echo-blocked] robot=%s view=%s prompt=%s similarity=%.6f",
                            self._robot_id, view_idx, prompt_idx, peer_match,
                        )
                        outgoing = None
                    else:
                        self._comm_manager.push(self._robot_id, outgoing)
                if closes_window and self._comm_embedding_log_dir:
                    logging.info(
                        "[comm-window] robot=%s view=%s prompt=%s observation_step=%s redundant_frames=%s sent=%s",
                        self._robot_id, view_idx, prompt_idx, self._comm_observation_step,
                        window.redundant_frames, outgoing is not None,
                    )

    def _log_embedding_windows(self, batch_results):
        self._comm_observation_step += 1
        if not self._comm_embedding_log_dir:
            return
        from pathlib import Path

        episode = os.environ.get("VLFM_EPISODE_NUM", "unknown")
        folder = Path(self._comm_embedding_log_dir) / self._comm_log_session / f"robot_{self._robot_id}" / f"episode_{episode}"
        folder.mkdir(parents=True, exist_ok=True)
        for view_idx, results in enumerate(batch_results):
            for prompt_idx, result in enumerate(results):
                key = (view_idx, prompt_idx)
                frames = self._comm_log_frames.setdefault(key, [])
                frames.append(result[1].detach().float().cpu())
                if len(frames) == self._comm_fuse_window:
                    torch.save({
                        "embeddings": torch.stack(frames), "robot": self._robot_id,
                        "episode": episode, "view": view_idx, "prompt": prompt_idx,
                        "end_step": self._comm_observation_step,
                        "schedule": self._comm_schedule, "fusion_mode": self._comm_fusion_mode,
                    }, folder / f"view_{view_idx}_prompt_{prompt_idx}_step_{self._comm_observation_step}.pt")
                    frames.clear()

    def _legacy_fuse_image_features(self, batch_results):
        if not hasattr(self, '_fuse_state'):
            self._fuse_state = {}

        for view_idx, infer_out in enumerate(batch_results):
            view_state = self._fuse_state.setdefault(view_idx, {})
            for prompt_idx, result in enumerate(infer_out):
                if len(result) == 3:
                    _cosine, feat, novelty = result
                else:
                    _cosine, feat = result
                    novelty = 1.0
                state = view_state.setdefault(prompt_idx, {'fused': None, 'count': 0})
                redundant_frames = int(state.get('redundant_frames', 0))
                if float(novelty) < self._comm_novelty_threshold:
                    redundant_frames += 1
                    state['redundant_frames'] = redundant_frames
                    if redundant_frames >= self._comm_redundant_frame_limit:
                        continue
                else:
                    state['redundant_frames'] = 0

                if state['fused'] is None:
                    state['fused'] = (
                        torch.nn.functional.normalize(feat.float(), dim=-1, eps=1e-8)
                        if self._comm_fusion_mode == "cosine" else feat
                    )
                else:
                    state['fused'] = per_query_gated_fusion(
                        state['fused'], feat, mode=self._comm_fusion_mode,
                        mu=self._comm_fusion_mu, beta_g=self._comm_fusion_beta,
                    )

                state['count'] += 1

                if state['count'] >= self._comm_fuse_window:
                    if self._sharing_enabled():
                        self._comm_manager.push(self._robot_id, state['fused'])
                    state['fused'] = None
                    state['count'] = 0

    def _attach_peer_scores(self, batch_results):
        peer_feats = getattr(self, "_peer_feats_index", [])
        suppression_active = self._novelty_suppression_active()
        self._peer_similarity_scores = {}
        new_batch = []
        for view_idx, view_results in enumerate(batch_results):
            new_view = []
            for prompt_idx, (local_cos, feat) in enumerate(view_results):
                max_score = -1.0 if peer_feats and self._comm_schedule == "fixed" else 0.0
                for peer_feat in peer_feats:
                    score = compute_cosine_similarity(feat, peer_feat)
                    if score > max_score:
                        max_score = score
                self._peer_similarity_scores[(view_idx, prompt_idx)] = max_score
                novelty_activation = self._sigmoid_scalar(
                    (max_score - self._comm_novelty_threshold)
                    / self._comm_novelty_beta
                )
                novelty_score = float(
                    np.clip(1.0 - max_score * novelty_activation, 0.0, 1.0)
                )
                if not suppression_active:
                    novelty_score = 1.0
                if (novelty_score < 0.2):
                    print("Robot",self._robot_id,": Match found, Area was explored by a peer, novelty score:", novelty_score)
                new_view.append((local_cos, feat, novelty_score))
            new_batch.append(new_view)
        return new_batch

    def _update_value_map(self) -> None:
        all_rgb = [i[0] for i in self._observations_cache["value_map_rgbd"]]
        batch_results = [
            [
                self._itm.infer(
                    rgb,
                    p.replace("target_object", self._target_object.replace("|", "/")),
                )
                for p in self._text_prompt.split(PROMPT_SEPARATOR)
            ]
            for rgb in all_rgb
        ]
        if self._place_encoder is not None:
            # Same per-frame cadence as BLIP-2: one EigenPlaces descriptor per view per step
            # replaces the BLIP-2 image feature in the comm path (fusion window, peer
            # matching/novelty, echo blocking, broadcast, embedding logs).
            batch_results = [
                [(score, place_desc) for score, _blip_feat in view_results]
                for view_results, place_desc in zip(
                    batch_results, (self._place_encoder(rgb) for rgb in all_rgb)
                )
            ]

        self._count_new_view()
        if batch_results and batch_results[0]:
            self._last_view_desc = batch_results[0][0][1].detach().float().cpu()
            extras_log = getattr(self._itm, "extras_log", None)
            first_extras = None
            if isinstance(extras_log, list) and extras_log:
                # One entry per infer call above, in order; [0] is view 0, prompt 0.
                first_extras = extras_log[-len(all_rgb) * len(batch_results[0])]
                extras_log.clear()
            self._remember_view(batch_results[0][0][1], first_extras)
        self._log_embedding_windows(batch_results)
        if self._comm_schedule == "fixed":
            self._fuse_image_features(batch_results)
        self.retrieve_peer_features()
        batch_results = self._attach_peer_scores(batch_results)
        if self._comm_schedule == "fixed":
            self._broadcast_fused_features(batch_results)
        else:
            self._legacy_fuse_image_features(batch_results)

        
        for infer_out, (rgb, depth, tf, min_depth, max_depth, fov) in zip(
            batch_results, self._observations_cache["value_map_rgbd"]
        ):
            cosine, feats, novelty = zip(*[(c, f, n) for c, f, n in infer_out])
            updated_cosine = np.array(cosine) * np.array(novelty)
            self._value_map.update_map(np.array(updated_cosine), depth, tf, min_depth, max_depth, fov)

        self._value_map.update_agent_traj(
            self._observations_cache["robot_xy"],
            self._observations_cache["robot_heading"],
        )

    def _sort_frontiers_by_value(
        self, observations: "TensorDict", frontiers: np.ndarray
    ) -> Tuple[np.ndarray, List[float]]:
        raise NotImplementedError


class ITMPolicy(BaseITMPolicy):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._frontier_map: FrontierMap = FrontierMap()

    def act(
        self,
        observations: Dict,
        rnn_hidden_states: Any,
        prev_actions: Any,
        masks: Tensor,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        self._pre_step(observations, masks)
        if self._visualize:
            self._update_value_map()
        return super().act(observations, rnn_hidden_states, prev_actions, masks, deterministic)

    def _reset(self) -> None:
        super()._reset()
        self._frontier_map.reset()

    def _sort_frontiers_by_value(
        self, observations: "TensorDict", frontiers: np.ndarray
    ) -> Tuple[np.ndarray, List[float]]:
        rgb = self._observations_cache["object_map_rgbd"][0][0]
        text = self._text_prompt.replace("target_object", self._target_object.replace("|", "/"))
        self._frontier_map.update(frontiers, rgb, text)  # type: ignore
        return self._frontier_map.sort_waypoints()


class ITMPolicyV2(BaseITMPolicy):
    def act(
        self,
        observations: Dict,
        rnn_hidden_states: Any,
        prev_actions: Any,
        masks: Tensor,
        deterministic: bool = False,
    ) -> Any:
        self._pre_step(observations, masks)
        self._update_value_map()
        return super().act(observations, rnn_hidden_states, prev_actions, masks, deterministic)

    def _sort_frontiers_by_value(
        self, observations: "TensorDict", frontiers: np.ndarray
    ) -> Tuple[np.ndarray, List[float]]:
        sorted_frontiers, sorted_values = self._value_map.sort_waypoints(frontiers, 0.5)
        return sorted_frontiers, sorted_values


class ITMPolicyV3(ITMPolicyV2):
    def __init__(self, exploration_thresh: float, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._exploration_thresh = exploration_thresh

        def visualize_value_map(arr: np.ndarray) -> np.ndarray:
            first_channel = arr[:, :, 0]
            max_values = np.max(arr, axis=2)
            mask = first_channel > exploration_thresh
            result = np.where(mask, first_channel, max_values)

            return result

        self._vis_reduce_fn = visualize_value_map  # type: ignore

    def _sort_frontiers_by_value(
        self, observations: "TensorDict", frontiers: np.ndarray
    ) -> Tuple[np.ndarray, List[float]]:
        sorted_frontiers, sorted_values = self._value_map.sort_waypoints(frontiers, 0.5, reduce_fn=self._reduce_values)

        return sorted_frontiers, sorted_values

    def _reduce_values(self, values: List[Tuple[float, float]]) -> List[float]:
        target_values = [v[0] for v in values]
        max_target_value = max(target_values)

        if max_target_value < self._exploration_thresh:
            explore_values = [v[1] for v in values]
            return explore_values
        else:
            return [v[0] for v in values]

"""Multi-object ObjectNav on top of single-target ObjectNav episodes.

An episode keeps the dataset's start pose and target category and adds K-1 other
categories present in the same scene. The team must find all K. Each robot works through
its own ordered target list; a navigate STOP *declares* the robot's current target (the
robot cannot tell whether it was right) and the robot moves on to its next target. A
target counts as found when some declaration of it was within ``success_dist`` of one of
its view points. With communication, a declaration is broadcast as the category alone
(no position) and the teammate drops that target from its list.
"""
import os
import random
import zlib
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

SAME_FLOOR_EPS = 0.5


def _view_points(goals: Sequence) -> List[np.ndarray]:
    pts: List[np.ndarray] = []
    for goal in goals:
        for vp in getattr(goal, "view_points", None) or []:
            pos = getattr(getattr(vp, "agent_state", None), "position", None)
            if pos is not None:
                pts.append(np.asarray(pos, dtype=np.float32)[:3])
    return pts


def _centers(goals: Sequence) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for goal in goals:
        pos = getattr(goal, "position", None)
        if pos is not None:
            c = np.asarray(pos, dtype=np.float32).reshape(-1)[:3]
            if c.size == 3 and np.all(np.isfinite(c)):
                out.append(c)
    return out


def scene_categories(env, episode) -> Dict[str, Sequence]:
    """category -> goal objects for every category annotated in the episode's scene."""
    base = getattr(env, "_env", env)
    dataset = getattr(base, "_dataset", None)
    gbc = getattr(dataset, "goals_by_category", None) or {}
    prefix = os.path.basename(str(episode.scene_id)) + "_"
    return {k[len(prefix):]: v for k, v in gbc.items() if k.startswith(prefix)}


def select_targets(
    cats: Dict[str, Sequence],
    base_cat: str,
    start: np.ndarray,
    k: int,
    reachable: Callable[[List[np.ndarray]], bool],
    seed_key: str,
) -> Tuple[List[str], bool]:
    """[base_cat] + (k-1) other categories with a same-floor, reachable view point.

    Returns (targets, valid). valid is False when the base target or not enough extra
    categories are reachable on the start floor (robots cannot change floors)."""
    def ok(cat: str) -> bool:
        vps = [p for p in _view_points(cats.get(cat, [])) if abs(float(p[1]) - float(start[1])) < SAME_FLOOR_EPS]
        return bool(vps) and reachable(vps)

    extras = sorted(c for c in cats if c != base_cat and ok(c))
    valid = ok(base_cat) and len(extras) >= k - 1
    rng = random.Random(zlib.crc32(seed_key.encode()))
    chosen = rng.sample(extras, min(k - 1, len(extras)))
    return [base_cat] + chosen, valid


class MultiObjectEpisode:
    def __init__(
        self,
        cats: List[str],
        names: List[str],
        view_points: List[List[np.ndarray]],
        centers: List[List[np.ndarray]],
        num_agents: int,
        order: str,
        success_dist: float,
        valid: bool,
        defer: bool = False,
        pursue: Optional[List[bool]] = None,
        own_sight: bool = False,
    ):
        self.cats, self.names = cats, names
        self.view_points, self.centers = view_points, centers
        self.k = len(cats)
        self.valid = valid
        self.success_dist = float(success_dist)
        # Targets the robots work on (HM3D-M3: e.g. only ON/TN goals); the others still count
        # towards the goal set but are never searched for.
        base = [t for t in range(self.k) if pursue is None or pursue[t]]
        self.pursued = set(base)
        if order == "split":
            # Pre-agreed split without communication: robot i starts at a different
            # target (robot 2 walks the list in reverse).
            # Robot 3+ walks forward from a different starting target (robot 3 starts mid-list).
            def _q(i):
                if i == 0 or not base:
                    return list(base)
                if i == 1:
                    return base[::-1]
                r = (len(base) // 2) if i == 2 else (i % len(base))
                return base[r:] + base[:r]
            self.queues = [_q(i) for i in range(num_agents)]
        else:
            self.queues = [list(base) for _ in range(num_agents)]
        self.done_by = [set() for _ in range(num_agents)]
        self.current: List[Optional[int]] = [q[0] if q else None for q in self.queues]
        self.finished = [not q for q in self.queues]
        self.found: Dict[int, Tuple[int, int, float]] = {}
        self.decls: List[Tuple[int, int, int, float]] = []
        self.received: List[Tuple[int, int, int]] = []
        self.min_dist = [float("inf")] * self.k
        self.claims: List[Tuple[int, int, int]] = []
        self.my_claims = [set() for _ in range(num_agents)]
        self.via_claim = [set() for _ in range(num_agents)]
        self.unclaims: List[Tuple[int, int, int]] = []
        # defer mode: a teammate message moves the target behind the robot's other remaining
        # targets instead of removing it (the robot still searches it once those are done).
        self.defer = bool(defer)
        self.stopped = [False] * num_agents   # out of budget: does nothing more
        self.deferred = [set() for _ in range(num_agents)]
        # own_sight: a deferred target the robot has itself seen counts as fresh again (its
        # own evidence outweighs a teammate's unverified claim / declaration).
        self.own_sight = bool(own_sight)

    def _deferred(self, agent: int, t: int, known: Optional[Callable[[int], bool]] = None) -> bool:
        return t in self.deferred[agent] and not (self.own_sight and known is not None and known(t))

    def observe_distances(self, dists: List[List[Optional[float]]]) -> None:
        """dists[agent][target] geodesic distance to the target's nearest view point."""
        for row in dists:
            for t, d in enumerate(row):
                if d is not None and np.isfinite(d):
                    self.min_dist[t] = min(self.min_dist[t], float(d))

    def declare(self, agent: int, step: int, dist: Optional[float]) -> Optional[int]:
        t = self.current[agent]
        if t is None:
            return None
        d = float("inf") if dist is None else float(dist)
        self.decls.append((agent, t, step, d))
        if d <= self.success_dist and t not in self.found:
            self.found[t] = (agent, step, d)
        self.done_by[agent].add(t)
        return t

    def receive(self, agent: int, target: int, step: int, via_claim: bool = False) -> None:
        if (not (0 <= target < self.k) or target not in self.pursued or target in self.done_by[agent]
                or target in self.deferred[agent]):
            return
        (self.deferred if self.defer else self.done_by)[agent].add(target)
        self.received.append((agent, target, step))
        if via_claim:
            self.via_claim[agent].add(target)

    def needs_advance(self, agent: int, known: Optional[Callable[[int], bool]] = None) -> bool:
        """Current target was dropped, or deferred while a non-deferred one remains."""
        cur = self.current[agent]
        if cur is None:
            return False
        if cur in self.done_by[agent]:
            return True
        return self._deferred(agent, cur, known) and any(
            t not in self.done_by[agent] and not self._deferred(agent, t, known) for t in self.queues[agent])

    def unreceive(self, agent: int, target: int, step: int) -> bool:
        """The teammate withdrew its claim: take the target back (if dropped only for it)."""
        if target not in self.via_claim[agent]:
            return False
        self.via_claim[agent].discard(target)
        self.done_by[agent].discard(target)
        self.deferred[agent].discard(target)
        self.unclaims.append((agent, target, step))
        self.finished[agent] = self.stopped[agent]
        return True

    def stop(self, agent: int) -> None:
        self.stopped[agent] = True
        self.finished[agent] = True
        self.current[agent] = None

    def retract(self, agent: int, target: int) -> bool:
        if target in self.my_claims[agent] and target not in self.done_by[agent]:
            self.my_claims[agent].discard(target)
            return True
        return False

    def claim(self, agent: int, target: int, step: int) -> bool:
        """Record that `agent` has seen `target` well enough to take it; True if new."""
        if (self.stopped[agent] or target not in self.pursued or target in self.my_claims[agent]
                or target in self.done_by[agent] or target in self.deferred[agent]):
            return False
        self.my_claims[agent].add(target)
        self.claims.append((agent, target, step))
        return True

    def keeps_own_claim(self, agent: int, target: int, sender: int) -> bool:
        """Both robots claimed the same target: the lower robot index keeps it."""
        return target in self.my_claims[agent] and agent < sender

    def advance(self, agent: int, known: Callable[[int], bool]) -> Optional[int]:
        """Next target for `agent`: a remaining one it has already seen, else the next in
        its list. None when it has nothing left."""
        remaining = [t for t in self.queues[agent] if t not in self.done_by[agent]]
        if not remaining or self.stopped[agent]:
            self.current[agent] = None
            self.finished[agent] = True
            return None
        fresh = [t for t in remaining if not self._deferred(agent, t, known)]
        pool = fresh or remaining
        seen = [t for t in pool if known(t)]
        self.current[agent] = (seen or pool)[0]
        return self.current[agent]

    def switch_to_known(self, agent: int, known: Callable[[int], bool]) -> Optional[int]:
        """Out of frontiers on the current target: move to another remaining target the
        robot has already seen, if any."""
        cur = self.current[agent]
        cur_deferred = cur is None or self._deferred(agent, cur, known)
        for t in self.queues[agent]:
            if t != cur and t not in self.done_by[agent] and known(t) and (
                    cur_deferred or not self._deferred(agent, t, known)):
                self.current[agent] = t
                return t
        return None

    def all_found(self) -> bool:
        return len(self.found) == self.k

    # ---- logging -------------------------------------------------------------------
    FIELDS = [
        "mo_valid", "mo_k", "mo_targets", "mo_found", "mo_progress", "mo_success",
        "mo_found_steps", "mo_found_agents", "mo_found_dists", "mo_min_dist",
        "mo_num_decls", "mo_wrong_decls", "mo_decls", "mo_received", "mo_claims", "mo_unclaims",
    ]

    def csv_row(self) -> List:
        f = lambda xs: "|".join(xs)
        return [
            int(self.valid), self.k, f(self.cats),
            f(str(int(t in self.found)) for t in range(self.k)),
            f"{len(self.found) / max(self.k, 1):.4f}", int(self.all_found()),
            f("" if t not in self.found else str(self.found[t][1]) for t in range(self.k)),
            f("" if t not in self.found else str(self.found[t][0] + 1) for t in range(self.k)),
            f("" if t not in self.found else f"{self.found[t][2]:.3f}" for t in range(self.k)),
            f("" if not np.isfinite(d) else f"{d:.3f}" for d in self.min_dist),
            len(self.decls),
            sum(1 for _, _, _, d in self.decls if d > self.success_dist),
            ";".join(f"{a + 1}:{t}:{s}:{'inf' if not np.isfinite(d) else f'{d:.3f}'}" for a, t, s, d in self.decls),
            ";".join(f"{a + 1}:{t}:{s}" for a, t, s in self.received),
            ";".join(f"{a + 1}:{t}:{s}" for a, t, s in self.claims),
            ";".join(f"{a + 1}:{t}:{s}" for a, t, s in self.unclaims),
        ]

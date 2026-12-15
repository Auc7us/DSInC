"""HM3D-M3 benchmark episodes (multi-agent, multi-object goal navigation) on our harness.

HM3D-M3 (arXiv 2610.20121) gives, per episode: K agent start poses, an unordered goal set
(each goal: category, modality ON/TN/IIN, success ``reach_points``), a path budget
``budget_geo`` and the oracle team makespan. Positions are Habitat world coordinates.

Our evaluation loop iterates a Habitat ObjectNav dataset, so ``convert`` writes one
*carrier* ObjectNav episode per HM3D-M3 episode (same scene, agent 0's start pose; the
carrier's own ObjectNav goal is ignored). Habitat renumbers episode ids to the position
within each scene file, so carrier i of a scene is the i-th selected HM3D-M3 episode of that
scene in ``episode_id`` order; ``convert`` also writes the selected episodes next to the
carriers (``m3_episodes.json.gz``) and ``M3Index`` on that file resolves (scene, i) back.
``keep`` selects episodes (e.g. one team size K, or Val-1000 minus Mini-100).

usage: python -m utils.m3 <m3_episodes.json.gz> <objectnav content dir> <out dataset dir> [K] [exclude.json.gz]
"""
import gzip
import json
import os
import sys
from typing import Callable, Dict, List, Optional


def _scene_short(scene_id: str) -> str:
    """'hm3d/val//00862-LT9Jq6dN3Ea/LT9Jq6dN3Ea.basis.glb' -> 'LT9Jq6dN3Ea'."""
    return os.path.basename(str(scene_id)).split(".")[0]


def load_episodes(path: str) -> List[Dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        data = json.load(fh)
    return data["episodes"] if isinstance(data, dict) else data


def by_scene(episodes: List[Dict]) -> Dict[str, List[Dict]]:
    out: Dict[str, List[Dict]] = {}
    for ep in episodes:
        out.setdefault(_scene_short(ep["scene_id"]), []).append(ep)
    for eps in out.values():
        eps.sort(key=lambda e: str(e["episode_id"]))
    return out


class M3Index:
    """Resolve a carrier (scene, episode_id = index within the scene file) to its episode.
    Build it on the ``m3_episodes.json.gz`` written by ``convert`` for that dataset."""

    def __init__(self, path: str):
        self.scenes = by_scene(load_episodes(path))

    def lookup(self, scene_id: str, episode_id) -> Optional[Dict]:
        eps = self.scenes.get(_scene_short(scene_id), [])
        try:
            i = int(episode_id)
        except (TypeError, ValueError):
            return None
        return eps[i] if 0 <= i < len(eps) else None


def convert(m3_path: str, content_dir: str, out_dir: str,
            keep: Callable[[Dict], bool] = lambda ep: True) -> Dict[str, int]:
    kept = [ep for ep in load_episodes(m3_path) if keep(ep)]
    scenes = by_scene(kept)
    os.makedirs(os.path.join(out_dir, "content"), exist_ok=True)
    with gzip.open(os.path.join(out_dir, "m3_episodes.json.gz"), "wt") as fh:
        json.dump({"episodes": kept}, fh)
    counts = {}
    for short, eps in sorted(scenes.items()):
        with gzip.open(os.path.join(content_dir, f"{short}.json.gz"), "rt") as fh:
            data = json.load(fh)
        template = data["episodes"][0]
        carriers = []
        for ep in eps:
            c = dict(template)
            c["episode_id"] = str(len(carriers))
            c["start_position"] = [float(x) for x in ep["agents"][0]["start_position"]]
            c["start_rotation"] = [float(x) for x in ep["agents"][0]["start_rotation"]]
            carriers.append(c)
        data["episodes"] = carriers
        with gzip.open(os.path.join(out_dir, "content", f"{short}.json.gz"), "wt") as fh:
            json.dump(data, fh)
        counts[short] = len(carriers)
    # top-level split file: the source one (category ids), no inline episodes
    with gzip.open(os.path.join(os.path.dirname(content_dir.rstrip("/")), "val.json.gz"), "rt") as fh:
        top = json.load(fh)
    with gzip.open(os.path.join(out_dir, "val.json.gz"), "wt") as fh:
        json.dump(top, fh)
    return counts


if __name__ == "__main__":
    k = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    excl = {str(e["episode_id"]) for e in load_episodes(sys.argv[5])} if len(sys.argv) > 5 else set()
    c = convert(*sys.argv[1:4], keep=lambda ep: (not k or len(ep["agents"]) == k)
                and str(ep["episode_id"]) not in excl)
    print(f"{len(c)} scenes, {sum(c.values())} carrier episodes")

"""Layout metrics for comparing routing methods on the same case (used by `compare_methods.py` and
the hierarchical tests). Pure functions of a solved `RouteTree` — they don't care which solver made it.

    length / elbows / tees   the obvious counts (shared runs counted once)
    score                    the shared objective: length + lambda_fitting*(elbows+tees)
                             + lambda_vertical*horizontal_tap  (same as Stage 2 / hierarchical)
    turns per path           direction changes along each source -> sink path, INCLUDING turns taken
                             at a tee — the "snaking" measure (a straight main + one drop = 1-2)
    z levels                 distinct elevations carrying horizontal pipe — fewer = runs that share
                             one height instead of stepping to every tap height
    lb gap                   % over the L1 bounding-box lower bound (free-space; obstacles add detour)
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from .datamodel import RouteTree, _turn_angle_deg
from .draft import _horizontal_tap_length
from .grid import _route_clears
from .report import _tree_lower_bound


def _key(p) -> tuple:
    return tuple(round(float(c), 6) for c in p)


def source_sink_paths(tree: RouteTree) -> list[list[np.ndarray]]:
    """The polyline from the source to each sink through the tree (shared runs repeated per path)."""
    adj: dict = defaultdict(list)  # junction key -> [(other key, polyline from this junction)]
    for e in tree.edges:
        pts = [n.position for n in e.nodes]
        a, b = _key(pts[0]), _key(pts[-1])
        adj[a].append((b, pts))
        adj[b].append((a, pts[::-1]))
    root = _key(tree.source.position)
    parent: dict = {root: None}
    q = deque([root])
    while q:
        u = q.popleft()
        for v, pts in adj[u]:
            if v not in parent:
                parent[v] = (u, pts)
                q.append(v)
    paths = []
    for s in tree.sinks:
        k = _key(s.position)
        if k not in parent:
            continue
        chunks = []
        while parent[k] is not None:
            u, pts = parent[k]
            chunks.append(pts)
            k = u
        poly: list = []
        for pts in reversed(chunks):
            poly += pts if not poly else pts[1:]
        paths.append(poly)
    return paths


def _turns(poly: list[np.ndarray]) -> int:
    pts = [p for i, p in enumerate(poly) if i == 0 or np.linalg.norm(p - poly[i - 1]) > 1e-9]
    return sum(
        1 for i in range(1, len(pts) - 1) if _turn_angle_deg(pts[i - 1], pts[i], pts[i + 1]) > 1.0
    )


def horizontal_z_levels(tree: RouteTree) -> int:
    zs = set()
    for e in tree.edges:
        for seg in e.segments:
            v = seg.vector
            if abs(v[2]) < 1e-9 and seg.length > 1e-9:
                zs.add(round(float(seg.start.position[2]), 6))
    return len(zs)


def tree_metrics(
    tree: RouteTree,
    obstacles: tuple = (),
    lambda_fitting: float = 0.3,
    lambda_vertical: float = 0.3,
) -> dict:
    """All comparison metrics for one solved tree, as a flat dict."""
    turns = [_turns(p) for p in source_sink_paths(tree)] or [0]
    htap = _horizontal_tap_length(tree)
    lb = _tree_lower_bound(tree.source, tree.sinks)
    length = tree.total_length
    fittings = tree.n_elbows + tree.n_tees
    return {
        "length_m": length,
        "elbows": tree.n_elbows,
        "tees": tree.n_tees,
        "fittings": fittings,
        "horizontal_tap_m": htap,
        "score": length + lambda_fitting * fittings + lambda_vertical * htap,
        "turns_mean": float(np.mean(turns)),
        "turns_max": int(max(turns)),
        "z_levels": horizontal_z_levels(tree),
        "lb_gap_pct": 100.0 * (length - lb) / lb if lb else 0.0,
        "collision_free": _route_clears(tree, tuple(obstacles)),
    }

"""The discrete substrate the grid stages route on: the (generalized) Hanan grid + traversability.

The optimal rectilinear-Steiner tree's tees provably lie on the **Hanan grid** (all combinations of
the terminals' x/y/z values), so a coarse per-terminal grid — not a fine voxel grid — is enough, and
A* on it is cheap. Augmenting the grid with obstacle/allowed box *faces* (the 'escape graph') is what
lets a rectilinear route hug a boundary and go around it; for AABB obstacles the optimal
obstacle-avoiding rectilinear tree provably uses only terminal + box-face coordinates.

Keep-out and keep-in are two inputs to ONE `edge_ok` predicate — A* never distinguishes them. This
module also carries `_route_clears`, the closed-form obstacle check the solver validates against (the
same slab test it routed with, so there is no draft-vs-check mismatch).
"""

from __future__ import annotations

import numpy as np

from .datamodel import Box, RouteTree


def _hanan_axes(terminals: np.ndarray, boxes: tuple = ()) -> list[np.ndarray]:
    """Sorted unique coordinate values per axis — the (generalized) Hanan grid lines.

    Through the terminals, plus every obstacle/allowed box FACE. Adding box faces is what lets a
    rectilinear route hug a boundary and go around it: for AABB obstacles the optimal
    obstacle-avoiding rectilinear tree provably uses only terminal + box-face coordinates (the
    'escape graph'), so this coarse grid stays sufficient — no fine voxelization.
    """
    rows = [np.asarray(terminals, dtype=float)]
    for b in boxes:
        rows.append(np.stack([b.lo, b.hi]))
    pts = np.vstack(rows)
    return [np.unique(pts[:, ax]) for ax in range(3)]


def _segment_hits_box(
    a: np.ndarray, b: np.ndarray, box: Box, eps: float = 1e-6
) -> bool:
    """Does the segment a->b pass through the OPEN interior of `box`? Closed-form (slab method),
    no sampling. We test against the box shrunk by `eps` so a segment running *along a face* (the
    escape lane) is allowed while a segment cutting *through* the interior is blocked. `eps` is a
    numerical hair, not a physical clearance (radius is ignored for now).

    The slab method: for each axis, the segment is inside that axis's slab for a t-interval;
    intersect the three with [0,1]. A positive-length surviving interval means the segment spends
    real length inside the box -> a hit. A mere touch (zero-length) or a graze along a face does
    not.
    """
    lo, hi = box.lo + eps, box.hi - eps
    if np.any(lo >= hi):  # degenerate/thin box after shrink: nothing to hit
        return False
    a = np.asarray(a, float)
    d = np.asarray(b, float) - a
    t0, t1 = 0.0, 1.0
    for k in range(3):
        if abs(d[k]) < 1e-12:  # parallel to this slab: must start strictly inside it
            if a[k] <= lo[k] or a[k] >= hi[k]:
                return False
        else:
            ta, tb = (lo[k] - a[k]) / d[k], (hi[k] - a[k]) / d[k]
            if ta > tb:
                ta, tb = tb, ta
            t0, t1 = max(t0, ta), min(t1, tb)
            if t0 >= t1:
                return False
    return t1 > t0


def _make_edge_ok(obstacles: tuple = (), allowed: tuple | None = None):
    """Build the single traversability predicate A* consults per grid edge. Keep-out and keep-in
    are two optional inputs to the SAME boolean — A* never distinguishes them:

        edge_ok(a, b) = (endpoints share an allowed box, if any given)  AND  (hits no obstacle)

    Allowed-zones use endpoint membership in one convex box: since a box is convex, both endpoints
    inside it guarantees the whole segment is inside (this is the safe-corridor guarantee, so the
    'middle of the segment' is never missed and no sampling is needed). With no allowed boxes the
    world defaults to free space; with no obstacles nothing is blocked (today's behavior).
    """

    def edge_ok(a: np.ndarray, b: np.ndarray) -> bool:
        if allowed is not None and not any(
            box.contains(a) and box.contains(b) for box in allowed
        ):
            return False
        return not any(_segment_hits_box(a, b, ob) for ob in obstacles)

    return edge_ok


def _grid_coord(idx: tuple, axes: list[np.ndarray]) -> np.ndarray:
    return np.array([axes[a][idx[a]] for a in range(3)], dtype=float)


def _grid_index(pt: np.ndarray, axes: list[np.ndarray]) -> tuple:
    """Nearest Hanan node to a world point (terminals sit exactly on grid lines by construction)."""
    return tuple(int(np.argmin(np.abs(axes[a] - pt[a]))) for a in range(3))


def _grid_step_cost(a: tuple, b: tuple, axes: list[np.ndarray]) -> float:
    return float(np.abs(_grid_coord(a, axes) - _grid_coord(b, axes)).sum())


def _grid_neighbors(idx: tuple, axes: list[np.ndarray]) -> list[tuple]:
    """Grid-adjacent nodes: one grid line up/down along each axis (axis-aligned moves only)."""
    out = []
    for ax in range(3):
        for d in (-1, 1):
            j = list(idx)
            j[ax] += d
            if 0 <= j[ax] < len(axes[ax]):
                out.append(tuple(j))
    return out


def _route_clears(tree: RouteTree, obstacles: tuple) -> bool:
    """The real obstacle check: does any segment of the routed tree cut through a keep-out box?
    Uses the same closed-form slab test the solver routed against — no sampling."""
    return not any(
        _segment_hits_box(seg.start.position, seg.end.position, ob)
        for edge in tree.edges
        for seg in edge.segments
        for ob in obstacles
    )

"""Stage 1 — the discrete draft: sequential A* on the Hanan grid.

`stage_draft(problem) -> GridDraft` grows a tree by connecting sinks one at a time via A* to the
NEAREST point on the tree built so far (not back to the source) — the classic rectilinear-Steiner
heuristic. Sharing emerges for free, and it is the obstacle-ready global planner: keep-out
`obstacles` and keep-in `allowed` boxes are consulted through the problem's single `edge_ok`
predicate, and the grid is augmented with their box faces so a route can hug a boundary and go
around it. In free space this hits the bounding-box lower bound, so it is already length-optimal;
it is deliberately unaware of fittings and corridor merging — those are Stage 2's job — so this stage
stays exactly the length-optimal draft its tests pin down.
"""

from __future__ import annotations

import heapq
import itertools

import numpy as np

from .draft import GridDraft
from .grid import (
    _grid_coord,
    _grid_index,
    _grid_neighbors,
    _grid_step_cost,
    _hanan_axes,
)
from .problem import RoutingProblem


def _astar_to_tree(
    start: tuple,
    tree: set,
    axes: list[np.ndarray],
    term_pts: np.ndarray,
    eps: float = 1e-3,
    edge_ok=None,
) -> list[tuple]:
    """A* from grid node `start` to ANY node already in `tree` (multi-target: the tap point).

    Length is the primary cost; only NEW pipe is paid, and reaching any tree node ends the search.
    A tiny secondary reward `eps * lane_popularity * step` breaks length-ties toward lanes whose
    perpendicular coordinates are shared by many terminals — i.e. central risers/trunks that later
    sinks will reuse. This is what steers the FIRST connection into the shared basin (without it,
    an arbitrary equal-length tie-break strands later sinks; cf. cases 5 and 8). `eps` is kept
    small enough that it never overrides a genuine length gap (>= 1 on the integer grid) — so the
    combined-cost search is admissible for length and only *perturbs ties*, not the length optimum.
    """
    tree_coords = [_grid_coord(t, axes) for t in tree]

    def h(n: tuple) -> float:
        c = _grid_coord(n, axes)
        return min(float(np.abs(c - tc).sum()) for tc in tree_coords)

    def lane_bonus(node: tuple, nb: tuple) -> float:
        ax = int(np.argmax(np.abs(np.array(nb) - np.array(node))))
        perp = [a for a in range(3) if a != ax]
        c = _grid_coord(nb, axes)
        return sum(int(np.sum(np.abs(term_pts[:, p] - c[p]) < 1e-9)) for p in perp)

    # queue entries: (priority, g_length, secondary, node, parent)
    pq = [(h(start), 0.0, 0.0, start, None)]
    came: dict = {}
    seen: dict = {}
    while pq:
        _, g, sec, node, parent = heapq.heappop(pq)
        if node in came:
            continue
        came[node] = parent
        if node in tree:
            path = [node]
            while came[path[-1]] is not None:
                path.append(came[path[-1]])
            return path[::-1]  # tree tap -> ... -> start
        for nb in _grid_neighbors(node, axes):
            if edge_ok is not None and not edge_ok(
                _grid_coord(node, axes), _grid_coord(nb, axes)
            ):
                continue  # blocked by an obstacle / outside the allowed zone
            step = _grid_step_cost(node, nb, axes)
            ng = g + step
            nsec = sec - eps * lane_bonus(node, nb) * step
            if nb not in seen or ng + nsec < seen[nb] - 1e-12:
                seen[nb] = ng + nsec
                heapq.heappush(pq, (ng + nsec + h(nb), ng, nsec, nb, node))
    raise RuntimeError("A* found no path to the tree (disconnected grid?)")


def _draft_orders(n: int, max_perms: int = 6) -> list[tuple]:
    """Sink insertion orders to try. Which sink is connected first sets the shared basin, so we
    keep the cheapest over several orders (same 'seed several, keep best' pattern as solve_tree).
    N is tiny (fixtures per unit) so enumerate all orders; guard huge N with a farthest-first seed.
    """
    if n <= max_perms:
        return list(itertools.permutations(range(n)))
    return [tuple(range(n))]  # TODO: farthest-first + samples when N is ever this large


def _draft_once(
    source,
    sinks,
    order: tuple,
    axes: list[np.ndarray],
    term_pts: np.ndarray,
    eps: float,
    edge_ok=None,
) -> tuple[set, float]:
    """One sequential-A* draft for a given sink order. Returns (undirected grid-edge set, length)."""
    tree = {_grid_index(source.position, axes)}
    edge_set: set = set()
    total = 0.0
    for si in order:
        sink_i = _grid_index(sinks[si].position, axes)
        if sink_i in tree:
            continue  # sink already lies on the run built so far
        path = _astar_to_tree(sink_i, tree, axes, term_pts, eps, edge_ok)
        for a, b in itertools.pairwise(path):
            key = tuple(sorted((a, b)))
            if key not in edge_set:
                edge_set.add(key)
                total += _grid_step_cost(a, b, axes)
            tree.add(a)
            tree.add(b)
    return edge_set, total


def stage_draft(problem: RoutingProblem) -> GridDraft:
    """Stage 1 — the A* Hanan-grid draft: the cheapest (by raw length) sequential-A* tree over the
    candidate sink orders, respecting obstacles / allowed-zones through the problem's single
    `edge_ok` predicate. The grid is augmented with box faces so a route can hug and go around a
    keep-out. This is the *initial path*; the fitting/vertical objective and any corridor merging
    happen in Stage 2 (`stage_relax_corridors`), so this stage stays exactly the length-optimal
    draft its tests pin down."""
    source, sinks = problem.source, problem.sinks
    obstacles, allowed = problem.obstacles, problem.allowed
    eps = problem.params.eps
    terminals = problem.terminals
    boxes = tuple(obstacles) + (tuple(allowed) if allowed else ())
    axes = _hanan_axes(terminals, boxes)
    edge_ok = problem.edge_ok()
    best: tuple | None = None
    for order in _draft_orders(len(sinks)):
        edge_set, total = _draft_once(
            source, sinks, order, axes, terminals, eps, edge_ok
        )
        if best is None or total < best[1] - 1e-9:
            best = (edge_set, total)
    return GridDraft(best[0], axes)

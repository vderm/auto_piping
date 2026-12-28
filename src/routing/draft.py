"""`GridDraft` — the discrete intermediate the grid stages hand each other, and its operations.

A `GridDraft` is an undirected set of grid edges over a fixed Hanan `axes`. It is the **currency
between grid-based stages**: Stage 1 (`stage_draft`) produces one, Stage 2 (`stage_relax_corridors`)
consumes and returns one, and any future grid heuristic does the same. `to_tree` is the single
documented bridge from this discrete plane to the continuous `RouteTree` plane (where a JAX refine
stage would live). Scoring and the collision check are methods so a stage reads `draft.score(problem)`
rather than re-passing the same six arguments.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .datamodel import Fitting, Node, Route, RouteTree, _assemble_route
from .grid import _grid_coord, _grid_index, _grid_step_cost, _route_clears


@dataclass
class GridDraft:
    """An undirected grid-edge set over a fixed Hanan `axes` — the grid stages' shared artifact.

    `edge_set` is a set of `(a, b)` pairs of `(i, j, k)` axis-index tuples (sorted, so undirected);
    `axes` is the per-axis sorted coordinate lines they index into. Because a merge never re-runs A*
    or changes the grid, a relaxed draft still indexes into the SAME `axes` as the draft it came
    from — that is what makes Stage 2 unable to regress Stage 1's obstacle-avoidance.
    """

    edge_set: set
    axes: list  # list[np.ndarray], one sorted coordinate array per axis

    @property
    def total_length(self) -> float:
        """Raw L1 length of the drafted pipe (each shared grid edge counted once)."""
        return sum(_grid_step_cost(a, b, self.axes) for a, b in self.edge_set)

    def to_tree(self, problem) -> RouteTree:
        """Bridge to the continuous plane: assemble this edge set into a `RouteTree` of junctions."""
        return _edges_to_tree(problem.source, problem.sinks, self.edge_set, self.axes)

    def score(self, problem) -> float:
        """The routing objective on this draft: length + fitting cost + horizontal-tap cost."""
        return _score_edge_set(
            problem.source,
            problem.sinks,
            self.edge_set,
            self.axes,
            problem.params.lambda_fitting,
            problem.params.lambda_vertical,
        )

    def clears(self, problem) -> bool:
        """Does the assembled tree avoid every keep-out AND stay inside the allowed zones (if any)?

        The obstacle half uses the same slab test the draft routed against. The allowed half —
        unlike the raw Stage-1 draft — is re-checked here too, so a Stage-2 merge can never push a
        run outside its keep-in corridor even though corridor detection only looks at obstacles.
        """
        tree = self.to_tree(problem)
        if not _route_clears(tree, problem.obstacles):
            return False
        if problem.allowed:
            for edge in tree.edges:
                for seg in edge.segments:
                    a, b = seg.start.position, seg.end.position
                    if not any(
                        box.contains(a) and box.contains(b) for box in problem.allowed
                    ):
                        return False
        return True


def _horizontal_tap_length(tree: RouteTree) -> float:
    """Total *horizontal* length of every fixture's final (tap) segment — 0 when the last approach
    is vertical. A soft preference for a vertical last approach to a sink (a fixture is fed from a
    riser/runner that drops or rises the last bit, not one that jogs sideways into it). See the
    `lambda_vertical` term used by the score."""
    total = 0.0
    for edge in tree.edges:
        seg = None
        if edge.sink.kind == "sink" and edge.segments:
            seg = edge.segments[-1]  # tap is the sink-adjacent segment
        elif edge.source.kind == "sink" and edge.segments:
            seg = edge.segments[0]
        if seg is None:
            continue
        v = seg.vector
        total += float(abs(v[0]) + abs(v[1]))  # x,y is horizontal; z is the vertical approach
    return total


def _score_edge_set(
    source: Node,
    sinks: list[Node],
    edge_set: set,
    axes: list[np.ndarray],
    lambda_fitting: float,
    lambda_vertical: float,
) -> float:
    """The piecewise-linear routing objective on a drafted grid-edge set:

        length  +  lambda_fitting * (elbows + tees)  +  lambda_vertical * horizontal_tap_length

    Because it is linear/constant in the shared coordinates, its minimum is always at a breakpoint
    (a box face or a terminal coord), so we enumerate candidate lanes and pick the cheapest by this
    score rather than solving a continuous program."""
    tree = _edges_to_tree(source, sinks, edge_set, axes)
    fittings = tree.n_elbows + tree.n_tees
    return (
        tree.total_length
        + lambda_fitting * fittings
        + lambda_vertical * _horizontal_tap_length(tree)
    )


def _edges_to_tree(
    source: Node, sinks: list[Node], edge_set: set, axes: list[np.ndarray]
) -> RouteTree:
    """Turn the grid-edge set into a RouteTree of junctions (source/sinks/tees) and Routes.

    A grid node is a *junction* iff it is a terminal or its degree != 2 (a branch or dead end);
    degree-2 nodes are interior turns/pass-throughs. Each maximal chain between two junctions
    becomes one edge Route (its degree-2 turns fold into elbows via `_assemble_route`). A junction
    with degree >= 3 is a physical tee (whether or not a sink also sits there — a pass-through tap).
    """
    adj: dict = defaultdict(set)
    for a, b in edge_set:
        adj[a].add(b)
        adj[b].add(a)

    src_idx = _grid_index(source.position, axes)
    sink_by_idx = {_grid_index(s.position, axes): s for s in sinks}
    terminals = {src_idx, *sink_by_idx}
    kept = {n for n in adj if len(adj[n]) != 2 or n in terminals}

    # Node objects for junctions: reuse the given source/sink Nodes; mint tee Nodes for the rest.
    tee_nodes: dict = {}
    tees: list[Node] = []
    for idx in kept:
        if idx not in terminals:
            nd = Node(_grid_coord(idx, axes), kind="tee", name=f"tee_{len(tees) + 1}")
            tee_nodes[idx] = nd
            tees.append(nd)

    def junction(idx: tuple) -> Node:
        if idx == src_idx:
            return source
        if idx in sink_by_idx:
            return sink_by_idx[idx]
        return tee_nodes[idx]

    # A junction is a physical tee when >= 3 pipe ports meet there. Ports = graph degree plus a
    # fixture port when a sink/source also sits on the node: so a sink *passed through* by the
    # trunk (degree 2 + its fixture = 3 ports) is a tee, while a dead-end sink (degree 1) is not.
    def ports(idx: tuple) -> int:
        return len(adj[idx]) + (1 if idx in terminals else 0)

    tee_fittings = [
        Fitting(junction(idx), angle_deg=None) for idx in kept if ports(idx) >= 3
    ]

    # Trace each maximal chain between two kept junctions; degree-2 interior nodes become elbows.
    edges: list[Route] = []
    walked: set = set()
    for u in kept:
        for first in adj[u]:
            if (u, first) in walked:
                continue
            chain = [u, first]
            prev, cur = u, first
            while cur not in kept:
                nxt = next(x for x in adj[cur] if x != prev)
                chain.append(nxt)
                prev, cur = cur, nxt
            walked.add((u, first))
            walked.add((cur, chain[-2]))  # skip the reverse walk of the same chain
            interior = [
                Node(_grid_coord(c, axes), kind="fitting", name=f"elbow_{i + 1}")
                for i, c in enumerate(chain[1:-1])
            ]
            edges.append(_assemble_route(junction(u), junction(cur), interior))
    return RouteTree(source, sinks, tees, edges, tee_fittings)

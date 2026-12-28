"""Human-readable reporting + the reference bounds the tests assert against.

`describe` / `describe_tree` pretty-print a solved `Route` / `RouteTree` (used by the demo and the
verbose test runs). `_expected_single` and `_tree_lower_bound` are the *reference* values the tests
compare a solve to — a single route's Manhattan/straight length, and a valid lower bound on any tree.
They live with reporting because they are about judging/printing a result, not producing one.
"""

from __future__ import annotations

import numpy as np

from .datamodel import Node, Route, RouteTree


def _path_str(route: Route) -> str:
    return " -> ".join(
        "[" + ", ".join(f"{c:g}" for c in n.position) + "]" for n in route.nodes
    )


def describe(route: Route) -> str:
    lines = [
        f"  path      : {_path_str(route)}",
        f"  length    : {route.total_length:.4f} m   (segments: {len(route.segments)}, "
        f"elbows: {route.n_elbows})",
    ]
    for i, fitn in enumerate(route.fittings, 1):
        lines.append(
            f"  elbow {i}   : {fitn.angle_deg:.1f}deg at "
            f"[{', '.join(f'{c:g}' for c in fitn.node.position)}]"
        )
    return "\n".join(lines)


def _edge_label(edge: Route) -> str:
    """Short 'from->to' tag for a tree edge, e.g. 'source->tee_1' or 'tee_1->sink'."""

    def tag(n: Node) -> str:
        return n.name or n.kind

    return f"{tag(edge.source)}->{tag(edge.sink)}"


def describe_tree(tree: RouteTree) -> str:
    lines = []
    for edge in tree.edges:
        lines.append(
            f"  {_edge_label(edge):<16}: {_path_str(edge)}   "
            f"(len {edge.total_length:.4g} m, elbows {edge.n_elbows})"
        )
    lines.append(
        f"  {'total':<16}: {tree.total_length:.4f} m   "
        f"(tees: {tree.n_tees}, elbows: {tree.n_elbows})"
    )
    return "\n".join(lines)


def _expected_single(source: Node, sink: Node, axis_aligned: bool) -> float:
    """Reference length for one source->sink: L1 (Manhattan) if axis-aligned, else straight-line."""
    if axis_aligned:
        return float(np.sum(np.abs(sink.position - source.position)))
    return source.distance_to(sink)


def _tree_lower_bound(source: Node, sinks: list[Node]) -> float:
    """A valid *lower bound* on any tree connecting {source, sinks}: the L1 bounding-box span
    (sum over axes of max-min terminal coordinate). The tree must cross each axis's extent at
    least once, so it can never be shorter. It is *tight* whenever no terminal forces a detour
    (all six gridworld cases). We check the solve against this rather than a brute-forced Steiner
    optimum on purpose: the goal is a layout close to the minimum and robust to site conditions,
    not the exact optimum (see routing-design-philosophy). A solve within a few % of this is good.
    """
    pts_all = np.vstack([source.position] + [s.position for s in sinks])
    return float(np.sum(pts_all.max(axis=0) - pts_all.min(axis=0)))

"""Continuous single-source solvers (JAX): `solve_route` and `solve_tree`.

These are the *continuous-optimization* entry points, distinct from the grid Steiner pipeline:

    `solve_route`  one source -> one sink: optimise the elbow positions of a single path.
    `solve_tree`   one source -> N sinks through ONE shared branch node (a manifold). Kept as the
                   single-manifold reference; the general sequential-tee trunk is `solve_steiner`.

Both place turning points by minimising centerline length plus a smooth axis-alignment penalty with
JAX value-and-grad + L-BFGS-B. This is also where the *parked* JAX machinery lives that a future
continuous refine stage (`stage_jax_refine`) will build on.
"""

from __future__ import annotations

import jax

# Geometry is in metres; single-precision rounds 10.0 - 9.9999 poorly for a gradient solve, so
# ask JAX for float64 before anything touches jax.numpy.
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402  (must follow the x64 config above)
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from .datamodel import Fitting, Node, Route, RouteTree, _assemble_route  # noqa: E402

# --------------------------------------------------------------------------- objective


def _smooth_abs(x, eps: float = 1e-9):
    """|x| made differentiable at 0 (sqrt(x^2+eps)), so gradients through the penalty behave."""
    return jnp.sqrt(x * x + eps)


def _path_points(source: np.ndarray, waypoints_flat, sink: np.ndarray):
    """Stack fixed endpoints around the free waypoints into a (K+2, 3) polyline."""
    w = waypoints_flat.reshape(-1, 3)
    return jnp.concatenate([source[None, :], w, sink[None, :]], axis=0)


# TODO [vderm]: expand this to have multiple objectives (fittings, maintenance access, pressure balance)
# TODO [vderm]: preferred spaces -> have pipes in the walls
# TODO [vderm]: non-traversable spaces -> have pipes not go through structural elements
def _objective(waypoints_flat, source, sink, axis_aligned: bool, axis_weight: float):
    """Total centerline length, plus (if axis_aligned) a penalty for non-axis-aligned segments.

    The axis penalty per segment is sum of pairwise products of |components|: it is ~0 iff at
    most one of dx,dy,dz is non-zero, i.e. the run is parallel to a world axis. Minimising
    length subject to that penalty turns a diagonal into the shortest L / staircase of right
    angles between the same endpoints.
    """
    pts = _path_points(source, waypoints_flat, sink)
    deltas = pts[1:] - pts[:-1]  # (K+1, 3) segment vectors
    seg_len = jnp.sqrt(jnp.sum(deltas**2, axis=1) + 1e-12)
    total_len = jnp.sum(seg_len)
    if not axis_aligned:
        return total_len
    a = _smooth_abs(deltas)  # (K+1, 3)
    axis_pen = jnp.sum(a[:, 0] * a[:, 1] + a[:, 1] * a[:, 2] + a[:, 0] * a[:, 2])
    return total_len + axis_weight * axis_pen


def _edge_cost(start, end, waypoints, axis_aligned: bool, axis_weight: float):
    """Length (+ axis penalty) of the polyline start -> waypoints -> end. Shared by the tree."""
    pts = jnp.concatenate([start[None, :], waypoints, end[None, :]], axis=0)
    deltas = pts[1:] - pts[:-1]
    cost = jnp.sum(jnp.sqrt(jnp.sum(deltas**2, axis=1) + 1e-12))
    if axis_aligned:
        a = _smooth_abs(deltas)
        cost = cost + axis_weight * jnp.sum(
            a[:, 0] * a[:, 1] + a[:, 1] * a[:, 2] + a[:, 0] * a[:, 2]
        )
    return cost


def _tree_objective(x, source, sinks, n_wp, axis_aligned: bool, axis_weight: float):
    """Total length (+ axis penalty) of the trunk `source->B` plus every branch `B->sink_i`.

    `x` packs the branch node B (first 3 values) then `n_wp` waypoints for each of the `N+1`
    edges. Because the trunk `source->B` is a single edge, its shared run is counted exactly once;
    minimizing this sum slides B to the Manhattan-median of {source, sinks}, so a trunk appears
    without any explicit "merge" reward.
    """
    n = sinks.shape[0]
    b = x[:3]
    wp = x[3:].reshape(n + 1, n_wp, 3)
    total = _edge_cost(source, b, wp[0], axis_aligned, axis_weight)
    for i in range(n):
        total = total + _edge_cost(b, sinks[i], wp[i + 1], axis_aligned, axis_weight)
    return total


# --------------------------------------------------------------------------- solver


def min_elbows(
    source: np.ndarray, sink: np.ndarray, axis_aligned: bool, tol: float = 1e-6
) -> int:
    """Fewest elbows a route needs. Diagonal runs need 0; an axis-aligned run needs one elbow
    per extra axis it must traverse (differs in 1 axis -> 0, 2 -> 1, 3 -> 2)."""
    if not axis_aligned:
        return 0
    n_axes = int(np.sum(np.abs(np.asarray(sink) - np.asarray(source)) > tol))
    return max(0, n_axes - 1)


def solve_route(
    source: Node,
    sink: Node,
    *,
    axis_aligned: bool = True,
    n_elbows: int | None = None,
    axis_weight: float = 50.0,
    snap_tol: float = 1e-3,
    seed: int = 0,
) -> Route:
    """Optimise the elbow positions connecting `source` to `sink` and assemble a Route.

    axis_aligned : if True, runs are pushed parallel to world axes (pipe-elbow-pipe); if False,
                   a single straight (possibly diagonal) run is used.
    n_elbows     : number of interior turning points; defaults to `min_elbows(...)`.
    axis_weight  : strength of the axis-alignment penalty relative to length.
    snap_tol     : after solving, waypoint coordinates within this distance (m) of a source/sink
                   coordinate are snapped onto it — cleans the gridworld answer to exact axes.
    """
    src = source.position
    dst = sink.position
    k = min_elbows(src, dst, axis_aligned) if n_elbows is None else n_elbows

    if k == 0:
        waypoints: list[Node] = []
    else:
        # Initialise elbows evenly along the straight line, then nudge them off it so the
        # penalty has a gradient to follow (a perfectly symmetric start sits on a saddle).
        ts = np.linspace(0.0, 1.0, k + 2)[1:-1]
        init = np.array([src + t * (dst - src) for t in ts])
        rng = np.random.default_rng(seed)
        init = init + rng.normal(scale=0.1, size=init.shape)

        src_j = jnp.asarray(src)
        dst_j = jnp.asarray(dst)
        val_and_grad = jax.value_and_grad(_objective)

        def fun(x_flat: np.ndarray):
            v, g = val_and_grad(
                jnp.asarray(x_flat), src_j, dst_j, axis_aligned, axis_weight
            )
            return float(v), np.asarray(g, dtype=float)

        # NOTE [vderm]: can we just do a gradient descent? -> maybe not if we break pipes up
        res = minimize(
            fun,
            init.reshape(-1),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-9},
        )
        # Snap onto the gridworld axes defined by the endpoint coordinates.
        coords = _snap_to_anchors(res.x.reshape(-1, 3), np.stack([src, dst]), snap_tol)
        waypoints = [
            Node(coords[i], kind="fitting", name=f"elbow_{i + 1}")
            for i in range(coords.shape[0])
        ]

    return _assemble_route(source, sink, waypoints)


def _snap_to_anchors(coords: np.ndarray, anchors: np.ndarray, tol: float) -> np.ndarray:
    """Snap each coordinate onto the nearest anchor value within `tol` (per axis).

    `anchors` is a (M, 3) stack of fixed grid points (endpoints); this cleans the small residual
    the gradient solve leaves so a gridworld answer reads as exact axes.
    """
    out = np.asarray(coords, dtype=float).copy()
    flat = out.reshape(-1, 3)
    for i in range(flat.shape[0]):
        for ax in range(3):
            j = int(np.argmin(np.abs(anchors[:, ax] - flat[i, ax])))
            if abs(anchors[j, ax] - flat[i, ax]) < tol:
                flat[i, ax] = anchors[j, ax]
    return flat.reshape(out.shape)


def _staircase_init(start: np.ndarray, end: np.ndarray, w: int) -> np.ndarray:
    """`w` waypoints forming an axis-aligned x->y->z staircase from start to end.

    Two corners ([end_x, start_y, start_z] then [end_x, end_y, start_z]) turn any move into a
    Manhattan L/staircase; extra budget is parked on `end` (collinear, merged away later). Starting
    axis-aligned keeps the penalty near zero from the first step.
    """
    corners = np.array(
        [[end[0], start[1], start[2]], [end[0], end[1], start[2]]], dtype=float
    )
    if w <= 2:
        return corners[:w]
    return np.vstack([corners, np.tile(end, (w - 2, 1))])


def solve_tree(
    source: Node,
    sinks: list[Node],
    *,
    axis_aligned: bool = True,
    waypoint_budget: int = 2,
    axis_weight: float = 50.0,
    snap_tol: float = 1e-2,
    seed: int = 0,
    n_restarts: int = 8,
) -> RouteTree:
    """Route one source to N sinks through a single shared branch node (a tee / manifold).

    Optimises the branch node position and each edge's turning points jointly, minimising total
    length so the trunk `source->branch` is shared. Each edge gets `waypoint_budget` waypoints (2
    is enough for a 3D Manhattan run); unused ones fold away in `_assemble_route`'s collinear
    merge, so the branch/elbow counts come out clean.

    The landscape is non-convex: which edge (trunk vs. a branch) carries a shared direction change
    is a discrete choice, each a local minimum. We run `n_restarts` noisy inits and keep the best,
    so e.g. the z-climb lands in the *trunk* (cheaper, shared) rather than being paid per branch.
    """
    src = source.position
    sink_arr = np.stack([s.position for s in sinks])  # (N, 3)
    n = len(sinks)
    w = waypoint_budget
    pts_all = np.vstack([src[None, :], sink_arr])

    def pack(b: np.ndarray) -> np.ndarray:
        """Full variable vector for a given branch point: B, then a Manhattan staircase of
        waypoints per edge. Axis-aligned inits start at ~0 penalty, so the solve mainly *slides*
        B — a diagonal init instead starts with a large penalty that drags B into a wrong basin."""
        edges_ep = [(src, b)] + [(b, sink_arr[i]) for i in range(n)]
        wp = np.stack([_staircase_init(start, end, w) for start, end in edges_ep])
        return np.concatenate([b, wp.reshape(-1)])

    source_j = jnp.asarray(src)
    sinks_j = jnp.asarray(sink_arr)
    # JIT + compile once: n_wp/axis_aligned are static (they change the graph), so the many
    # restart iterations reuse one compiled value-and-grad instead of re-tracing each call.
    val_and_grad = jax.jit(jax.value_and_grad(_tree_objective), static_argnums=(3, 4))

    def fun(x_flat: np.ndarray):
        v, g = val_and_grad(
            jnp.asarray(x_flat), source_j, sinks_j, w, axis_aligned, axis_weight
        )
        return float(v), np.asarray(g, dtype=float)

    # Which edge carries a shared direction change (trunk vs. a branch) is a discrete choice, each
    # a local minimum — so seed the branch node at several telling points and keep the best. The
    # component-wise median is the L1-optimal branch for a manifold; a sink is the "tee sits on
    # that sink" case (a zero-length branch, e.g. case 6); the source anchors the degenerate star.
    candidates = [np.median(pts_all, axis=0), src, *sink_arr]
    rng = np.random.default_rng(seed)
    span = float(np.ptp(pts_all)) or 1.0
    best = None
    for r in range(max(n_restarts, len(candidates))):
        b0 = candidates[r] if r < len(candidates) else np.median(pts_all, axis=0)
        x0 = pack(b0)
        if r >= len(candidates):
            x0 = x0 + rng.normal(scale=0.25 * span, size=x0.shape)
        res = minimize(
            fun,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-9},
        )
        if best is None or res.fun < best.fun:
            best = res
    res = best
    b = _snap_to_anchors(res.x[:3], pts_all, snap_tol)
    wp = res.x[3:].reshape(n + 1, w, 3)
    branch = Node(b, kind="tee", name="tee_1")

    def edge_route(
        start_node: Node, end_node: Node, raw_wp: np.ndarray, prefix: str
    ) -> Route:
        anchors = np.stack([start_node.position, end_node.position])
        snapped = _snap_to_anchors(raw_wp, anchors, snap_tol)
        nodes = [
            Node(snapped[k], kind="fitting", name=f"{prefix}_elbow_{k + 1}")
            for k in range(snapped.shape[0])
        ]
        return _assemble_route(start_node, end_node, nodes)

    edges = [edge_route(source, branch, wp[0], "trunk")]
    for i in range(n):
        edges.append(edge_route(branch, sinks[i], wp[i + 1], f"branch{i + 1}"))

    # The branch node is where the trunk meets N outgoing branches: a tee (3 ports for N=2).
    tee_fittings = [Fitting(branch, angle_deg=None)]
    return RouteTree(source, sinks, [branch], edges, tee_fittings)

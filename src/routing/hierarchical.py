"""Hierarchical routing — main -> branch runner -> fixture stub — and the bend-aware A* under it.

Why this exists
===============
`solve_steiner` (Stage 1 sequential A* + Stage 2 corridor merge) is length-optimal-ish, but its
floor runs *snake*: each sink A*-connects to the NEAREST point of the tree so far, which is usually
the fixture placed just before it, so the "main" daisy-chains fixture -> fixture, stepping up and
down to every tap height (case 14 floor 1: basin z1.55 -> down to WC z1.25 -> up to shower z2.1).
In rectilinear geometry many layouts tie on length, and the greedy draft never even *generates*
the one a designer draws (one straight run along the wet wall at one height, short drops to each
fixture) — which on case 14 is also 0.3 m SHORTER. That is a parametrization problem, not a penalty
problem, so this module changes what is searched rather than re-weighting the same search.

Two solvers, sharing one search
===============================
`_astar_bend`  A* on the Hanan grid whose state is (node, incoming axis), so an elbow is paid
               *during* the search (`lambda_fitting` per bend) instead of only being scored after
               it. Equal-length ties go to the straighter path. Multi-source / multi-target.

`solve_bend_aware`   (alternative "B")  every sink is its own item; grow the tree Prim-style
                     (connect the cheapest remaining sink each round) with the bend-aware A*.
                     The ablation: "penalize the elbow inside the search", nothing else.

`solve_hierarchical` (alternative "C", with "A" built in)  route to the *bulk* first:
    1. group fixtures: split by storey (a z gap), then by wall line (sinks sharing x or y), and
       split a line wherever a wall blocks the straight run between neighbours;
    2. each group gets ONE straight runner along its wall at ONE elevation, picked from the
       group's tap heights (breakpoints: the objective is piecewise-linear in it), starting at the
       median (which minimises stub length); fixtures hang off it on vertical stubs (fixtures are
       leaves — stubs are never tapped by later connections);
    3. the trunk connects the runners (and any ungrouped fixtures) to the source Prim-style with
       the bend-aware A*; a runner may be extended along its own line to meet the trunk;
    4. coordinate descent over the runner elevations by the shared score, then the existing Stage 2
       corridor merge (so a riser that steps between the two faces of a slab opening goes plumb).

Both return a `RouteTree` and score with the SAME objective as Stage 2
(`length + lambda_fitting*(elbows+tees) + lambda_vertical*horizontal_tap`), so they are directly
comparable with `solve_steiner` (see `compare_methods.py`).

Limits (honest): grouping is a geometric rule, not IfcSpace-aware yet (pass `groups=` to override);
a group's runner is only ever at a tap height; Prim growth is greedy across groups; fixtures that
share no wall line (case 17) fall back to plain bend-aware routing; no flow weighting.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .datamodel import Node, RouteTree
from .draft import GridDraft
from .grid import _hanan_axes
from .problem import RoutingParams, RoutingProblem
from .stage_relax import stage_relax_corridors

_INF = float("inf")


# --------------------------------------------------------------------------- grid (memoised)


class _Grid:
    """The generalized Hanan grid of a problem, with coordinates as plain floats and a memoised
    traversability check (A* asks about the same edges many times across Prim rounds)."""

    def __init__(self, problem: RoutingProblem):
        boxes = tuple(problem.obstacles) + (
            tuple(problem.allowed) if problem.allowed else ()
        )
        self.axes = _hanan_axes(problem.terminals, boxes)
        self._ax = [list(map(float, a)) for a in self.axes]
        self.shape = tuple(len(a) for a in self._ax)
        self._edge_ok = problem.edge_ok()
        self._ok: dict = {}

    def coord(self, idx: tuple) -> tuple:
        return (self._ax[0][idx[0]], self._ax[1][idx[1]], self._ax[2][idx[2]])

    def index(self, pt) -> tuple:
        return tuple(
            int(np.argmin(np.abs(self.axes[a] - float(pt[a])))) for a in range(3)
        )

    def axis_index(self, axis: int, value: float) -> int:
        return int(np.argmin(np.abs(self.axes[axis] - value)))

    def step(self, a: tuple, b: tuple) -> float:
        ca, cb = self.coord(a), self.coord(b)
        return abs(ca[0] - cb[0]) + abs(ca[1] - cb[1]) + abs(ca[2] - cb[2])

    def ok(self, a: tuple, b: tuple) -> bool:
        key = (a, b) if a < b else (b, a)
        v = self._ok.get(key)
        if v is None:
            v = bool(self._edge_ok(np.array(self.coord(a)), np.array(self.coord(b))))
            self._ok[key] = v
        return v

    def neighbors(self, idx: tuple):
        for ax in range(3):
            for d in (-1, 1):
                j = idx[ax] + d
                if 0 <= j < self.shape[ax]:
                    nb = list(idx)
                    nb[ax] = j
                    yield tuple(nb), ax

    def line(self, fixed: tuple, axis: int, i0: int, i1: int) -> list[tuple]:
        """Grid nodes along `axis` from index i0 to i1 (inclusive, either order), other two fixed."""
        lo, hi = min(i0, i1), max(i0, i1)
        out = []
        for i in range(lo, hi + 1):
            n = list(fixed)
            n[axis] = i
            out.append(tuple(n))
        return out


def _chain_edges(nodes: list[tuple]) -> set:
    return {tuple(sorted((a, b))) for a, b in itertools.pairwise(nodes) if a != b}


# --------------------------------------------------------------------------- bend-aware A*


def _astar_bend(
    grid: _Grid,
    starts,
    targets: set,
    lam_bend: float,
    start_axis: int | None = None,
    popularity=None,
    eps: float = 0.0,
):
    """Bend-aware multi-source / multi-target A*. Returns (path start->target, cost) or (None, inf).

    State = (node, axis of the move that entered it); a move along a different axis than the one
    you arrived on pays `lam_bend` (an elbow). `start_axis` says which axis the start nodes already
    run along (a runner: extending it is free of fittings, leaving it sideways is not).

    `popularity(node, nb, axis)` is the Stage-1 lane tie-break (lanes whose perpendicular coords
    are shared by many terminals are preferred, so the first connection lands in the shared
    basin); its reward `eps * pop * step` is bounded, and the heuristic is scaled by
    `(1 - eps * max_pop)` so it stays consistent and the first target popped is optimal.
    """
    tcoords = np.array([grid.coord(t) for t in targets])
    lo, hi = tcoords.min(axis=0).tolist(), tcoords.max(axis=0).tolist()
    max_pop = popularity.max_pop if popularity is not None else 0
    h_scale = max(0.0, 1.0 - eps * max_pop)

    def h(n: tuple) -> float:
        c = grid.coord(n)
        d = 0.0
        for a in range(3):
            if c[a] < lo[a]:
                d += lo[a] - c[a]
            elif c[a] > hi[a]:
                d += c[a] - hi[a]
        return d * h_scale

    sa = -1 if start_axis is None else start_axis
    tick = itertools.count()
    pq: list = []
    best: dict = {}
    came: dict = {}
    for s in starts:
        st = (s, sa)
        if st in best:
            continue
        best[st] = 0.0
        came[st] = None
        heapq.heappush(pq, (h(s), next(tick), 0.0, st))
    while pq:
        _, _, g, st = heapq.heappop(pq)
        if g > best.get(st, _INF) + 1e-12:
            continue
        node, ax = st
        if node in targets:
            path = [node]
            cur = st
            while came[cur] is not None:
                cur = came[cur]
                path.append(cur[0])
            return path[::-1], g
        for nb, a in grid.neighbors(node):
            if not grid.ok(node, nb):
                continue
            step = grid.step(node, nb)
            ng = g + step + (lam_bend if (ax != -1 and ax != a) else 0.0)
            if popularity is not None and eps:
                ng -= eps * popularity(nb, a) * step
            ns = (nb, a)
            if ng < best.get(ns, _INF) - 1e-12:
                best[ns] = ng
                came[ns] = st
                heapq.heappush(pq, (ng + h(nb), next(tick), ng, ns))
    return None, _INF


class _LanePopularity:
    """How many terminals share a move's perpendicular coordinates (Stage 1's `lane_bonus`)."""

    def __init__(self, grid: _Grid, terminals: np.ndarray):
        self._idx = [grid.index(p) for p in terminals]
        self.max_pop = 2 * len(self._idx)
        self._cache: dict = {}

    def __call__(self, node: tuple, axis: int) -> int:
        key = (node, axis)
        v = self._cache.get(key)
        if v is None:
            perp = [p for p in range(3) if p != axis]
            v = sum(1 for t in self._idx for p in perp if t[p] == node[p])
            self._cache[key] = v
        return v


# --------------------------------------------------------------------------- Prim-style growth


@dataclass
class _Item:
    """One thing the trunk must reach: a lone fixture, or a group's runner (with its stubs).

    starts : grid nodes the connection may leave from (the runner line, or the fixture itself)
    axis   : the axis `starts` already run along (runner), else None
    edges  : pipe this item brings with it (runner + stubs), added when it is connected
    taps   : nodes later connections may tee into (the runner — never a stub: fixtures are leaves)
    """

    starts: list
    axis: int | None = None
    edges: set = field(default_factory=set)
    taps: set = field(default_factory=set)


def _grow(
    grid: _Grid, src: tuple, items: list[_Item], lam_bend, popularity, eps, first=None
) -> set:
    """Connect every item to the tree, cheapest-first (Prim): each round, run the bend-aware A*
    from every remaining item to the current tree and commit the cheapest. O(items^2) searches,
    no permutation sweep — so it has no N <= 6 limit. `first` forces which item connects first
    (the first connection sets the shared basin; see `_grow_best`)."""
    edges: set = set()
    taps: set = {src}
    remaining = list(range(len(items)))
    while remaining:
        best = None
        pool = [first] if (first is not None and len(remaining) == len(items)) else remaining
        for i in pool:
            it = items[i]
            path, cost = _astar_bend(
                grid, it.starts, taps, lam_bend, it.axis, popularity, eps
            )
            if path is not None and (best is None or cost < best[1] - 1e-12):
                best = (i, cost, path)
        if best is None:
            raise RuntimeError("no path from a fixture/runner to the tree (blocked?)")
        i, _, path = best
        edges |= _chain_edges(path)
        edges |= items[i].edges
        taps |= set(path) | items[i].taps
        remaining.remove(i)
    return edges


def _grow_best(problem, grid, items, popularity, multistart_max: int = 6) -> GridDraft:
    """Prim growth, multi-started: with few items, also try forcing each item to connect first and
    keep the best by the shared score (cheap insurance against a bad first basin, the same idea
    as Stage 1's order sweep but O(items^3) searches instead of items!)."""
    src = grid.index(problem.source.position)
    lam, eps = problem.params.lambda_fitting, problem.params.eps
    firsts = [None] + (list(range(len(items))) if 1 < len(items) <= multistart_max else [])
    best, best_score = None, _INF
    for f in firsts:
        draft = GridDraft(_grow(grid, src, items, lam, popularity, eps, first=f), grid.axes)
        sc = draft.score(problem)
        if sc < best_score - 1e-9:
            best, best_score = draft, sc
    return best


# --------------------------------------------------------------------------- grouping


@dataclass
class FixtureGroup:
    """Fixtures fed from one straight runner. `axis` is the run axis (0=x, 1=y), `wall` the
    runner's coordinate on the other horizontal axis, `z` its elevation (one of `candidates`)."""

    sinks: list[int]
    axis: int | None = None
    wall: float | None = None
    candidates: list[float] = field(default_factory=list)
    z: float | None = None

    @property
    def is_runner(self) -> bool:
        return self.axis is not None and len(self.sinks) >= 2


def _storeys(zs: np.ndarray, gap: float) -> list[list[int]]:
    """Split sinks into storeys wherever sorted tap heights jump by more than `gap`."""
    order = list(np.argsort(zs, kind="stable"))
    out, cur = [], [int(order[0])]
    for a, b in itertools.pairwise(order):
        if zs[b] - zs[a] > gap:
            out.append(cur)
            cur = []
        cur.append(int(b))
    out.append(cur)
    return out


def _runner_geometry(grid: _Grid, pos: np.ndarray, g: FixtureGroup, z: float):
    """(runner nodes, runner edges, stub edges) for group `g` at elevation z, or None if any of
    it is blocked. The runner spans the group's fixtures along `g.axis`; each stub is vertical."""
    other = 1 - g.axis
    j_w = grid.axis_index(other, g.wall)
    k_z = grid.axis_index(2, z)
    i_along = [grid.axis_index(g.axis, pos[s][g.axis]) for s in g.sinks]
    fixed = [0, 0, k_z]
    fixed[other] = j_w
    runner = grid.line(tuple(fixed), g.axis, min(i_along), max(i_along))
    for a, b in itertools.pairwise(runner):
        if not grid.ok(a, b):
            return None
    stubs: set = set()
    for s, i in zip(g.sinks, i_along):
        base = [0, 0, k_z]
        base[g.axis], base[other] = i, j_w
        k_s = grid.axis_index(2, pos[s][2])
        col = grid.line(tuple(base), 2, k_z, k_s)
        for a, b in itertools.pairwise(col):
            if not grid.ok(a, b):
                return None
        stubs |= _chain_edges(col)
    return runner, _chain_edges(runner), stubs


def _split_line(grid: _Grid, pos: np.ndarray, axis: int, wall: float, members: list[int]):
    """Order a wall line's fixtures along it and cut it wherever NO tap height gives a clear
    straight run between two neighbours (a party wall between units). Yields groups with their
    valid runner elevations; pieces with no valid elevation dissolve into lone fixtures."""
    members = sorted(members, key=lambda s: pos[s][axis])
    zs = sorted({float(pos[s][2]) for s in members})
    chunks, cur = [], [members[0]]
    for a, b in itertools.pairwise(members):
        pair = FixtureGroup([a, b], axis, wall)
        if any(_runner_geometry(grid, pos, pair, z) is not None for z in zs):
            cur.append(b)
        else:
            chunks.append(cur)
            cur = [b]
    chunks.append(cur)
    out = []
    for ch in chunks:
        g = FixtureGroup(ch, axis, wall)
        cand = sorted({float(pos[s][2]) for s in ch})
        g.candidates = [z for z in cand if _runner_geometry(grid, pos, g, z) is not None]
        if len(ch) >= 2 and g.candidates:
            out.append(g)
        else:
            out += [FixtureGroup([s]) for s in ch]
    return out


def plan_groups(problem: RoutingProblem, storey_gap: float = 1.0) -> list[FixtureGroup]:
    """The default grouping: storeys by z gap, then greedily the wall line (shared x or y within a
    storey) holding the most fixtures, split at blocking walls; leftovers stay lone fixtures."""
    grid = _Grid(problem)
    pos = np.array([s.position for s in problem.sinks])
    groups: list[FixtureGroup] = []
    for storey in _storeys(pos[:, 2], storey_gap):
        remaining = set(storey)
        while True:
            best = None
            for axis in (0, 1):
                other = 1 - axis
                buckets: dict = defaultdict(list)
                for s in sorted(remaining):
                    buckets[round(float(pos[s][other]), 6)].append(s)
                for w, mem in sorted(buckets.items()):
                    if len(mem) >= 2 and (best is None or len(mem) > len(best[2])):
                        best = (axis, w, mem)
            if best is None:
                break
            groups += _split_line(grid, pos, *best)
            remaining -= set(best[2])
        groups += [FixtureGroup([s]) for s in sorted(remaining)]
    for g in groups:
        if g.is_runner:
            g.z = _median_candidate(g, pos)
    return groups


def _median_candidate(g: FixtureGroup, pos: np.ndarray) -> float:
    """The candidate elevation minimising total stub length (the median tap height, if valid)."""
    return min(
        g.candidates, key=lambda z: (sum(abs(pos[s][2] - z) for s in g.sinks), z)
    )


# --------------------------------------------------------------------------- solvers


def _problem(source, sinks, obstacles, allowed, eps, lambda_fitting, lambda_vertical):
    return RoutingProblem(
        source=source,
        sinks=list(sinks),
        obstacles=tuple(obstacles),
        allowed=allowed,
        params=RoutingParams(
            eps=eps, lambda_fitting=lambda_fitting, lambda_vertical=lambda_vertical
        ),
    )


def _finish(problem: RoutingProblem, draft: GridDraft, relax: bool) -> RouteTree:
    if relax:
        draft = stage_relax_corridors(problem, draft)
    return draft.to_tree(problem)


def solve_bend_aware(
    source: Node,
    sinks: list[Node],
    *,
    obstacles: tuple = (),
    allowed: tuple | None = None,
    eps: float = 1e-3,
    lambda_fitting: float = 0.3,
    lambda_vertical: float = 0.3,
    relax: bool = True,
) -> RouteTree:
    """Alternative B: every fixture is its own item, the tree grows Prim-style with the
    bend-aware A* (elbows cost `lambda_fitting` *inside* the search), then Stage 2 if `relax`."""
    problem = _problem(source, sinks, obstacles, allowed, eps, lambda_fitting, lambda_vertical)
    grid = _Grid(problem)
    pop = _LanePopularity(grid, problem.terminals)
    items = [_Item(starts=[grid.index(s.position)]) for s in problem.sinks]
    return _finish(problem, _grow_best(problem, grid, items, pop), relax)


def _hier_draft(problem, grid, pos, groups, pop) -> GridDraft:
    items = []
    for g in groups:
        if g.is_runner:
            runner, r_edges, stubs = _runner_geometry(grid, pos, g, g.z)
            items.append(_Item(runner, g.axis, r_edges | stubs, set(runner)))
        else:
            items.append(_Item([grid.index(pos[g.sinks[0]])]))
    return _grow_best(problem, grid, items, pop)


def solve_hierarchical(
    source: Node,
    sinks: list[Node],
    *,
    obstacles: tuple = (),
    allowed: tuple | None = None,
    eps: float = 1e-3,
    lambda_fitting: float = 0.3,
    lambda_vertical: float = 0.3,
    storey_gap: float = 1.0,
    groups: list[list[int]] | None = None,
    descent_passes: int = 3,
    relax: bool = True,
) -> RouteTree:
    """Alternative C: main -> one straight runner per wall line -> vertical stubs (see module doc).

    groups      : optional explicit grouping (lists of sink indices, e.g. from IfcSpace); each
                  list must be collinear along x or y to become a runner, else its fixtures are
                  routed individually. Default: `plan_groups` (storey gap + shared wall line).
    storey_gap  : a jump in tap height larger than this (m) starts a new storey.
    descent_passes : coordinate-descent sweeps over the runner elevations (score-driven).
    """
    problem = _problem(source, sinks, obstacles, allowed, eps, lambda_fitting, lambda_vertical)
    grid = _Grid(problem)
    pos = np.array([s.position for s in problem.sinks])
    if groups is None:
        plan = plan_groups(problem, storey_gap)
    else:
        plan = []
        for mem in groups:
            fitted = None
            for axis in (0, 1):
                if len({round(float(pos[s][1 - axis]), 6) for s in mem}) == 1:
                    cand = _split_line(grid, pos, axis, float(pos[mem[0]][1 - axis]), list(mem))
                    fitted = cand
                    break
            plan += fitted if fitted is not None else [FixtureGroup([s]) for s in mem]
        for g in plan:
            if g.is_runner:
                g.z = _median_candidate(g, pos)
    pop = _LanePopularity(grid, problem.terminals)

    best = _hier_draft(problem, grid, pos, plan, pop)
    best_score = best.score(problem)
    for _ in range(descent_passes):
        improved = False
        for g in plan:
            if not g.is_runner or len(g.candidates) < 2:
                continue
            keep = g.z
            for z in g.candidates:
                if math.isclose(z, keep):
                    continue
                g.z = z
                cand = _hier_draft(problem, grid, pos, plan, pop)
                sc = cand.score(problem)
                if sc < best_score - 1e-9:
                    best, best_score, keep, improved = cand, sc, z, True
            g.z = keep
        if not improved:
            break
    return _finish(problem, best, relax)

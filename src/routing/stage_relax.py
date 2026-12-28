"""Stage 2 — corridor relaxation (a grid heuristic; geometric, no re-draft).

`stage_relax_corridors(problem, draft) -> GridDraft` *relaxes* Stage 1's draft: where the draft
threaded a wider-than-a-pipe opening with a lateral jog (a riser stepping x=0.6 -> 1.4 between slabs,
or a runner stepping between wall-slot lanes), those parallel branches are one physical run split
across grid lanes. We merge them by REPARAMETRIZING the draft — remap the stray lane's grid column
onto a single kept lane (a pure coordinate edit on the SAME grid), rebuild, and keep it only if it
stays collision-free AND scores better under `length + lambda_fitting*fittings +
lambda_vertical*horizontal_tap`. Because it never re-runs A* and never alters the grid, it cannot
regress Stage 1's obstacle draft.

The objective is piecewise-linear in the shared coordinates, so its minimum is always at a
breakpoint (a box face or a terminal coord) — hence we enumerate candidate lanes and pick the
cheapest by score, no continuous solve. JAX stays parked for genuinely nonlinear future work.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .draft import GridDraft
from .grid import _grid_coord
from .problem import RoutingProblem

# Order in which corridor runs are considered for merging: z (vertical risers) first, then x, then
# y (horizontal runners). Vertical risers are the common, high-value merge (a plumb stack), so we
# collapse those before horizontal runs; the fixed order also makes the merge output deterministic.
_MERGE_RUN_AXIS_ORDER = (2, 0, 1)


def _corridor_lanes(
    edge_set: set, axes: list[np.ndarray], obstacles: tuple
) -> list[tuple]:
    """Find corridors where the draft used >1 parallel lane through the SAME opening (a jog).

    A grid edge runs along one `run_axis`; it "threads" an obstacle when its run overlaps the box's
    extent along that axis while its perpendicular coords sit within the box's perpendicular
    footprint (a run along a box face counts — that IS the escape lane through an opening). Two such
    runs that share one perpendicular coordinate and differ in the other are parallel lanes of one
    corridor (the opening is wider than a pipe, e.g. the riser through a slab, or a runner through a
    wall slot). Returns `(run_axis, merge_axis, other_axis, other_val, lanes)` per corridor with >1
    lane — `lanes` the sorted distinct coordinates along `merge_axis` to collapse onto one.

    Axis-generic: `run_axis` z gives the vertical riser; `run_axis` x/y gives horizontal runners.
    Run axes are visited in the fixed priority `_MERGE_RUN_AXIS_ORDER` (z, then x, then y), so
    vertical risers are merged before horizontal runs and the output is deterministic.

    A run only counts as *threading* a box when it travels along that box's THIN axis — the direction
    the opening pierces it (z for a floor slab, x/y for a wall). This is what separates a riser going
    *through* a slab from a runner merely gliding *along* the slab's top face: the latter shares the
    slab's wide axis, not its thin one, so it is not a corridor lane (else two floors' runners, each
    grazing a slab face, would be falsely grouped and collapsed to one height)."""
    columns: dict = defaultdict(set)  # run_axis -> {(perp0_val, perp1_val)} of threading runs
    for a, b in edge_set:
        ca, cb = _grid_coord(a, axes), _grid_coord(b, axes)
        d = np.abs(cb - ca)
        run_axis = int(np.argmax(d))
        if d[run_axis] < 1e-9:
            continue
        perp = [p for p in range(3) if p != run_axis]
        lo_r, hi_r = min(ca[run_axis], cb[run_axis]), max(ca[run_axis], cb[run_axis])
        for ob in obstacles:
            if run_axis != int(np.argmin(ob.hi - ob.lo)):
                continue  # run parallel to a face, not through the opening's thin axis
            crosses = hi_r > ob.lo[run_axis] + 1e-9 and lo_r < ob.hi[run_axis] - 1e-9
            in_perp = all(
                ob.lo[p] - 1e-9 <= ca[p] <= ob.hi[p] + 1e-9 for p in perp
            )
            if crosses and in_perp:
                columns[run_axis].add((ca[perp[0]], ca[perp[1]]))
                break

    corridors: list[tuple] = []
    for run_axis in _MERGE_RUN_AXIS_ORDER:  # z first, then x, then y
        cols = list(columns.get(run_axis, ()))
        if not cols:
            continue
        perp = [p for p in range(3) if p != run_axis]
        for mi, merge_axis in enumerate(perp):
            other_axis = perp[1 - mi]
            groups: dict = defaultdict(set)  # other_val -> {merge_val}
            for col in cols:
                groups[round(float(col[1 - mi]), 9)].add(float(col[mi]))
            for other_val, lane_set in sorted(groups.items()):
                if len(lane_set) > 1:
                    corridors.append(
                        (run_axis, merge_axis, other_axis, other_val, sorted(lane_set))
                    )
    return corridors


def _remap_lane_column(
    edge_set: set,
    merge_axis: int,
    other_axis: int,
    j_other: int,
    remap: dict,
) -> set | None:
    """Reparametrize the draft: move every grid node sitting in a stray lane column onto the kept
    lane. A node is in the column when its `other_axis` index is `j_other` and its `merge_axis`
    index is a key of `remap` (stray-lane -> kept-lane index). Edges that collapse to a self-loop
    (the lateral jog between lanes) are dropped. Returns the new edge set, or None if unchanged.

    This is the whole geometric merge: no A*, no grid change — just a coordinate remap on the SAME
    Hanan grid, so the result still indexes into the original `axes`."""

    def fix(node: tuple) -> tuple:
        if node[other_axis] == j_other and node[merge_axis] in remap:
            n = list(node)
            n[merge_axis] = remap[node[merge_axis]]
            return tuple(n)
        return node

    new_set: set = set()
    changed = False
    for a, b in edge_set:
        na, nb = fix(a), fix(b)
        if (na, nb) != (a, b):
            changed = True
        if na == nb:
            continue  # the jog between two lanes collapses to nothing
        new_set.add(tuple(sorted((na, nb))))
    return new_set if changed else None


def stage_relax_corridors(problem: RoutingProblem, draft: GridDraft) -> GridDraft:
    """Stage 2: collapse each jogged corridor onto one lane by reparametrizing the draft in place.

    For every corridor `_corridor_lanes` finds (parallel co-planar branches threading one opening),
    try keeping each lane and remapping the others onto it (`_remap_lane_column`). Accept a candidate
    only if it stays collision-free and lowers `draft.score` (length + fitting + vertical-tap).
    Re-detect on the merged draft and repeat, so multiple corridors — a plumb riser, then a straight
    runner — all resolve, in the `_MERGE_RUN_AXIS_ORDER` (z, x, y) priority. The grid is never
    altered, so the returned draft still indexes into the SAME `axes`."""
    axes = draft.axes
    obstacles = tuple(problem.obstacles)
    best = draft
    best_score = best.score(problem)
    improved = True
    while improved:
        improved = False
        for _run_axis, merge_axis, other_axis, other_val, lanes in _corridor_lanes(
            best.edge_set, axes, obstacles
        ):
            j_other = int(np.argmin(np.abs(axes[other_axis] - other_val)))
            lane_idx = {
                round(v, 9): int(np.argmin(np.abs(axes[merge_axis] - v))) for v in lanes
            }
            for keep in lanes:
                i_keep = lane_idx[round(keep, 9)]
                remap = {
                    lane_idx[round(v, 9)]: i_keep
                    for v in lanes
                    if abs(v - keep) > 1e-9
                }
                cand_set = _remap_lane_column(
                    best.edge_set, merge_axis, other_axis, j_other, remap
                )
                if cand_set is None:
                    continue
                cand = GridDraft(cand_set, axes)
                if not cand.clears(problem):
                    continue  # the merge would leave the corridor / hit a keep-out; reject
                score = cand.score(problem)
                if score < best_score - 1e-9:
                    best, best_score = cand, score
                    improved = True
            if improved:
                break  # re-detect corridors on the merged draft
    return best

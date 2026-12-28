"""Tests for the hierarchical (main -> runner -> stub) and bend-aware solvers in
`src/routing/hierarchical.py`, on the same /tests cases as `test_routing.py`.

What we pin down:
  - both solvers: free-space cases within 5% of the bbox lower bound; obstacle cases collision-free;
  - hierarchical never scores worse than the shipped `solve_steiner` (same objective);
  - the straightness it exists for: a plumb riser through every slab (cases 14-16), one straight
    runner height per storey, and one straight corridor main (case 18);
  - case 14 lands on 16.85 m, the layout a coordinate-tied JAX prototype found.

Runs two ways:
    pytest tests/test_hierarchical.py
    python tests/test_hierarchical.py      # prints a steiner vs hierarchical table, then asserts
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from routing import Node, _tree_lower_bound, solve_steiner  # noqa: E402
from routing.hierarchical import plan_groups, solve_bend_aware, solve_hierarchical  # noqa: E402
from routing.metrics import tree_metrics  # noqa: E402
from routing.problem import RoutingProblem  # noqa: E402
from test_routing import (  # noqa: E402
    CORR_HALF,
    FLOOR1,
    FLOOR2,
    FLOOR3,
    OBSTACLE_CASES,
    SLAB,
    SLAB_CASES,
    TREE_CASES,
    TREE_TOL,
)

SOLVERS = {"hierarchical": solve_hierarchical, "bend_aware": solve_bend_aware}
_CASE = {t.split(".")[0]: (s, tuple(o)) for t, s, o in OBSTACLE_CASES + SLAB_CASES}


def _solve(fn, sinks_xyz, obstacles=()):
    return fn(Node([0, 0, 0], "source"), [Node(p, "sink") for p in sinks_xyz], obstacles=obstacles)


def _segments(tree):
    for e in tree.edges:
        for seg in e.segments:
            if seg.length > 1e-9:
                yield seg.start.position, seg.end.position


def _riser_columns(tree, slab_tops):
    """(x, y) of every vertical segment that passes through a slab — one entry = a plumb riser."""
    cols = set()
    for a, b in _segments(tree):
        if abs(a[0] - b[0]) < 1e-9 and abs(a[1] - b[1]) < 1e-9:
            lo, hi = min(a[2], b[2]), max(a[2], b[2])
            if any(lo < top - SLAB + 1e-9 and hi > top - 1e-9 for top in slab_tops):
                cols.add((round(a[0], 6), round(a[1], 6)))
    return cols


def _storey_runner_heights(tree, lo, hi):
    """Elevations of horizontal pipe strictly inside one storey's band (z in (lo, hi))."""
    return {
        round(a[2], 6)
        for a, b in _segments(tree)
        if abs(a[2] - b[2]) < 1e-9 and lo < a[2] < hi
    }


def test_free_space_within_bound():
    for name, fn in SOLVERS.items():
        for title, sinks_xyz, _aa in TREE_CASES:
            tree = _solve(fn, sinks_xyz)
            lb = _tree_lower_bound(tree.source, tree.sinks)
            assert tree.total_length <= lb * (1 + TREE_TOL) + 1e-6, (name, title, tree.total_length)


def test_obstacle_cases_collision_free():
    for name, fn in SOLVERS.items():
        for title, sinks_xyz, obstacles in OBSTACLE_CASES + SLAB_CASES:
            m = tree_metrics(_solve(fn, sinks_xyz, tuple(obstacles)), tuple(obstacles))
            assert m["collision_free"], (name, title)


def test_hierarchical_never_worse_than_steiner():
    for title, sinks_xyz, obstacles in OBSTACLE_CASES + SLAB_CASES:
        obstacles = tuple(obstacles)
        h = tree_metrics(_solve(solve_hierarchical, sinks_xyz, obstacles), obstacles)
        s = tree_metrics(_solve(solve_steiner, sinks_xyz, obstacles), obstacles)
        assert h["score"] <= s["score"] + 1e-9, (title, h["score"], s["score"])
        assert h["length_m"] <= s["length_m"] + 1e-9, (title, h["length_m"], s["length_m"])


def test_case14_straight_runners_and_shorter():
    sinks, obstacles = _CASE["14"]
    tree = _solve(solve_hierarchical, sinks, obstacles)
    assert abs(tree.total_length - 16.85) < 1e-6  # = the coordinate-tied optimum
    assert len(_riser_columns(tree, [FLOOR1, FLOOR2])) == 1  # plumb riser
    assert len(_storey_runner_heights(tree, FLOOR1, FLOOR2 - SLAB)) == 1  # one runner, floor 1
    assert len(_storey_runner_heights(tree, FLOOR2, FLOOR2 + 3.0)) == 1  # one runner, floor 2


def test_cases15_16_plumb_riser_one_runner_per_storey():
    for case, tops in (("15", [FLOOR1, FLOOR2, FLOOR3]), ("16", [FLOOR1, FLOOR2])):
        sinks, obstacles = _CASE[case]
        tree = _solve(solve_hierarchical, sinks, obstacles)
        assert len(_riser_columns(tree, tops)) == 1, case
        for lo in tops:
            assert len(_storey_runner_heights(tree, lo, lo + 3.0 - SLAB)) == 1, (case, lo)


def test_case18_straight_corridor_main():
    """Every x-running pipe inside the corridor sits on ONE line (same y and z): a straight main."""
    sinks, obstacles = _CASE["18"]
    tree = _solve(solve_hierarchical, sinks, obstacles)
    lines = {
        (round(a[1], 6), round(a[2], 6))
        for a, b in _segments(tree)
        if abs(a[1] - b[1]) < 1e-9 and abs(a[2] - b[2]) < 1e-9 and abs(a[1]) < CORR_HALF
    }
    assert len(lines) == 1, lines
    # ...and the snaking measure improves on the shipped pipeline.
    h = tree_metrics(tree, obstacles)
    s = tree_metrics(_solve(solve_steiner, sinks, obstacles), obstacles)
    assert h["turns_max"] < s["turns_max"]


def test_grouping_case18():
    """Four units -> four wall runners (party walls split each wet-wall line in two)."""
    sinks, obstacles = _CASE["18"]
    problem = RoutingProblem(
        source=Node([0, 0, 0], "source"),
        sinks=[Node(p, "sink") for p in sinks],
        obstacles=obstacles,
    )
    groups = plan_groups(problem)
    assert sorted(len(g.sinks) for g in groups if g.is_runner) == [3, 3, 3, 3]


if __name__ == "__main__":
    hdr = f"{'case':<6}{'method':<14}{'length':>9}{'elbows':>8}{'tees':>6}{'score':>9}{'turns max':>11}"
    print(hdr)
    for title, sinks_xyz, obstacles in OBSTACLE_CASES + SLAB_CASES:
        obstacles = tuple(obstacles)
        for name, fn in (("steiner", solve_steiner), ("hierarchical", solve_hierarchical)):
            m = tree_metrics(_solve(fn, sinks_xyz, obstacles), obstacles)
            print(
                f"{title.split('.')[0]:<6}{name:<14}{m['length_m']:>9.2f}{m['elbows']:>8}"
                f"{m['tees']:>6}{m['score']:>9.2f}{m['turns_max']:>11}"
            )
    import pytest

    sys.exit(pytest.main([__file__, "-q"]))

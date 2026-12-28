"""Pipe sizing hydraulics checks — the worked examples that used to live in `sizing.py`'s __main__.

Each case sizes a routed tree and asserts the hydraulics invariants:
  - flow conservation at the source (sum of outgoing edges == every sink's design flow)
  - velocity never exceeds v_max (the hard cap)
  - diameters monotonic non-increasing away from the source
  - every segment ends up sized

Runs two ways:
    pytest tests/test_sizing.py          # assertions only
    python tests/test_sizing.py          # prints the full per-case report, then asserts
"""

from __future__ import annotations

import sys
from pathlib import Path

# The src/ modules import each other by bare name (`from routing import ...`), so put src/ on the
# path rather than treating it as a package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from routing import Node, solve_steiner  # noqa: E402
from sizing import _root_tree, describe_sizing, size_tree  # noqa: E402

FLOW_PER_TERMINAL_LPS = 0.5  # L/s per terminal -- the explicit knob; sweep this
V_MIN, V_MAX = 1.0, 2.0  # m/s design band, v_max is the hard cap
FLOW_M3S = FLOW_PER_TERMINAL_LPS / 1000.0

TREE_CASES = [
    ("5. 2 sinks, mirror split", [[10, 10, 2], [-10, 10, 2]], True),
    ("6. 2 sinks along the same path", [[10, 10, 2], [10, 11, 2]], True),
    ("7. 3 sinks, one per corner (star)", [[10, 0, 0], [0, 10, 0], [-10, 0, 0]], True),
    ("8. 3 sinks, common riser", [[10, 0, 3], [0, 10, 3], [-10, 0, 3]], True),
    ("9. 3 sinks, two along the way", [[10, 0, 1], [11, 0, 1], [-10, 0, 1]], True),
    ("10. 3 sinks, all along the way", [[10, 0, 1], [11, 0, 1], [12, 0, 1]], True),
]


def _check_case(sinks_xyz, axis_aligned, verbose=False):
    source = Node([0, 0, 0], "source")
    sinks = [Node(xyz, "sink") for xyz in sinks_xyz]
    tree = solve_steiner(source, sinks, axis_aligned=axis_aligned)
    report = size_tree(tree, flow_per_terminal=FLOW_M3S, v_min=V_MIN, v_max=V_MAX)

    if verbose:
        print(describe_sizing(report))

    children, _order = _root_tree(tree)
    ridx = {id(route): i for i, route in enumerate(tree.edges)}
    by_ridx = {e.route_index: e for e in report.edges}
    # diameter of the edge feeding each child node (source has no feeder)
    dia_into = {
        id(child): by_ridx[ridx[id(route)]].diameter
        for kids in children.values()
        for child, route in kids
    }

    checks = []
    # (1) conservation: the source's outgoing edges together carry every terminal's flow.
    src_flow = sum(
        by_ridx[ridx[id(route)]].flow_rate for _child, route in children[id(source)]
    )
    checks.append(
        ("flow conservation at source", abs(src_flow - len(sinks) * FLOW_M3S) < 1e-12)
    )
    # (2) velocity never exceeds the hard cap.
    checks.append(
        ("velocity <= v_max", all(e.velocity <= V_MAX + 1e-9 for e in report.edges))
    )
    # (3) diameters monotonic non-increasing away from the source: each child's feeder is no
    #     wider than its parent's feeder (parents that are the source have no feeder to compare).
    mono = all(
        dia_into[id(child)] <= dia_into[parent_id] + 1e-9
        for parent_id, kids in children.items()
        if parent_id in dia_into
        for child, _route in kids
    )
    checks.append(("diameters monotonic non-increasing", mono))
    # (4) every segment got sized.
    checks.append(
        (
            "all segments sized",
            all(
                s.diameter is not None and s.flow_rate is not None
                for e in tree.edges
                for s in e.segments
            ),
        )
    )

    if verbose:
        for name, ok in checks:
            print(f"  [{'OK' if ok else '??'}] {name}")

    for name, ok in checks:
        assert ok, name


def test_tree_cases():
    for _title, sinks_xyz, axis_aligned in TREE_CASES:
        _check_case(sinks_xyz, axis_aligned)


if __name__ == "__main__":
    for title, sinks_xyz, axis_aligned in TREE_CASES:
        print(f"\n### {title}")
        _check_case(sinks_xyz, axis_aligned, verbose=True)

    print("\nALL OK")

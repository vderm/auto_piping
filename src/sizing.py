"""Pipe sizing — the hydraulics pass that turns a bare routed centerline into sized pipe.

`routing` lays out *where* the pipe goes (a `RouteTree`: one source, N sinks, a shared trunk
that taps sinks in sequence). This module decides *how big* each run is. The two concerns are
deliberately split: routing is pure geometry, sizing is pure hydraulics, and `Segment` already
reserves the fields we fill here (`flow_rate`, `velocity`, `diameter`, `mass_flow_rate`).

    There is NO flow data on the fixtures, so flow is an *assumption*, not a lookup:
    every sink/terminal is given the same design flow (`flow_per_terminal`, an explicit knob so
    it can be swept), and flow accumulates down the tree toward the source. A trunk that feeds
    three terminals carries 3x a terminal's flow; the last branch carries 1x.

Sizing rule: size on **velocity**, not pressure drop. In the 1-2 m/s range pipe flow is
turbulent and the pressure-drop calc is a pain we skip for now. The design velocity
target is a *band* — keep flow between `v_min` (1 m/s) and `v_max` (2 m/s), with `v_max` the hard
cap. For each run:

    A_min  = Q / v_max                    # smallest cross-section still under the velocity cap
    d_min  = sqrt(4 A_min / pi)           # exact bore at the cap
    d_nom  = smallest nominal DN >= d_min # round UP -> actual velocity <= v_max

Rounding *up* to the cap gives the smallest allowable pipe, so the actual velocity sits as high
as the band allows (near v_max) — never over it. A run only falls *below* v_min when the flow is
so small the smallest stocked pipe already runs slow; those are flagged `below_band` (they can't
be sized down further). Because downstream flow only decreases toward the leaves, diameters are
monotonic non-increasing along the tree — an invariant the self-checks assert.

Simplification worth remembering: we treat the DN *number* as the inner bore (DN25 -> 25 mm
inner). For real schedules the inner bore depends on wall thickness/schedule; swap `NOMINAL_DN`
for a proper (DN -> inner bore) table when that matters.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

from routing import Node, RouteTree

# Standard metric nominal diameters, inner bore in metres (DN15..DN600). See the module-docstring
# caveat: DN number == inner bore here (a sizing-PoC simplification).
# Source: <https://blog.enerpac.com/wp-content/uploads/2020/10/dn-nominal-pipe-size-chart-metric-mm.pdf>
NOMINAL_DN_MM = [
    15,
    20,
    25,
    32,
    40,
    50,
    65,
    80,
    100,
    125,
    150,
    200,
    250,
    300,
    350,
    400,
    450,
    500,
    600,
]
NOMINAL_DN = [d / 1000.0 for d in NOMINAL_DN_MM]  # metres

WATER_DENSITY = 1000.0  # kg/m^3, incompressible


@dataclass
class EdgeSizing:
    """One sized edge of the tree: what it feeds, how much it carries, how big it ends up."""

    route_index: int  # index into RouteTree.edges
    n_terminals: int  # sinks fed through this edge (downstream)
    flow_rate: float  # m^3/s carried by this edge
    diameter: float  # m, chosen nominal inner bore
    velocity: float  # m/s, actual at the chosen diameter
    length: float  # m
    oversized: bool  # flow exceeds the largest nominal size (clamped to it)
    below_band: bool  # velocity < v_min even at the smallest pipe (runs slow)


@dataclass
class SizingReport:
    """Result of a sizing pass: per-edge detail plus a length-by-diameter takeoff (schedule)."""

    flow_per_terminal: float  # m^3/s, the assumption used
    v_min: float  # m/s, band floor
    v_max: float  # m/s, band ceiling (hard cap)
    edges: list[EdgeSizing] = field(default_factory=list)
    schedule: dict[float, float] = field(
        default_factory=dict
    )  # diameter(m) -> total length(m)

    @property
    def total_length(self) -> float:
        return sum(self.schedule.values())

    @property
    def any_oversized(self) -> bool:
        return any(e.oversized for e in self.edges)

    @property
    def any_below_band(self) -> bool:
        return any(e.below_band for e in self.edges)


def _pick_nominal(d_needed: float, table: list[float]) -> tuple[float, bool]:
    """Smallest nominal diameter >= d_needed. Returns (diameter, oversized?). Clamps to the
    largest size (flagged) rather than inventing a bore the table doesn't have."""
    for d in table:
        if d >= d_needed - 1e-12:
            return d, False
    return table[-1], True


def _root_tree(tree: RouteTree):
    """Orient the junction tree away from the source. Junctions are keyed by Node *identity*
    (the same tee/leaf object is reused across the edges that touch it — see routing._edges_to_tree),
    so `id(node)` is the join key. Returns (children, bfs_order): children[id(parent)] is a list of
    (child_node, route) and bfs_order lists nodes source-first (its reverse is a valid post-order)."""
    adj: dict[int, list] = defaultdict(list)
    for route in tree.edges:
        a, b = route.source, route.sink
        adj[id(a)].append((b, route))
        adj[id(b)].append((a, route))

    children: dict[int, list] = defaultdict(list)
    visited = {id(tree.source)}
    order: list[Node] = []
    queue = deque([tree.source])
    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbour, route in adj[id(node)]:
            if id(neighbour) not in visited:
                visited.add(id(neighbour))
                children[id(node)].append((neighbour, route))
                queue.append(neighbour)
    return children, order


def _downstream_terminal_counts(children, order) -> dict[int, int]:
    """For each junction, how many sink-terminals sit in its subtree (itself included if it is a
    sink — a pass-through sink taps the trunk yet still counts as one terminal)."""
    counts: dict[int, int] = {}
    for node in reversed(order):  # post-order: children scored before parents
        total = 1 if node.kind == "sink" else 0
        for child, _route in children[id(node)]:
            total += counts[id(child)]
        counts[id(node)] = total
    return counts


def size_tree(
    tree: RouteTree,
    *,
    flow_per_terminal: float,
    v_min: float = 1.0,
    v_max: float = 2.0,
    density: float = WATER_DENSITY,
    nominal: list[float] = NOMINAL_DN,
) -> SizingReport:
    """Assign flow, diameter and velocity to every segment of a routed tree, in place.

    `flow_per_terminal` is the design flow (m^3/s) given to each sink — the load-bearing
    assumption, deliberately explicit so it can be swept (no real flow data is available). Sizing
    targets the velocity band [`v_min`, `v_max`] (m/s), rounding up to the smallest nominal DN
    that keeps velocity under the `v_max` cap. Returns a `SizingReport` with per-edge detail and a
    length-by-diameter schedule; the tree's `Segment`s are mutated with the result.
    """
    children, order = _root_tree(tree)
    counts = _downstream_terminal_counts(children, order)

    reached = counts[id(tree.source)]
    if reached != len(tree.sinks):
        raise ValueError(
            f"tree is disconnected: source reaches {reached} of {len(tree.sinks)} sinks"
        )

    report = SizingReport(flow_per_terminal=flow_per_terminal, v_min=v_min, v_max=v_max)
    schedule: dict[float, float] = defaultdict(float)
    # Route has numpy-array fields, so `==`/`.index()` are ambiguous — key routes by identity.
    route_index = {id(route): i for i, route in enumerate(tree.edges)}

    # Walk every edge as (parent -> child); the edge carries its child-subtree's terminals.
    for kids in children.values():
        for child, route in kids:
            n_terminals = counts[id(child)]
            flow = n_terminals * flow_per_terminal  # m^3/s
            area_min = flow / v_max if v_max > 0 else float("inf")
            d_min = math.sqrt(4.0 * area_min / math.pi)
            diameter, oversized = _pick_nominal(d_min, nominal)
            area = math.pi * diameter * diameter / 4.0
            velocity = flow / area  # actual; <= v_max unless oversized
            below_band = velocity < v_min - 1e-9
            mass_flow = flow * density

            for seg in route.segments:
                seg.flow_rate = flow
                seg.diameter = diameter
                seg.velocity = velocity
                seg.mass_flow_rate = mass_flow

            length = route.total_length
            schedule[diameter] += length
            report.edges.append(
                EdgeSizing(
                    route_index=route_index[id(route)],
                    n_terminals=n_terminals,
                    flow_rate=flow,
                    diameter=diameter,
                    velocity=velocity,
                    length=length,
                    oversized=oversized,
                    below_band=below_band,
                )
            )

    report.schedule = dict(sorted(schedule.items()))
    return report


def describe_sizing(report: SizingReport) -> str:
    """Human-readable schedule: the length-by-diameter takeoff plus a per-edge breakdown."""
    lps = report.flow_per_terminal * 1000.0
    lines = [
        f"  sizing @ v in [{report.v_min:g}, {report.v_max:g}] m/s, "
        + f"flow/terminal={lps:g} L/s ({report.flow_per_terminal:g} m^3/s)"
    ]
    lines.append("  schedule (length by diameter):")
    for diameter, length in report.schedule.items():
        lines.append(f"    DN{round(diameter * 1000):<4d} : {length:8.3f} m")
    lines.append(f"    {'total':<7}: {report.total_length:8.3f} m")
    lines.append("  edges (terminals fed -> flow -> size @ velocity):")
    for e in sorted(report.edges, key=lambda x: -x.diameter):
        flag = ""
        if e.oversized:
            flag = "  <-- OVERSIZED (above largest DN)"
        elif e.below_band:
            flag = "  <-- below band (runs slow)"
        lines.append(
            f"    {e.n_terminals:2d} term  {e.flow_rate * 1000:6.2f} L/s  "
            f"DN{round(e.diameter * 1000):<4d} @ {e.velocity:.2f} m/s  "
            f"{e.length:6.2f} m{flag}"
        )
    return "\n".join(lines)

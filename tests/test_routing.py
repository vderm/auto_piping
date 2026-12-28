"""Gridworld routing cases — the worked examples that used to live in `routing.py`'s __main__.

Each case asserts the solve lands where we expect:
  - single sink   -> `solve_route`, length within 1 cm of the Manhattan / straight reference.
  - many sinks    -> `solve_steiner`, total length within 5% of the bounding-box lower bound
                     (close-to-min, not the exact Steiner optimum — see routing-design-philosophy).
  - obstacle case -> `solve_steiner` with keep-out boxes, verified collision-free with the same
                     closed-form slab test the solver routed against.

Runs two ways:
    pytest tests/test_routing.py          # assertions only
    python tests/test_routing.py          # prints the full per-case report, then asserts
"""

from __future__ import annotations

import sys
from pathlib import Path

# The src/ modules import each other by bare name (`from routing import ...`), so put src/ on the
# path rather than treating it as a package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from routing import (  # noqa: E402
    Box,
    Node,
    _expected_single,
    _route_clears,
    _tree_lower_bound,
    describe,
    describe_tree,
    solve_route,
    solve_steiner,
)

# Each case: title, sink xyz, axis_aligned. One sink -> solve_route (a path).
# NOTE [vderm]: "source" here is at the origin [0,0,0]
SINGLE_CASES = [
    ("1. straight pipe", [10, 0, 0], False),
    ("2. straight diagonal pipe", [10, 10, 0], False),
    ("3. pipe-elbow-pipe (axis-aligned)", [10, 10, 0], True),
    ("4. pipe-elbow-pipe-elbow-pipe (axis-aligned, 3D)", [10, 10, 2], True),
]

TREE_CASES = [
    # NOTE [vderm]: expecting a shared trunk up-and-over, then a mirror split (like 4, shared).
    ("5. 2 sinks, mirror split (yz-plane symmetry)", [[10, 10, 2], [-10, 10, 2]], True),
    # NOTE [vderm]: expecting one pipe until the last metre, then a short branch off the tee.
    ("6. 2 sinks along the same path", [[10, 10, 2], [10, 11, 2]], True),
    # NOTE [vderm]: expecting no trunks
    ("7. 3 sinks, one per corner", [[10, 0, 0], [0, 10, 0], [-10, 0, 0]], True),
    # NOTE [vderm]: expecting a common riser but splits afterwards
    ("8. 3 sinks, one per corner, common riser", [[10, 0, 3], [0, 10, 3], [-10, 0, 3]], True),
    # NOTE [vderm]: expecting a common riser but splits into a trunk and branch
    ("9. 3 sinks, two along the way, one alone, common riser", [[10, 0, 1], [11, 0, 1], [-10, 0, 1]], True),
    # NOTE [vderm]: expecting a common riser, a common trunk and branches to each or only to the last one
    ("10. 3 sinks, all along the way", [[10, 0, 1], [11, 0, 1], [12, 0, 1]], True),
]

# Obstacle cases -> same solver, now with keep-out boxes. Correctness here is "collision-free"
# (the detour makes it longer than the free-space bound), verified with the same slab test the
# solver routed against. Radius is ignored: we route the centerline as a bare line.
OBSTACLE_CASES = [
    # NOTE: a wall box straddles the straight run; expect a detour up-and-over.
    ("11. 1 sink behind a wall box", [[10, 0, 0]], [Box([4, -2, -2], [6, 2, 2], name="wall")]),
    # NOTE: two sinks past the wall; the shared trunk should detour once, then split.
    ("12. 2 sinks behind a wall box", [[10, 0, 0], [10, 4, 0]], [Box([4, -2, -2], [6, 2, 2], name="wall")]),
]

# --------------------------------------------------------------------------- realistic slab cases
# A step up from the abstract wall boxes: a small cold-water layout for a bathroom (sink, WC, shower),
# metres and roughly to scale. Two ideas make these "real":
#   1. Fixtures hang on a wet WALL — they share a y (WET_WALL_Y) and step along x, so they read as a
#      row of appliances rather than scattered points. Their z is the cold-water tap height above the
#      floor (a WC inlet low, a shower mixer high), so they are "somewhat aligned" as asked.
#   2. Each storey is a structural SLAB the pipes cannot cross — EXCEPT through one riser opening. An
#      AABB can't have a hole, so we ring the opening with four keep-out boxes (a picture frame). The
#      source sits below the slab (a service void / basement main), so the ONLY way up to the fixtures
#      is the opening. For a two-storey stack the two openings line up, so a single vertical riser
#      threads both and every fixture taps off it.
# Correctness stays "collision-free" (same `_check_obstacle` as 11-12): we don't assert "one riser",
# we make it the only feasible route and check nothing cuts a slab. `compare_methods.py` then visualises it.

FLOOR_H = 3.0  # storey height (m): the 2nd-floor level sits this far above the ground-floor level
SLAB = 0.3  # structural slab thickness (m); its TOP sits at the floor level pipes rest on
FLOOR1 = 1.0  # ground-floor level (m): a service void of this depth sits below it, holding the source
FLOOR2 = FLOOR1 + FLOOR_H  # 2nd-floor level (m)
FLOOR3 = FLOOR2 + FLOOR_H  # 3rd-floor level (m)
SINK_H, WC_H, SHOWER_H = 0.55, 0.25, 1.10  # cold-water tap height above the floor (m)
WET_WALL_Y = 4.0  # every fixture hangs on this wall -> shared y, so the row reads as "along a wall"
FOOTPRINT = (-2.0, 6.0, -2.0, 6.0)  # slab plan extent (x0, x1, y0, y1), wider than the fixture cluster
# Case 16 adds a second unit on the far (negative-x) side of the riser, so its slab is extended one
# metre further in -x (x0: -2 -> -3) to keep those fixtures over structure (the riser stays the only
# way up for both units).
FOOTPRINT_EXT = (-3.0, 6.0, -2.0, 6.0)
RISER = (0.6, 1.4, 3.6, 4.4)  # riser opening (x0, x1, y0, y1): a chase at the near end of the wet wall
RISER_CX = 0.5 * (RISER[0] + RISER[1])  # riser x-centre (1.0): the axis the mirrored unit reflects about


def _bathroom(z_floor):
    """The three cold-water fixtures of one bathroom, on the wet wall at storey level `z_floor`.

    Shared x-steps and y, so sink/WC/shower sit in a row; z is each fixture's tap height above the
    floor (WC low, shower high)."""
    return [
        [2.0, WET_WALL_Y, z_floor + SINK_H],  # basin mixer
        [3.0, WET_WALL_Y, z_floor + WC_H],  # WC cistern inlet
        [4.0, WET_WALL_Y, z_floor + SHOWER_H],  # shower mixer
    ]


def _bathroom_mirrored(z_floor):
    """A second, larger unit on the FAR side of the riser: the base bathroom reflected about the
    riser centre (so it shares the same riser) into negative x, plus one extra appliance (a bidet).

    Reflecting x=2,3,4 about x=1 gives x=0,-1,-2; the added bidet at x=-2.5 keeps the whole unit
    inside the one-metre-extended slab (x >= -3), so the riser is still the only way up for it."""
    return [
        [2.0 * RISER_CX - 2.0, WET_WALL_Y, z_floor + SINK_H],  # basin mixer  -> x = 0.0
        [2.0 * RISER_CX - 3.0, WET_WALL_Y, z_floor + WC_H],  # WC inlet      -> x = -1.0
        [2.0 * RISER_CX - 4.0, WET_WALL_Y, z_floor + SHOWER_H],  # shower     -> x = -2.0
        [-2.5, WET_WALL_Y, z_floor + SINK_H],  # bidet (the extra appliance) -> x = -2.5
    ]


def _bathroom_scattered(z_floor):
    """One bathroom whose three fixtures hang on THREE DIFFERENT walls, so they do NOT share a
    single wet wall / XZ-plane — they differ in x, y and z. A partition wall (`_bath_partition`)
    juts into the room between the source corner and the shower, so the shared supply must detour
    AROUND the wall's open end to reach it."""
    return [
        [1.0, 0.3, z_floor + SINK_H],  # basin on the south wall (y~0)
        [0.3, 2.7, z_floor + WC_H],  # WC on the north wall (y~3)
        [3.5, 1.5, z_floor + SHOWER_H],  # shower on the east wall (x~4), behind the partition
    ]


def _bath_partition(z_floor):
    """A partition wall (keep-out) reaching in from the south wall: thin in x at x=[2.0,2.2],
    spanning y=[0,2.2] and up to 2.5 m tall. It blocks the straight run from the source side to the
    shower, leaving an open end at y>2.2 the pipe has to go around."""
    return [Box([2.0, 0.0, z_floor], [2.2, 2.2, z_floor + 2.5], name="partition")]


def _slab(z_top, name, footprint=FOOTPRINT):
    """A storey slab (top face at `z_top`) as four keep-out boxes ringing the RISER opening.

    An AABB has no hole, so the slab is tiled W/E/S/N around the opening rectangle, leaving a clear
    vertical chimney for the riser. The box faces enter the Hanan grid, so the solver can hug the
    opening edge and thread through. `footprint` overrides the default plan extent (case 16 widens
    it in -x for the mirrored unit)."""
    x0, x1, y0, y1 = footprint
    ox0, ox1, oy0, oy1 = RISER
    zlo, zhi = z_top - SLAB, z_top
    return [
        Box([x0, y0, zlo], [ox0, y1, zhi], name=f"{name}-W"),  # west of the opening
        Box([ox1, y0, zlo], [x1, y1, zhi], name=f"{name}-E"),  # east
        Box([ox0, y0, zlo], [ox1, oy0, zhi], name=f"{name}-S"),  # south, spanning the opening's x
        Box([ox0, oy1, zlo], [ox1, y1, zhi], name=f"{name}-N"),  # north
    ]


# --------------------------------------------------------------------------- corridor case (18)
# A corridor main feeding apartments on both sides — the layout where the greedy draft's "main"
# snakes. The corridor runs along x (y in [-1, 1]); the source (origin) is the riser takeoff at the
# corridor's west end. Each side has two units split by a party wall, each unit a 3-fixture bathroom
# on its far wet wall (y = +-4). The corridor walls are solid except for one ceiling-level SLEEVE per
# unit (the only way in), so every branch must leave the corridor through its sleeve. The whole
# floor is closed by a slab, a ceiling and outer walls; the inner walls overlap them so no route can
# leak along a grazing face (an AABB world has no other way to say "closed").
CORR_X = (-1.0, 11.0)  # corridor / building extent along x (m)
CORR_HALF = 1.0  # corridor half-width: corridor is y in [-1, 1]
WALL_T = 0.2  # wall thickness (m)
UNIT_DEPTH = 5.0  # building half-depth: units reach y = +-5
CEIL = 2.7  # ceiling height (m); the ceiling slab sits above it
SLEEVE_Z = (2.2, 2.6)  # sleeve opening height band in the corridor walls
SLEEVE_W = 0.4  # sleeve width along x
PARTY_X = 5.0  # party wall centre between the two units on each side
WET_Y = 4.0  # each unit's wet wall (fixtures) at y = +-WET_Y


def _wall_with_sleeves(y0, y1, sleeves_x, name):
    """A corridor wall (thin in y) along the full corridor, tiled around ceiling-height sleeves.

    `sleeves_x` are the sleeves' x-centres. Between sleeves the wall is full height; at a sleeve it is
    a piece below the opening and a piece above it (an AABB can't have a hole). Pieces OVERLAP their
    neighbours (and the floor/ceiling slabs): the obstacle test lets a segment graze a face, so two
    boxes that merely touch leave a zero-thickness seam a route can slip through."""
    zlo, zhi = -0.3, CEIL + 0.3
    boxes, x = [], CORR_X[0] - WALL_T
    for i, cx in enumerate(sorted(sleeves_x)):
        a, b = cx - SLEEVE_W / 2, cx + SLEEVE_W / 2
        boxes.append(Box([x, y0, zlo], [a, y1, zhi], name=f"{name}-{i}"))
        boxes.append(Box([a - WALL_T, y0, zlo], [b + WALL_T, y1, SLEEVE_Z[0]], name=f"{name}-{i}-below"))
        boxes.append(Box([a - WALL_T, y0, SLEEVE_Z[1]], [b + WALL_T, y1, zhi], name=f"{name}-{i}-above"))
        x = b
    boxes.append(Box([x, y0, zlo], [CORR_X[1] + WALL_T, y1, zhi], name=f"{name}-end"))
    return boxes


def _corridor_shell():
    """Floor slab, ceiling slab, the four outer walls and the two party walls of the corridor floor."""
    x0, x1 = CORR_X[0] - WALL_T, CORR_X[1] + WALL_T
    y0, y1 = -UNIT_DEPTH - WALL_T, UNIT_DEPTH + WALL_T
    zlo, zhi = -0.3, CEIL + 0.3
    return [
        Box([x0, y0, zlo], [x1, y1, 0.0], name="floor"),
        Box([x0, y0, CEIL], [x1, y1, zhi], name="ceiling"),
        Box([x0, y0, zlo], [CORR_X[0], y1, zhi], name="outer-W"),
        Box([CORR_X[1], y0, zlo], [x1, y1, zhi], name="outer-E"),
        Box([x0, y0, zlo], [x1, -UNIT_DEPTH, zhi], name="outer-S"),
        Box([x0, UNIT_DEPTH, zlo], [x1, y1, zhi], name="outer-N"),
        # party walls overlap the corridor wall and the outer wall (no seams at either end)
        Box([PARTY_X - 0.1, CORR_HALF, zlo], [PARTY_X + 0.1, y1, zhi], name="party-N"),
        Box([PARTY_X - 0.1, y0, zlo], [PARTY_X + 0.1, -CORR_HALF, zhi], name="party-S"),
    ]


def _unit(x_fixtures, y):
    """One unit's bathroom: basin, WC, shower on its wet wall at `y`, at their tap heights."""
    return [[x, y, h] for x, h in zip(x_fixtures, (SINK_H, WC_H, SHOWER_H))]


CORRIDOR_SINKS = (
    _unit((1.5, 2.5, 3.5), WET_Y)  # north-west unit
    + _unit((6.5, 7.5, 8.5), WET_Y)  # north-east unit
    + _unit((2.0, 3.0, 4.0), -WET_Y)  # south-west unit
    + _unit((6.0, 7.0, 8.0), -WET_Y)  # south-east unit
)
CORRIDOR_OBSTACLES = (
    _corridor_shell()
    + _wall_with_sleeves(CORR_HALF, CORR_HALF + WALL_T, (1.0, 7.0), "corr-N")
    + _wall_with_sleeves(-CORR_HALF - WALL_T, -CORR_HALF, (3.2, 8.8), "corr-S")
)

# Same (title, sinks_xyz, obstacles) shape as OBSTACLE_CASES, so `_check_obstacle` handles them too.
# The source is at [0, 0, 0] (a main in the service void below FLOOR1), well below every slab.
SLAB_CASES = [
    # NOTE: one bathroom; the source below the floor slab must thread the single opening, then the
    # riser feeds all three fixtures on the wet wall.
    (
        "13. bathroom (3 fixtures), riser up through one floor slab",
        _bathroom(FLOOR1),
        _slab(FLOOR1, "floor1"),
    ),
    # NOTE: bathroom stacked over bathroom (cold water). Both floor slabs share the SAME opening, so
    # a single riser climbs both storeys; the 3 ground + 3 upper fixtures all tap off that one run.
    (
        "14. bathroom over bathroom (6 fixtures), single riser through two slabs",
        _bathroom(FLOOR1) + _bathroom(FLOOR2),
        _slab(FLOOR1, "floor1") + _slab(FLOOR2, "floor2"),
    ),
    # NOTE: three bathrooms stacked (cold water). All three floor slabs share the SAME opening, so a
    # single riser climbs all storeys and the 9 fixtures tap off that one run — case 14 taken taller.
    (
        "15. bathroom x3 stacked (9 fixtures), single riser through three slabs",
        _bathroom(FLOOR1) + _bathroom(FLOOR2) + _bathroom(FLOOR3),
        _slab(FLOOR1, "floor1") + _slab(FLOOR2, "floor2") + _slab(FLOOR3, "floor3"),
    ),
    # NOTE: two units per floor sharing ONE riser — the base bathroom on the near (+x) side and a
    # larger mirrored unit (4 fixtures) on the far (-x) side. Both floors' runners fan out from the
    # single riser in both directions. The slab is extended 1 m in -x (FOOTPRINT_EXT) so the mirrored
    # unit still sits over structure and the riser stays the only way up. (14 fixtures, 2 slabs.)
    (
        "16. mirrored units sharing one riser (14 fixtures, 2 floors), extended slab",
        _bathroom(FLOOR1) + _bathroom_mirrored(FLOOR1)
        + _bathroom(FLOOR2) + _bathroom_mirrored(FLOOR2),
        _slab(FLOOR1, "floor1", FOOTPRINT_EXT) + _slab(FLOOR2, "floor2", FOOTPRINT_EXT),
    ),
    # NOTE: a single bathroom with fixtures on three DIFFERENT walls (not one wet wall), and a
    # partition wall the supply must route AROUND to reach the shower behind it. Unlike the riser
    # cases the obstacle is vertical (a wall), so the detour is horizontal — the pipe hugs the
    # wall's open end. Correctness stays "collision-free".
    (
        "17. one bathroom, fixtures on 3 walls, pipe routes around a partition",
        _bathroom_scattered(FLOOR1),
        _bath_partition(FLOOR1),
    ),
    # NOTE: a corridor main with four units branching off both sides (12 fixtures). A designer draws
    # one straight main down the corridor ceiling and a branch through each unit's sleeve to a
    # straight runner on its wet wall; the greedy draft's main tends to snake. Collision-free here;
    # straightness is compared across methods in compare_methods.py / test_hierarchical.py.
    (
        "18. corridor main, 4 units off both sides (12 fixtures), walls with sleeves",
        CORRIDOR_SINKS,
        CORRIDOR_OBSTACLES,
    ),
]

TREE_TOL = 0.05  # accept within 5% of the lower bound: close-to-min, not the exact optimum


def _check_single(sink_xyz, axis_aligned, verbose=False):
    source = Node([0, 0, 0], "source")
    sink = Node(sink_xyz, "sink")
    route = solve_route(source, sink, axis_aligned=axis_aligned)
    expected = _expected_single(source, sink, axis_aligned)
    if verbose:
        print(describe(route))
        kind = "manhattan" if axis_aligned else "straight"
        ok = "OK" if abs(route.total_length - expected) < 1e-2 else "??"
        print(f"  expected  : {expected:.4f} m  ({kind})  -> {ok}")
    assert abs(route.total_length - expected) < 1e-2, (
        f"{route.total_length:.4f} m vs expected {expected:.4f} m"
    )


def _check_tree(sinks_xyz, axis_aligned, verbose=False):
    source = Node([0, 0, 0], "source")
    sinks = [Node(xyz, "sink") for xyz in sinks_xyz]
    tree = solve_steiner(source, sinks, axis_aligned=axis_aligned)
    lb = _tree_lower_bound(source, sinks)
    if verbose:
        print(describe_tree(tree))
        gap = 100.0 * (tree.total_length - lb) / lb if lb else 0.0
        ok = "OK" if tree.total_length <= lb * (1 + TREE_TOL) + 1e-6 else "??"
        print(f"  lower bnd : {lb:.4f} m  (bbox span, +{gap:.1f}%)  -> {ok}")
    assert tree.total_length <= lb * (1 + TREE_TOL) + 1e-6, (
        f"{tree.total_length:.4f} m exceeds {lb:.4f} m + {TREE_TOL:.0%}"
    )


def _check_obstacle(sinks_xyz, obstacles, verbose=False):
    source = Node([0, 0, 0], "source")
    sinks = [Node(xyz, "sink") for xyz in sinks_xyz]
    obstacles = tuple(obstacles)
    tree = solve_steiner(source, sinks, obstacles=obstacles)
    clear = _route_clears(tree, obstacles)
    if verbose:
        print(describe_tree(tree))
        lb = _tree_lower_bound(source, sinks)  # free-space bound; the detour is legitimately above it
        detour = 100.0 * (tree.total_length - lb) / lb if lb else 0.0
        ok = "OK" if clear else "HIT"
        print(
            f"  clearance : {'collision-free' if clear else 'HITS A BOX'}  "
            f"(free-space bnd {lb:.1f} m, +{detour:.1f}% to detour)  -> {ok}"
        )
    assert clear, "routed tree cuts through a keep-out box"


def test_single_sink_cases():
    for _title, sink_xyz, axis_aligned in SINGLE_CASES:
        _check_single(sink_xyz, axis_aligned)


def test_tree_cases():
    for _title, sinks_xyz, axis_aligned in TREE_CASES:
        _check_tree(sinks_xyz, axis_aligned)


def test_obstacle_cases():
    for _title, sinks_xyz, obstacles in OBSTACLE_CASES:
        _check_obstacle(sinks_xyz, obstacles)


def test_slab_cases():
    for _title, sinks_xyz, obstacles in SLAB_CASES:
        _check_obstacle(sinks_xyz, obstacles)


if __name__ == "__main__":
    for title, sink_xyz, axis_aligned in SINGLE_CASES:
        print(f"\n### {title}")
        _check_single(sink_xyz, axis_aligned, verbose=True)

    for title, sinks_xyz, axis_aligned in TREE_CASES:
        print(f"\n### {title}")
        _check_tree(sinks_xyz, axis_aligned, verbose=True)

    for title, sinks_xyz, obstacles in OBSTACLE_CASES:
        print(f"\n### {title}")
        _check_obstacle(sinks_xyz, obstacles, verbose=True)

    for title, sinks_xyz, obstacles in SLAB_CASES:
        print(f"\n### {title}")
        _check_obstacle(sinks_xyz, obstacles, verbose=True)

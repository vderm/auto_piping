"""Pipe/duct *routing* as a staged layout problem.

This package takes **sources** and **sinks** as bare points in space and lays out the centerline
path that connects them, before any IFC geometry is drawn. We start deliberately small — one source, one
sink — and grow toward one source / many sinks, adding realism (axis-aligned runs, then obstacle
avoidance, then hydraulics, then cost) one layer at a time.

Two families of solver
=======================
Single-source, continuous (JAX) — `continuous.py`:
    `solve_route`  one source -> one sink: optimise a single path's elbows (length + axis penalty).
    `solve_tree`   one source -> N sinks through ONE shared branch node (a manifold) — the
                   single-manifold reference. One tee forces a sink strung along the trunk to
                   backtrack (case 9) or produce a zero-length branch (case 6).

Multi-sink, staged grid pipeline — `pipeline.solve_steiner` (the current multi-sink entry point):
    A general **sequential-tee trunk**: sinks tap one shared run as it passes. Its topology is
    discrete, so it is solved as an ordered pipeline of small, independently-testable STAGES, each a
    pure function of the shared `RoutingProblem` (immutable inputs) and, for grid stages, a
    `GridDraft` (the discrete edge-set-on-Hanan-grid intermediate they hand each other):

        Stage 1  stage_draft            problem            -> GridDraft   (A* Hanan draft)
        Stage 2  stage_relax_corridors  problem, GridDraft -> GridDraft   (corridor merge)
        bridge   GridDraft.to_tree      problem            -> RouteTree   (discrete -> continuous)
        Stage 3  stage_jax_refine       problem, RouteTree -> RouteTree   (continuous; no-op today)

    Grid stages speak `GridDraft`; continuous stages speak `RouteTree`; `GridDraft.to_tree` is the
    one bridge between the two planes. New stages slot in by their signature — another grid heuristic
    is `problem, draft -> draft`; another continuous refine is `problem, tree -> tree` — and are wired
    into the order in `pipeline.solve_steiner`.

Alternatives to the staged pipeline — `hierarchical.py` (same objective, directly comparable):
    `solve_hierarchical`  main -> one straight runner per wall line -> vertical fixture stubs; the
                          trunk joins runners with a bend-aware A* (Prim growth), then Stage 2.
                          Fixes the snaking floor runs `solve_steiner` produces (cases 14-18).
    `solve_bend_aware`    the ablation: elbows priced inside A*, every fixture its own item.
    `compare_methods.py` (repo root) runs every solver on every case -> demo_output/compare/.

The gridworld cases (metres, SI), which live as tests in `tests/test_routing.py`:
    1. source [0,0,0] -> sink [10,0,0]    straight pipe            (0 elbows)          solve_route
    2. source [0,0,0] -> sink [10,10,0]   straight diagonal pipe   (0 elbows, diagonal) solve_route
    3. source [0,0,0] -> sink [10,10,0]   pipe-elbow-pipe          (1 elbow, axis-aligned)
    4. source [0,0,0] -> sink [10,10,2]   pipe-elbow-pipe-elbow-pipe (2 elbows)
    5-10. one source / 2-3 sinks: shared trunks, mirror splits, common risers, sequential taps
          -> solve_steiner. 9/10 are the ones a single manifold gets wrong (must branch two ways /
          be tapped more than once).
    11-12. keep-out wall boxes: a detour up-and-over / around, then split.
    13-17. realistic slab/bathroom layouts: a riser threading slab openings, plus a partition-wall
           detour. Correctness is "collision-free", checked with the same slab test the solver used.
    18.    a corridor main feeding four units through wall sleeves (where the greedy main snakes).

IFC mapping (so the data classes can be written to an IFC model later; IFC2X3 names):
    Node -> IfcDistributionPort location; Segment -> IfcFlowSegment/IfcPipeSegment; Fitting ->
    IfcFlowFitting/IfcPipeFitting (BEND elbow or TEE). Hydraulic quantities are carried on the data
    classes now and written to Psets later.

TODO FUTURE (roughly the intended order):
    - obstacle / allowed-zone routing: unified as ONE `edge_ok` predicate A* consults per grid edge.
      [DONE] keep-out boxes (escape graph + closed-form slab test, cases 11-12).
      [vderm: next] allowed-zones ("pipes in walls"): model corridors as convex boxes, route on them.
    - continuous refine (`stage_jax_refine`): slide interior nodes off-grid once obstacles bend runs;
      the parked JAX belongs here and in genuinely nonlinear work (bundled/spaced pipes, pressure).
    - hydraulics pass: size diameters, Darcy-Weisbach + fitting K-factor loss (needs flow rates).
    - [POSTPONED] cost estimating from a piping schedule; bundled parallel pipes with spacing.

Worked examples / gridworld cases:
    python tests/test_routing.py     # solve and print the per-case report
    pytest tests/test_routing.py     # run the same cases as assertions
"""

from __future__ import annotations

from .continuous import min_elbows, solve_route, solve_tree
from .datamodel import Box, Fitting, Node, Route, RouteTree, Segment
from .draft import GridDraft
from .grid import _route_clears
from .hierarchical import FixtureGroup, plan_groups, solve_bend_aware, solve_hierarchical
from .metrics import tree_metrics
from .pipeline import solve_steiner
from .problem import RoutingParams, RoutingProblem
from .report import _expected_single, _tree_lower_bound, describe, describe_tree
from .stage_draft import stage_draft
from .stage_refine import stage_jax_refine
from .stage_relax import stage_relax_corridors

__all__ = [
    # data model
    "Node",
    "Segment",
    "Fitting",
    "Box",
    "Route",
    "RouteTree",
    # stage contract
    "RoutingParams",
    "RoutingProblem",
    "GridDraft",
    # single-source continuous solvers
    "solve_route",
    "solve_tree",
    "min_elbows",
    # staged multi-sink pipeline + its stages
    "solve_steiner",
    "stage_draft",
    "stage_relax_corridors",
    "stage_jax_refine",
    # alternative solvers (hierarchical.py) + comparison metrics
    "solve_hierarchical",
    "solve_bend_aware",
    "plan_groups",
    "FixtureGroup",
    "tree_metrics",
    # reporting + reference bounds (also used by tests)
    "describe",
    "describe_tree",
    "_expected_single",
    "_tree_lower_bound",
    "_route_clears",
]

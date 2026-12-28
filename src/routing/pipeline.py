"""`solve_steiner` — the multi-sink orchestrator that runs the stages in order.

This is the public entry point for one source / N sinks. It is deliberately thin: build a
`RoutingProblem` from the loose arguments, then hand it stage by stage. Each stage is a pure
function you can call and test on its own (`stage_draft`, `stage_relax_corridors`, `stage_jax_refine`
in their own modules); this file only fixes the *order* and the discrete->continuous hand-off.

Adding a stage is a one-line edit here:
    - another grid heuristic  -> insert a `draft = stage_foo(problem, draft)` before `to_tree`;
    - a continuous refine      -> insert a `tree = stage_bar(problem, tree)` after `to_tree`.
"""

from __future__ import annotations

from .datamodel import Node, RouteTree
from .problem import RoutingParams, RoutingProblem
from .stage_draft import stage_draft
from .stage_refine import stage_jax_refine
from .stage_relax import stage_relax_corridors


def solve_steiner(
    source: Node,
    sinks: list[Node],
    *,
    axis_aligned: bool = True,
    eps: float = 1e-3,
    obstacles: tuple = (),
    allowed: tuple | None = None,
    lambda_fitting: float = 0.3,
    lambda_vertical: float = 0.3,
) -> RouteTree:
    """Route one source to N sinks as a shared **sequential-tee trunk**, in clean, ordered stages:

        Stage 1  `stage_draft`            A* on the (generalized) Hanan grid -> a `GridDraft`. Routes
                                          around keep-out `obstacles` and/or stays inside keep-in
                                          `allowed` boxes via one `edge_ok` predicate. Length-optimal;
                                          unaware of fittings/merging.
        Stage 2  `stage_relax_corridors`  relaxation: merge parallel branches that share a corridor (a
                                          jogged riser/runner through a wider-than-a-pipe opening) onto
                                          a single plumb/straight lane, by reparametrizing the draft in
                                          place — never re-drafting, so it cannot regress Stage 1.
        bridge   `GridDraft.to_tree`      assemble the discrete edge set into a continuous `RouteTree`.
        Stage 3  `stage_jax_refine`       continuous refine (no-op today; the JAX seam).

    `axis_aligned` is accepted for parity but the grid draft is inherently axis-aligned.

    lambda_fitting  : cost (in metres of pipe) charged per fitting (elbow/tee), so the merge will
                      trade a little pipe to remove a fitting. 0.3 m/fitting placeholder.
    lambda_vertical : cost (in metres) charged per metre of horizontal *tap* into a fixture — a soft
                      preference that the final approach to a sink be vertical. Both are flow-agnostic
                      placeholders meant to be tuned later (see ROUTING_STAGE2_RELAXATION.md).
    """
    problem = RoutingProblem(
        source=source,
        sinks=list(sinks),
        obstacles=tuple(obstacles),
        allowed=allowed,
        params=RoutingParams(
            axis_aligned=axis_aligned,
            eps=eps,
            lambda_fitting=lambda_fitting,
            lambda_vertical=lambda_vertical,
        ),
    )
    draft = stage_draft(problem)  # Stage 1
    draft = stage_relax_corridors(problem, draft)  # Stage 2
    tree = draft.to_tree(problem)  # discrete -> continuous
    tree = stage_jax_refine(problem, tree)  # Stage 3 (no-op today)
    return tree

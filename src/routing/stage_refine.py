"""Stage 3 (future) — continuous refinement of a `RouteTree`.

This is the seam for the next stage. Unlike the grid stages (Stage 1 draft, Stage 2 relax) which
speak `GridDraft` — an edge set on the discrete Hanan grid — a continuous refine works in the
`RouteTree` plane: with the topology fixed, slide the interior nodes off the grid to shorten/clean
the run (a JAX value-and-grad length + soft-term objective, bounded to a corridor). That is where the parked JAX belongs — genuinely
nonlinear work (bundled/spaced pipes, true pressure-drop), not the piecewise-linear supply merge
Stage 2 already handles combinatorially.

Today it is a no-op: in free space Stage 1 is already length-optimal and Stage 2 straightens the
corridors, so there is nothing to refine. It exists so `solve_steiner` has a named place to plug the
continuous stage in, and so a stage signature (`problem, tree -> tree`) is established for it.
"""

from __future__ import annotations

from .datamodel import RouteTree
from .problem import RoutingProblem


def stage_jax_refine(problem: RoutingProblem, tree: RouteTree) -> RouteTree:
    """No-op continuous refine (placeholder). Returns `tree` unchanged.

    A future JAX stage replaces this body: group runs by shared corridor, tie their perpendicular
    coordinate to one bounded latent variable, and minimize `length + soft terms` with L-BFGS-B.
    Its signature — `(problem, tree) -> tree` — is the contract every continuous stage follows, the
    mirror of the grid stages' `(problem, draft) -> draft`.
    """
    return tree

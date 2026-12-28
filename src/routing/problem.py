"""The routing *problem* — the immutable inputs every stage reads from.

Bundling `source, sinks, obstacles, allowed` and the tunable `params` into one object is what lets
each stage be a clean `stage(problem[, draft]) -> ...` function instead of threading 5–7 loose
arguments through every helper. A stage never mutates the problem; it reads it and returns a new
artifact (a `GridDraft` or a `RouteTree`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .datamodel import Node
from .grid import _make_edge_ok


@dataclass(frozen=True)
class RoutingParams:
    """Solver tunables in one place (so a stage reads `problem.params.lambda_fitting`, not a kwarg).

    axis_aligned    : accepted for parity with the single-route solvers; the grid draft is
                      inherently axis-aligned so it does not vary the grid stages.
    eps             : A* tie-break weight steering the first connection into the shared basin.
    lambda_fitting  : cost (in metres of pipe) charged per fitting (elbow/tee) when scoring a draft,
                      so a merge will trade a little pipe to remove a fitting. 0.3 m/fitting.
    lambda_vertical : cost (in metres) charged per metre of horizontal *tap* into a fixture — a soft
                      preference that the final approach to a sink be vertical. Both are
                      flow-agnostic placeholders meant to be tuned later.
    """

    axis_aligned: bool = True
    eps: float = 1e-3
    lambda_fitting: float = 0.3
    lambda_vertical: float = 0.3


@dataclass
class RoutingProblem:
    """One source, N sinks, optional keep-out `obstacles` / keep-in `allowed` boxes, and `params`.

    The single value passed to every stage. `obstacles`/`allowed` are the two inputs to one
    traversability predicate (`edge_ok`); with neither the world is free space.
    """

    source: Node
    sinks: list[Node]
    obstacles: tuple = ()
    allowed: tuple | None = None
    params: RoutingParams = field(default_factory=RoutingParams)

    @property
    def terminals(self) -> np.ndarray:
        """(N+1, 3) stack of source + sink positions — the Hanan grid's terminal coordinates."""
        return np.vstack([self.source.position] + [s.position for s in self.sinks])

    def edge_ok(self):
        """The per-edge traversability predicate for this problem's obstacles/allowed zones."""
        return _make_edge_ok(self.obstacles, self.allowed)

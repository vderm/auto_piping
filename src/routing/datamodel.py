"""Geometry data model shared by every routing stage.

These classes are the vocabulary the stages speak: `Node`/`Segment`/`Fitting` map to IFC ports,
flow segments and fittings; `Route`/`RouteTree` are the assembled centerline layouts a solver
returns; `Box` is an axis-aligned keep-out / allowed-zone. Nothing here knows about the Hanan grid,
JAX, or the stage pipeline — it is the lowest layer, depending only on numpy/math.

IFC mapping (IFC2X3 entity names):
    Node    -> IfcDistributionPort location (ports are joined by IfcRelConnectsPorts)
    Segment -> IfcFlowSegment  / IfcPipeSegment  (straight run)
    Fitting -> IfcFlowFitting  / IfcPipeFitting  with PredefinedType BEND (an elbow) or TEE
    Hydraulic quantities (flow, mass flow, velocity, Reynolds, pressure loss) are *not* in the
    IFC property sets — we carry them on the data classes now and write them to Psets later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Node:
    """A connection point in world space (metres). Maps to an IfcDistributionPort location.

    `kind` is one of "source" | "sink" | "fitting"; sources/sinks are given, fittings are the
    turning points the optimizer places.
    """

    position: np.ndarray  # shape (3,), metres, world frame
    kind: str = "fitting"
    name: str | None = None

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=float).reshape(3)

    def distance_to(self, other: Node) -> float:
        return float(np.linalg.norm(self.position - other.position))


@dataclass
class Segment:
    """A straight run between two nodes. Maps to IfcFlowSegment / IfcPipeSegment.

    Hydraulic fields are placeholders (not in the IFC pset yet) filled by a future hydraulics
    pass and then written to Psets. Diameter is inner diameter in metres.
    """

    start: Node
    end: Node
    diameter: float | None = None  # m, inner
    # --- filled by the (future) hydraulics pass ---
    flow_rate: float | None = None  # m^3/s, volumetric
    mass_flow_rate: float | None = None  # kg/s
    velocity: float | None = None  # m/s
    reynolds: float | None = None  # dimensionless
    pressure_loss: float | None = None  # Pa

    @property
    def vector(self) -> np.ndarray:
        return self.end.position - self.start.position

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.vector))


@dataclass
class Fitting:
    """An elbow/bend at an interior node. Maps to IfcFlowFitting / IfcPipeFitting (BEND).

    `angle_deg` is the turn angle (0 = straight-through, 90 = right-angle elbow). `k_factor` and
    `pressure_loss` are placeholders for the hydraulics pass.
    """

    node: Node
    angle_deg: float | None = None
    k_factor: float | None = None
    pressure_loss: float | None = None  # Pa


@dataclass
class Box:
    """An axis-aligned box (AABB) in world space (metres) — a keep-out obstacle or a keep-in
    allowed-zone. Both are the same geometry; `kind` only records intent. Buildings give us these
    directly (structural prisms, space volumes, shafts, e.g. from an IFC model).

    We route the *centerline* and ignore pipe radius for now, so a box is used exactly as given
    (no Minkowski inflation yet; when radius matters, grow keep-outs / shrink allowed by radius).
    """

    lo: np.ndarray  # (3,) lower corner
    hi: np.ndarray  # (3,) upper corner
    kind: str = "keepout"  # "keepout" | "allowed"
    name: str | None = None

    def __post_init__(self):
        self.lo = np.asarray(self.lo, dtype=float).reshape(3)
        self.hi = np.asarray(self.hi, dtype=float).reshape(3)
        self.lo, self.hi = np.minimum(self.lo, self.hi), np.maximum(self.lo, self.hi)

    def contains(self, p: np.ndarray) -> bool:
        """Is point p inside the closed box? (used for allowed-zone endpoint membership)."""
        p = np.asarray(p, dtype=float)
        return bool(np.all(p >= self.lo) and np.all(p <= self.hi))


@dataclass
class Route:
    """An ordered source -> (fittings) -> sink path: its nodes, segments and fittings.

    A single path for now. For 1-source / N-sinks each sink gets its own Route sharing the
    source node; merging them into a branched tree is TODO FUTURE.
    """

    source: Node
    sink: Node
    waypoints: list[Node] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    fittings: list[Fitting] = field(default_factory=list)

    @property
    def nodes(self) -> list[Node]:
        return [self.source, *self.waypoints, self.sink]

    @property
    def total_length(self) -> float:
        return sum(s.length for s in self.segments)

    @property
    def n_elbows(self) -> int:
        return len(self.fittings)

    @property
    def total_pressure_loss(self) -> float | None:
        """Sum of segment + fitting losses once the hydraulics pass has filled them; else None."""
        parts = [c.pressure_loss for c in (*self.segments, *self.fittings)]
        if any(p is None for p in parts):
            return None
        return float(sum(parts))


@dataclass
class RouteTree:
    """A branched 1-source / N-sinks layout: a shared trunk that splits at tee node(s).

    A *general* tree (not just one manifold): `edges` is a flat list of Routes over the tree's
    junctions, each a mini axis-aligned path with its own elbows connecting two junctions
    (source, a sink, or an interior tee). Sinks can sit *on* the trunk (a pass-through tee) so
    several sinks tap one shared run in sequence — the sequential-tee trunk, not a single
    manifold. Shared runs are each stored once, so `total_length` counts them once — the point.
    """

    source: Node
    sinks: list[Node]
    tees: list[Node] = field(
        default_factory=list
    )  # interior branch nodes (degree >= 3)
    edges: list[Route] = field(default_factory=list)  # flat edge list over junctions
    tee_fittings: list[Fitting] = field(default_factory=list)  # tees at branch nodes

    @property
    def total_length(self) -> float:
        return sum(e.total_length for e in self.edges)

    @property
    def n_elbows(self) -> int:
        return sum(e.n_elbows for e in self.edges)

    @property
    def n_tees(self) -> int:
        return len(self.tee_fittings)


# ------------------------------------------------------------------- route assembly (shared)


def _turn_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Turn angle at b (0 = straight-through, 90 = right-angle elbow, 180 = reversal)."""
    u, v = b - a, c - b
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    cos = np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0)
    return float(math.degrees(math.acos(cos)))


def _assemble_route(source: Node, sink: Node, waypoints: list[Node]) -> Route:
    """Build segments + fittings, dropping waypoints that don't actually turn (collinear).

    Shared by every solver: `solve_route`/`solve_tree` (continuous) and the grid tree builder
    (`draft_to_tree`) all funnel their raw waypoint chains through here, so elbow counts come out
    clean regardless of which stage produced the waypoints.
    """
    chain = [source, *waypoints, sink]

    # Drop near-straight-through interior points so we don't emit phantom elbows.
    kept: list[Node] = [chain[0]]
    for i in range(1, len(chain) - 1):
        a, b, c = kept[-1].position, chain[i].position, chain[i + 1].position
        if _turn_angle_deg(a, b, c) > 1.0:
            kept.append(chain[i])
    kept.append(chain[-1])

    segments = [Segment(kept[i], kept[i + 1]) for i in range(len(kept) - 1)]
    fittings = []
    for i in range(1, len(kept) - 1):
        angle = _turn_angle_deg(
            kept[i - 1].position, kept[i].position, kept[i + 1].position
        )
        fittings.append(Fitting(kept[i], angle_deg=angle))
    return Route(source, sink, kept[1:-1], segments, fittings)

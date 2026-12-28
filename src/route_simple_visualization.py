"""Dead-simple 3-D Plotly viewer for a routed + sized `RouteTree` — one self-contained HTML per case.

No IFC, no server: just a Plotly `Scatter3d` figure written to a self-contained HTML file that you
double-click to spin the layout around. The goal is *glance speed*, not fidelity.

What you see per case:
    - one marker for the source, one marker per sink (distinct symbols, first two legend entries);
    - every pipe run drawn as a centerline polyline, coloured by its nominal diameter (DN);
    - a legend listing source, sinks, then one entry per DN present (ascending).

Colours are **locked to the DN number** (see `THEMES` / `dn_color_map`), so DN25 is the same blue in
every case and across every plot — a schedule reads consistently. Each system will get its own theme;
`cold_water` (a blue ramp) is the one wired up now, with `hot_water` / `recirc` / `drain` / `vent`
stubbed alongside it. We only stock DN up to 100 here (`DN_LADDER`) — the demo never goes bigger.

Default camera is an **orthographic** (true isometric — no perspective foreshortening) view looking
down from a top corner, with `aspectmode="data"` so proportions stay honest.

This is a library, not an entry point: `compare_methods.py`, `render_problems.py` and
`render_results.py` drive it, calling `case_figure(...)` per case. The `save_case_html` /
`save_case_png` helpers here are convenience wrappers for one-off use (PNG needs the `kaleido` engine).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = (
    Path(__file__).resolve().parent.parent
)  # this file lives in src/, so repo root is two up
# src/ and tests/ modules import each other by bare name, so both go on the path.
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

import plotly.graph_objects as go
import plotly.io as pio

from routing import Route, RouteTree
from sizing import NOMINAL_DN_MM

OUT_DIR = ROOT / "demo_output"

# We never route anything bigger than DN100, so the colour ladder stops there.
DN_LADDER = [d for d in NOMINAL_DN_MM if d <= 100]  # [15,20,25,32,40,50,65,80,100]

# Monospace everywhere: FiraCode first, Consolas next, then whatever monospace the viewer has.
FONT_FAMILY = "'Fira Code', FiraCode, Consolas, 'DejaVu Sans Mono', monospace"

# Keep-out obstacle look: transparent red box with black edges.
OBSTACLE_FILL = "#d93333"
OBSTACLE_EDGE = "#000000"

# --------------------------------------------------------------------------- colour themes
#
# One ramp per system, each a light->dark sweep aligned position-for-position with DN_LADDER, so a
# bigger pipe reads as a deeper shade of its system colour. `cold_water` (blues) is the wired-up one;
# the rest are placeholders in the intended hue family so adding a system later is just picking a key.
THEMES: dict[str, dict[str, object]] = {
    "cold_water": {
        "label": "Cold domestic water",
        # icy pale blue (DN15) -> deep navy (DN100)
        "ramp": [
            "#cfe8ff",
            "#a7d3ff",
            "#7cbdff",
            "#4aa3f5",
            "#2b8ae6",
            "#1a6fd0",
            "#1257ad",
            "#0d3f84",
            "#08285c",
        ],
        "source": "#e8710a",  # warm orange, reads against every blue
        "sink": "#111827",  # near-black
    },
    # --- placeholders (same shape; tune the ramps when each system is actually routed) ---
    "hot_water": {
        "label": "Domestic hot water",
        "ramp": [
            "#ffd9c9",
            "#ffb599",
            "#ff8f66",
            "#ff6a3c",
            "#ef4b23",
            "#cf3a18",
            "#a82c11",
            "#7d1f0b",
            "#521305",
        ],
        "source": "#1565c0",
        "sink": "#111827",
    },
    "recirc": {
        "label": "Recirculated hot water",
        "ramp": [
            "#f0d5ff",
            "#dbb0ff",
            "#c489f5",
            "#ac63e6",
            "#9645d6",
            "#7d33b8",
            "#642795",
            "#4b1c70",
            "#33124d",
        ],
        "source": "#e8710a",
        "sink": "#111827",
    },
    "drain": {
        "label": "Drain",
        "ramp": [
            "#dfe7d0",
            "#c4d3a6",
            "#a8bd7d",
            "#8ca657",
            "#6f8c3c",
            "#5a722f",
            "#455824",
            "#313f19",
            "#1e280f",
        ],
        "source": "#1565c0",
        "sink": "#111827",
    },
    "vent": {
        "label": "Vent",
        "ramp": [
            "#e6e9ec",
            "#c9d0d6",
            "#aab5be",
            "#8b99a5",
            "#6f7e8b",
            "#5a6772",
            "#454f58",
            "#30373e",
            "#1c2126",
        ],
        "source": "#e8710a",
        "sink": "#111827",
    },
}


def dn_color_map(theme_name: str = "cold_water") -> dict[int, str]:
    """DN(mm) -> hex colour for one theme, locked so a given DN is the same colour in every plot."""
    ramp = THEMES[theme_name]["ramp"]  # type: ignore[index]
    return dict(zip(DN_LADDER, ramp))


def _dn_of_route(route: Route) -> int | None:
    """Nominal diameter (mm) of a run: its segments share one diameter (one edge, one flow).

    Returns the DN clamped to the DN100 ceiling of the ladder, or None if the run is unsized."""
    diams = [s.diameter for s in route.segments if s.diameter and s.diameter > 0]
    if not diams:
        return None
    dn = round(max(diams) * 1000)
    return min(dn, DN_LADDER[-1])  # never colour/label above DN100


def _dn_width(dn: int) -> float:
    """Line width scaled with DN so a fat trunk looks fatter than a leaf branch."""
    lo, hi = DN_LADDER[0], DN_LADDER[-1]
    return 6.0 + 10.0 * (dn - lo) / (hi - lo)


def _shift(p, s) -> tuple[float, float, float]:
    """A world point plus a translation vector, as plain floats."""
    return float(p[0]) + s[0], float(p[1]) + s[1], float(p[2]) + s[2]


def _polyline_xyz(route: Route, shift):
    """The run's world-space centerline as parallel x/y/z lists (source -> elbows -> sink)."""
    xs, ys, zs = [], [], []
    for node in route.nodes:
        x, y, z = _shift(node.position, shift)
        xs.append(x)
        ys.append(y)
        zs.append(z)
    return xs, ys, zs


def _box_traces(box, shift) -> list:
    """A keep-out `Box` as two traces: a translucent red solid (Mesh3d) + its 12 black edges
    (Scatter3d). Neither carries a legend entry — a single red proxy row is added in `case_figure`."""
    x0, y0, z0 = _shift(box.lo, shift)
    x1, y1, z1 = _shift(box.hi, shift)
    # 8 cube corners (bottom face 0-3, top face 4-7).
    xv = [x0, x1, x1, x0, x0, x1, x1, x0]
    yv = [y0, y0, y1, y1, y0, y0, y1, y1]
    zv = [z0, z0, z0, z0, z1, z1, z1, z1]
    mesh = go.Mesh3d(
        x=xv,
        y=yv,
        z=zv,
        i=[0, 0, 4, 4, 0, 0, 3, 3, 0, 0, 1, 1],
        j=[1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 2, 6],
        k=[2, 3, 6, 7, 5, 4, 6, 7, 7, 4, 6, 5],
        color=OBSTACLE_FILL,
        opacity=0.15,
        flatshading=True,
        hoverinfo="skip",
        showlegend=False,
        legendgroup="obstacles",
    )
    # Outline: bottom loop, top loop, then the four verticals (None lifts the pen between spans).
    idx = [
        0,
        1,
        2,
        3,
        0,
        None,
        4,
        5,
        6,
        7,
        4,
        None,
        0,
        4,
        None,
        1,
        5,
        None,
        2,
        6,
        None,
        3,
        7,
    ]
    ex = [xv[i] if i is not None else None for i in idx]
    ey = [yv[i] if i is not None else None for i in idx]
    ez = [zv[i] if i is not None else None for i in idx]
    edges = go.Scatter3d(
        x=ex,
        y=ey,
        z=ez,
        mode="lines",
        name="Obstacle",
        legendgroup="obstacles",
        showlegend=False,
        line=dict(color=OBSTACLE_EDGE, width=2),
        hovertext=(getattr(box, "name", None) or "obstacle"),
        hoverinfo="text",
    )
    return [mesh, edges]


def case_figure(
    tree: RouteTree,
    title: str,
    theme_name: str = "cold_water",
    *,
    obstacles=None,
    z_shift: float = 0.0,
) -> go.Figure:
    """Build the Plotly figure for one routed+sized tree: source + sinks markers, DN-coloured pipes,
    and any keep-out obstacle boxes.

    Legend order is fixed: Source, Sink, one entry per DN present (ascending), then Obstacle — traces
    are added in that order and Plotly honours add order. Camera is an orthographic (isometric)
    top-corner view; `z_shift` lifts/lowers the whole case (useful when stacking cases in Z; each plot
    should sit at its own origin so ticks read 0, 1, 2, ...).
    """
    theme = THEMES[theme_name]
    colors = dn_color_map(theme_name)
    shift = (0.0, 0.0, float(z_shift))
    fig = go.Figure()

    # 1) Source marker (first legend entry).
    sx, sy, sz = _shift(tree.source.position, shift)
    fig.add_trace(
        go.Scatter3d(
            x=[sx],
            y=[sy],
            z=[sz],
            mode="markers",
            name="Source",
            marker=dict(
                symbol="diamond",
                size=8,
                color=theme["source"],
                line=dict(width=1, color="#ffffff"),
            ),
            hovertext=[tree.source.name or "source"],
            hoverinfo="text",
        )
    )

    # 2) Sinks marker (second legend entry) — all sinks under one legend row.
    if tree.sinks:
        pts = [_shift(s.position, shift) for s in tree.sinks]
        fig.add_trace(
            go.Scatter3d(
                x=[p[0] for p in pts],
                y=[p[1] for p in pts],
                z=[p[2] for p in pts],
                mode="markers",
                name="Sink",
                marker=dict(
                    symbol="circle",
                    size=6,
                    color=theme["sink"],
                    line=dict(width=1, color="#ffffff"),
                ),
                hovertext=[s.name or "sink" for s in tree.sinks],
                hoverinfo="text",
            )
        )

    # 3) Pipes grouped by DN so each diameter is a single legend entry. Disjoint runs of the same DN
    #    are stitched into one trace with None breaks (Plotly lifts the pen at a None).
    by_dn: dict[int, list[Route]] = {}
    for edge in tree.edges:
        dn = _dn_of_route(edge)
        if dn is None:
            continue
        by_dn.setdefault(dn, []).append(edge)

    for dn in sorted(by_dn):
        xs: list = []
        ys: list = []
        zs: list = []
        for edge in by_dn[dn]:
            ex, ey, ez = _polyline_xyz(edge, shift)
            xs += ex + [None]
            ys += ey + [None]
            zs += ez + [None]
        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                name=f"DN{dn}",
                line=dict(color=colors[dn], width=_dn_width(dn)),
                hoverinfo="name",
                connectgaps=False,
            )
        )

    # 4) Keep-out obstacles last (so the requested Source/Sink/pipe legend order stays on top). The
    #    boxes have black edges, but the legend gets one red proxy row so it reads as "red = obstacle".
    boxes = list(obstacles or ())
    for box in boxes:
        for tr in _box_traces(box, shift):
            fig.add_trace(tr)
    if boxes:
        fig.add_trace(
            go.Scatter3d(
                x=[None], y=[None], z=[None], mode="lines",
                name="Obstacle", legendgroup="obstacles", showlegend=True,
                line=dict(color=OBSTACLE_FILL, width=6),
                hoverinfo="skip",
            )
        )

    # Round-number integer grid (1 m ticks) on a plain white pane — a simpler grid than the default.
    def axis(title_text: str) -> dict:
        return dict(
            title=title_text,
            dtick=1,
            tick0=0,  # ticks only at whole metres: 0, 1, 2, ...
            showbackground=False,  # drop the shaded panes -> lighter grid
            gridcolor="rgba(0, 0, 0, 0.12)",
            zeroline=True,
            zerolinecolor="rgba(0, 0, 0, 0.35)",
            showspikes=False,
            color="#333333",
        )

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        font=dict(family=FONT_FAMILY, color="#333333"),
        showlegend=True,
        legend=dict(traceorder="normal", itemsizing="constant"),
        scene=dict(
            xaxis=axis("x (m)"),
            yaxis=axis("y (m)"),
            zaxis=axis("z (m)"),
            aspectmode="data",  # honest proportions
            camera=dict(
                # Orthographic == true isometric (no perspective); eye in the +++ octant looks
                # down onto the layout from a top corner.
                projection=dict(type="orthographic"),
                eye=dict(x=1.5, y=1.5, z=1.2),
                up=dict(x=0, y=0, z=1),
            ),
        ),
        margin=dict(l=0, r=0, t=48, b=0),
    )
    return fig


def save_case_html(
    tree: RouteTree,
    title: str,
    out_path: Path,
    *,
    theme_name: str = "cold_water",
    obstacles=None,
    z_shift: float = 0.0,
    include_plotlyjs: str = "cdn",
) -> Path:
    """Write one case to a self-contained HTML. `include_plotlyjs='cdn'` keeps files tiny (needs net
    to first render); pass 'True' to embed plotly.js for a fully offline file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = case_figure(tree, title, theme_name, obstacles=obstacles, z_shift=z_shift)
    fig.write_html(str(out_path), include_plotlyjs=include_plotlyjs)
    return out_path


def save_case_png(
    tree: RouteTree,
    title: str,
    out_path: Path,
    *,
    theme_name: str = "cold_water",
    obstacles=None,
    z_shift: float = 0.0,
    scale: float = 2.0,
) -> Path:
    """Write one case to a PNG (for the README). Needs the `kaleido` image engine installed
    (`uv add kaleido`); left unwired for now — call it once that's in place."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = case_figure(tree, title, theme_name, obstacles=obstacles, z_shift=z_shift)
    fig.write_image(str(out_path), scale=scale)  # requires kaleido
    return out_path


def save_cases_page(
    figs: list[go.Figure],
    out_path: Path,
    *,
    page_title: str = "Routing cases",
    include_plotlyjs: str = "cdn",
) -> Path:
    """Write many case figures onto ONE scrolling HTML page, one after another (each in its own card).

    plotly.js is loaded once (first figure only); the rest embed as bare divs, so a 12-case page stays
    small. Each figure keeps its own title, so the page reads top-to-bottom as case 1, 2, 3, ..."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blocks = []
    for i, fig in enumerate(figs):
        inc = include_plotlyjs if i == 0 else False
        div = pio.to_html(
            fig,
            include_plotlyjs=inc,
            full_html=False,
            default_width="100%",
            default_height="640px",
        )
        blocks.append(f'<section class="case">{div}</section>')
    page = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{page_title}</title><style>"
        f"body{{margin:0;padding:16px;font-family:{FONT_FAMILY};background:#fafafa}}"
        ".case{background:#fff;border:1px solid #e5e5e5;border-radius:8px;"
        "margin:0 auto 20px;max-width:1100px;padding:8px}"
        "</style></head><body>" + "".join(blocks) + "</body></html>"
    )
    out_path.write_text(page, encoding="utf-8")
    return out_path

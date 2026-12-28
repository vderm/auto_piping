"""Render every /tests routing case as its PROBLEM SETUP — source, sinks, obstacles, no piping.

For write-ups (the blog): one picture per case showing what the router is given, before any
solve, as three views — a large isometric on the left, and a narrower right column with the top
view (XY) above the side view (XZ, y flattened), so elevation differences are easy to read. The
isometric reuses the Plotly style of `route_simple_visualization.case_figure` (same markers,
obstacle boxes, orthographic camera) by handing it a tree with no edges.

Outputs (under demo_output/blog/):
    attachments/setup_case_NNN.png    static image per case (needs kaleido, already a dependency)
    attachments/setup_case_NNN.html   interactive version, only with --html
    setup.md                          one foldable Obsidian callout with every image, ready to paste

The image links in setup.md are built from ATTACHMENTS_PREFIX (below; `--attachments` overrides it),
so point it at wherever the blog serves these files. The `setup_` / `results_` prefixes keep these
and render_results.py's files from colliding in that one shared folder.

Run:
    uv run python render_problems.py               # all cases 1-18
    uv run python render_problems.py --cases 14 18
    uv run python render_problems.py --html        # also write the interactive HTML versions
    uv run python render_problems.py --attachments some/site/folder
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

import route_simple_visualization as viz  # noqa: E402
from routing import Node, RouteTree  # noqa: E402
from test_routing import OBSTACLE_CASES, SINGLE_CASES, SLAB_CASES, TREE_CASES  # noqa: E402

BLOG = ROOT / "demo_output" / "blog"
OUT_DIR = BLOG / "attachments"  # where the files are written
# Link prefix for the files in the generated markdown (relative to setup.md by default).
ATTACHMENTS_PREFIX = "attachments"
# Hidden from the picture only (still part of the case): in the corridor case (18) the translucent
# floor + ceiling slabs wash the view out and the outer walls nearest the camera hide the units; the
# corridor walls, sleeves and party walls that matter stay visible.
HIDE = {"floor", "ceiling", "outer-N", "outer-S", "outer-E", "outer-W"}
MIN_SPAN_FRAC, MIN_SPAN_M = 0.35, 2.0  # a flat case (all points on a line/plane) gets padded axes
# With an orthographic camera Plotly zooms by the aspect-ratio MAGNITUDE (not the eye distance), and
# the default leaves the scene small in the frame; scale it up, keeping the proportions — but cap it
# so a tall case (15, three storeys) still fits. FIT_W/FIT_H bound the isometric footprint estimate
# (width ~ 0.87*(x+y), height ~ z + 0.5*(x+y) in aspect units), calibrated on cases 16 and 18.
ZOOM, FIT_W, FIT_H = 1.7, 2.9, 2.6
WIDTH, HEIGHT, PNG_SCALE = 1500, 820, 2  # PNG is 3000 x 1640 px
BOX_FILL_2D, BOX_EDGE_2D = "rgba(217, 51, 51, 0.14)", "rgba(0, 0, 0, 0.55)"  # obstacles, 2-D views


def all_cases():
    """(number, title, sinks_xyz, obstacles) for cases 1-18, source always at the origin."""
    out = [(t, [s], ()) for t, s, _aa in SINGLE_CASES]
    out += [(t, s, ()) for t, s, _aa in TREE_CASES]
    out += [(t, s, tuple(o)) for t, s, o in OBSTACLE_CASES + SLAB_CASES]
    return [(int(t.split(".")[0]), t, s, o) for t, s, o in out]


def problem_figure(title: str, sinks_xyz, obstacles):
    """One case's setup (no piping) as three views; see `three_view`."""
    source = Node([0, 0, 0], "source", name="source")
    sinks = [Node(p, "sink", name=f"sink {i + 1}") for i, p in enumerate(sinks_xyz)]
    fig, _groups = three_view(title, source, sinks, visible_boxes(obstacles))
    return fig


def visible_boxes(obstacles) -> tuple:
    """The obstacles drawn in a picture (HIDE removes the ones that only wash the view out)."""
    return tuple(b for b in obstacles if (b.name or "") not in HIDE)


def three_view(
    title: str, source, sinks, shown, layers=(), extra_points=(), zoom=1.0, vspace=0.13
):
    """One case as three views: a large isometric (left) and, in a narrower right column, the top
    view (XY, z flattened) above the side view (XZ, y flattened). The side view is what makes the
    elevation differences — tap heights, storeys, slabs — readable at a glance.

    `layers` are optional overlays (e.g. one routed layout per method), each a dict with trace lists
    under "iso" (Scatter3d), "top" and "side" (2-D Scatter in that view's coordinates). They are drawn
    under the source/sink markers. Returns (fig, groups): groups[k] = trace indices of layers[k], so a
    caller can toggle layers. `extra_points` widen the framing (e.g. pipe detours past every box).
    `zoom` scales the isometric (< 1 for a smaller canvas, e.g. a blog iframe); `vspace` is the gap
    between the top and side views (a short canvas needs more room for the top view's x label)."""
    pts = [source.position] + [s.position for s in sinks] + list(extra_points)
    rng, ratio, dtick = _frame(pts, shown)
    ratio = ratio * zoom
    groups: list[list[int]] = [[] for _ in layers]

    fig = make_subplots(
        rows=2, cols=2, column_widths=[0.63, 0.37], row_heights=[0.5, 0.5],
        specs=[[{"type": "scene", "rowspan": 2}, {"type": "xy"}], [None, {"type": "xy"}]],
        subplot_titles=("Isometric", "Top view (XY)", "Side view (XZ, y flattened)"),
        horizontal_spacing=0.05, vertical_spacing=vspace,
    )

    # Isometric: reuse case_figure's traces + scene styling (markers, boxes, camera), minus its domain.
    iso = viz.case_figure(RouteTree(source=source, sinks=sinks), title, obstacles=shown)
    for tr in iso.data:
        fig.add_trace(tr, row=1, col=1)
    scene = iso.layout.scene.to_plotly_json()
    scene.pop("domain", None)
    fig.update_scenes(scene)
    axis3d = dict(dtick=dtick, tick0=0)
    fig.update_scenes(
        xaxis=dict(range=rng[0], **axis3d), yaxis=dict(range=rng[1], **axis3d),
        zaxis=dict(range=rng[2], **axis3d),
        aspectmode="manual", aspectratio=dict(x=ratio[0], y=ratio[1], z=ratio[2]),
    )
    fig.update_traces(marker_size=9, selector=dict(name="Sink"))
    fig.update_traces(marker_size=11, selector=dict(name="Source"))
    for k, layer in enumerate(layers):
        for tr in layer.get("iso", ()):
            fig.add_trace(tr, row=1, col=1)
            groups[k].append(len(fig.data) - 1)

    # Orthographic projections: (horizontal axis, vertical axis, subplot row, layer key).
    theme = viz.THEMES["cold_water"]
    for h_ax, v_ax, row, key in ((0, 1, 1, "top"), (0, 2, 2, "side")):
        for b in shown:
            fig.add_shape(
                type="rect", x0=b.lo[h_ax], x1=b.hi[h_ax], y0=b.lo[v_ax], y1=b.hi[v_ax],
                line=dict(color=BOX_EDGE_2D, width=1), fillcolor=BOX_FILL_2D,
                layer="below", row=row, col=2,
            )
        for k, layer in enumerate(layers):
            for tr in layer.get(key, ()):
                fig.add_trace(tr, row=row, col=2)
                groups[k].append(len(fig.data) - 1)
        for node_list, name, symbol, size in (
            (sinks, "Sink", "circle", 8), ([source], "Source", "diamond", 10),
        ):
            fig.add_trace(
                go.Scatter(
                    x=[n.position[h_ax] for n in node_list],
                    y=[n.position[v_ax] for n in node_list],
                    mode="markers", name=name, legendgroup=name, showlegend=False,
                    marker=dict(
                        symbol=symbol, size=size, color=theme[name.lower()],
                        line=dict(width=1, color="#ffffff"),
                    ),
                    hovertext=[
                        f"{n.name}: ({n.position[0]:g}, {n.position[1]:g}, {n.position[2]:g})"
                        for n in node_list
                    ],
                    hoverinfo="text",
                ),
                row=row, col=2,
            )
        grid = dict(
            dtick=dtick, tick0=0, showgrid=True, gridcolor="rgba(0,0,0,0.10)",
            zeroline=True, zerolinecolor="rgba(0,0,0,0.30)", showline=True,
            linecolor="rgba(0,0,0,0.35)", mirror=True, ticks="outside", constrain="domain",
        )
        xa = fig.layout[f"xaxis{'' if row == 1 else row}"].anchor  # this subplot's y axis id
        fig.update_xaxes(range=rng[h_ax], title_text="x (m)", row=row, col=2, **grid)
        fig.update_yaxes(
            range=rng[v_ax], title_text=f"{'yz'[v_ax - 1]} (m)", row=row, col=2,
            scaleanchor=xa.replace("y", "x"), scaleratio=1, **grid,
        )

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=20)),
        font=dict(family=viz.FONT_FAMILY, color="#333333"),
        width=WIDTH, height=HEIGHT, paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=10, r=20, t=80, b=40),
        legend=dict(x=0.01, y=0.99, xanchor="left", yanchor="top", bgcolor="rgba(255,255,255,0.8)"),
    )
    return fig, groups


def _frame(points, boxes):
    """Shared framing for all three views: per-axis ranges, the 3-D aspect ratio, and tick spacing.

    `aspectmode='data'` collapses a flat case (case 1 lies on the x-axis) to a sliver that hides its
    markers, so every axis gets at least max(MIN_SPAN_M, MIN_SPAN_FRAC * longest span), centred on
    the content, plus a small margin. The 3-D ratio keeps true proportions, scaled up by ZOOM but
    capped so a tall case still fits its cell."""
    pts = np.vstack([np.asarray(points)] + [np.stack([b.lo, b.hi]) for b in boxes])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = hi - lo
    need = max(MIN_SPAN_M, MIN_SPAN_FRAC * float(span.max()))
    mid = 0.5 * (lo + hi)
    half = 0.5 * np.maximum(span, need) * 1.08  # 8% breathing room so markers aren't on the edge
    rng = [[float(m - h), float(m + h)] for m, h in zip(mid, half)]
    ratio = 2 * half / (2 * half).max()
    w = 0.87 * (ratio[0] + ratio[1])
    h = ratio[2] + 0.5 * (ratio[0] + ratio[1])
    ratio = ratio * min(ZOOM, FIT_W / w, FIT_H / h)
    # 1 m ticks crowd a 20 m case into an unreadable smear: coarser ticks for bigger cases.
    big = float(2 * half.max())
    dtick = 1 if big <= 9 else 2 if big <= 16 else 5
    return rng, ratio, dtick


def setup_name(n: int, ext: str) -> str:
    return f"setup_case_{n:03d}.{ext}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", nargs="*", type=int, help="case numbers (default: all 1-18)")
    ap.add_argument("--html", action="store_true", help="also write the interactive HTML files")
    ap.add_argument(
        "--attachments", default=ATTACHMENTS_PREFIX,
        help="link prefix for the images in setup.md",
    )
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    images = []
    for n, title, sinks_xyz, obstacles in all_cases():
        if args.cases and n not in args.cases:
            continue
        fig = problem_figure(title, sinks_xyz, obstacles)
        fig.write_image(str(OUT_DIR / setup_name(n, "png")), scale=PNG_SCALE)
        if args.html:
            fig.update_layout(width=None, height=None, autosize=True)  # fill the iframe
            fig.write_html(
                str(OUT_DIR / setup_name(n, "html")), include_plotlyjs="cdn", full_html=True,
                default_width="100%", default_height="100%",
            )
        images.append(f"![{title}]({args.attachments.rstrip('/')}/{setup_name(n, 'png')})")
        print(f"  case {n:>2}: {title}")
    if not args.cases:
        # One foldable callout; a bare ">" line between images gives each its own paragraph
        # (without it they render inline, side by side).
        lines = ["> [!note]- Test cases (click to expand)"]
        for i, img in enumerate(images):
            lines += ([">"] if i else []) + [f"> {img}"]
        (BLOG / "setup.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n-> {OUT_DIR}")


if __name__ == "__main__":
    main()

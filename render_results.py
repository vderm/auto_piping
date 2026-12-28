"""Blog-ready RESULTS per case: one interactive figure with a button per routing method, plus a
paste-ready markdown file of foldable callouts (metrics table + embedded figure per case).

Why one figure with buttons (not five plots side by side like demo_output/compare): browsers cap
live WebGL contexts at ~16 per page, and every 3-D plot is one. 14 cases x 5 methods = 70 would
blank out most of the page. One scene per case, switching methods with buttons, costs one context
per case — and the shortcode below also loads a case's figure only when its callout is opened and
unloads it when closed. Switching keeps the camera, which is what you want for comparing.

Each figure uses the same three-view layout as the setup images (render_problems.py): isometric,
top view (XY), side view (XZ). Pipes are coloured by DN after sizing, like the compare pages.

Outputs (under demo_output/blog/):
    attachments/results_case_NNN.html   the interactive figures, next to the setup_case_NNN.png
                                         images (link prefix: render_problems.ATTACHMENTS_PREFIX)
    results.md                          summary table + one foldable callout per case, to paste
    layouts/shortcodes/plot.html        Hugo iframe shortcode (load on open), copy into the site
    layouts/_default/_markup/render-blockquote.html   Obsidian callouts -> <details>, same

The plot shortcode's `src` is the attachments prefix; Hugo resolves it with relURL, so the export must
publish the attachments folder at that same path (e.g. under static/), as .html files can't
live in a page bundle (Hugo treats them as content and fails the build).

The metrics tables come from demo_output/compare/metrics.csv (run compare_methods.py first), so
they match the compare page number for number; the geometry is re-solved (deterministic).

Run:
    uv run python render_results.py
    uv run python render_results.py --cases 14 18
    uv run python render_results.py --attachments some/site/folder
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

import plotly.graph_objects as go  # noqa: E402
import plotly.io as pio  # noqa: E402
from plotly.offline import get_plotlyjs_version  # noqa: E402

import compare_methods as cm  # noqa: E402
import render_problems as rp  # noqa: E402
import route_simple_visualization as viz  # noqa: E402
from routing import Node  # noqa: E402

BLOG = rp.BLOG
FIG_DIR = rp.OUT_DIR  # demo_output/blog/attachments — shared with the setup images
EMBED_ZOOM = 0.78  # the isometric's zoom was tuned for the 1500 x 820 setup images; an iframe is smaller
DEFAULT_METHOD = "hierarchical"  # the button selected when a figure opens
SHORT = {
    "continuous": "Continuous",
    "stage1": "Stage 1",
    "steiner": "Steiner",
    "bend_aware": "Bend-aware",
    "hierarchical": "Hierarchical",
}

SHORTCODE = """{{- /* Interactive Plotly embed (render_results.py). Inside a collapsed callout the iframe
       loads when the callout opens and unloads when it closes, freeing its WebGL context:
       browsers cap ~16 live 3-D plots per page. Outside a callout it loads with the page.
       Sized by aspect ratio so it scales with the column: ratio="1270 / 1030" (default);
       height="640" instead fixes the height in px. */ -}}
{{- $style := "border:0;width:100%;" -}}
{{- with .Get "height" }}{{ $style = printf "%sheight:%spx;" $style . }}
{{- else }}{{ $style = printf "%saspect-ratio:%s;" $style (.Get "ratio" | default "1270 / 1030") }}{{ end -}}
<iframe data-src="{{ .Get "src" | relURL }}" title="{{ .Get "title" }}" style="{{ $style | safeCSS }}"
        loading="lazy"></iframe>
{{- if not (.Page.Store.Get "plotEmbedJS") }}{{ .Page.Store.Set "plotEmbedJS" true }}
<script>
(function () {
  function load(f) { if (!f.getAttribute("src") || f.getAttribute("src") === "about:blank") f.src = f.dataset.src; }
  document.addEventListener("toggle", function (e) {
    var d = e.target;
    if (d.tagName !== "DETAILS") return;
    d.querySelectorAll("iframe[data-src]").forEach(function (f) { d.open ? load(f) : (f.src = "about:blank"); });
  }, true);
  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll("iframe[data-src]").forEach(function (f) {
      var d = f.closest("details"); if (!d || d.open) load(f);
    });
  });
})();
</script>
{{- end }}
"""

RENDER_BLOCKQUOTE = """{{- /* Obsidian callouts: "> [!type] Title" -> box; "> [!type]- Title" -> collapsed <details>;
       "> [!type]+ Title" -> open <details>. Plain "> quote" is unchanged. Needs Hugo >= 0.134. */ -}}
{{- if eq .Type "alert" -}}
  {{- $title := or .AlertTitle (.AlertType | title) -}}
  {{- if .AlertSign -}}
<details class="callout callout-{{ .AlertType }}"{{ if eq .AlertSign "+" }} open{{ end }}>
  <summary>{{ $title }}</summary>
  {{ .Text }}
</details>
  {{- else -}}
<div class="callout callout-{{ .AlertType }}"><p class="callout-title">{{ $title }}</p>{{ .Text }}</div>
  {{- end -}}
{{- else -}}
<blockquote>{{ .Text }}</blockquote>
{{- end -}}
"""


def _pipe_layer(tree, method_key: str) -> dict:
    """One method's routed pipes as trace lists for the three views, coloured/widened by DN."""
    colors = viz.dn_color_map("cold_water")
    by_dn: dict[int, list] = {}
    for e in tree.edges:
        dn = viz._dn_of_route(e)
        if dn is not None:
            by_dn.setdefault(dn, []).append([n.position for n in e.nodes])
    layer: dict = {"iso": [], "top": [], "side": []}
    for dn in sorted(by_dn):
        polys = by_dn[dn]

        def coords(ax):
            out: list = []
            for poly in polys:
                out += [float(p[ax]) for p in poly] + [None]
            return out

        line = dict(color=colors[dn], width=viz._dn_width(dn))
        layer["iso"].append(go.Scatter3d(
            x=coords(0), y=coords(1), z=coords(2), mode="lines", name=f"DN{dn}",
            legendgroup=f"{method_key}-DN{dn}", line=line, hoverinfo="name", connectgaps=False,
        ))
        thin = dict(color=colors[dn], width=max(2.0, viz._dn_width(dn) / 3))
        for key, v_ax in (("top", 1), ("side", 2)):
            layer[key].append(go.Scatter(
                x=coords(0), y=coords(v_ax), mode="lines", name=f"DN{dn}", showlegend=False,
                legendgroup=f"{method_key}-DN{dn}", line=thin, hoverinfo="name",
                connectgaps=False,
            ))
    return layer


def _headline(mk: str, m: dict) -> str:
    """The selected method's one-line summary (HTML-safe; the obstacle warning is bold)."""
    label = html.escape(cm.METHODS[mk][0])
    if "error" in m:
        return f"{label}: failed ({html.escape(m['error'])})"
    if not m:
        return label
    hit = " · <b>cuts through an obstacle</b>" if not m["collision_free"] else ""
    return (
        f"{label}: {m['length_m']:.2f} m · {m['elbows']} elbows · {m['tees']} tees · "
        f"score {m['score']:.2f} · max {m['turns_max']} turns/path{hit}"
    )


def results_figure(title, sinks_xyz, obstacles, solved: dict, metrics: dict):
    """Three views of one case with every method's pipes as a toggleable layer.

    Returns (fig, views, active): `views` = [(button label, trace visibility list, headline HTML)]
    per method, `active` = index shown first (its visibility is already applied to `fig`). The title
    and the method buttons are NOT in the Plotly figure: they are HTML above it (see `_write_embed`),
    because Plotly can't style an active button and shares one top strip between title and buttons."""
    source = Node([0, 0, 0], "source", name="source")
    sinks = [Node(p, "sink", name=f"sink {i + 1}") for i, p in enumerate(sinks_xyz)]
    keys = [mk for mk in cm.METHODS if solved.get(mk) is not None]
    layers = [_pipe_layer(solved[mk], mk) for mk in keys]
    extra = [n.position for mk in keys for e in solved[mk].edges for n in e.nodes]
    fig, groups = rp.three_view(
        title, source, sinks, rp.visible_boxes(obstacles), layers=layers, extra_points=extra,
        zoom=EMBED_ZOOM, vspace=0.15,
    )
    n = len(fig.data)
    in_layer = {i: k for k, g in enumerate(groups) for i in g}

    def visible(k: int) -> list[bool]:
        return [in_layer.get(i, k) == k for i in range(n)]

    views = [(SHORT[mk], visible(k), _headline(mk, metrics.get(mk, {}))) for k, mk in enumerate(keys)]
    active = keys.index(DEFAULT_METHOD) if DEFAULT_METHOD in keys else len(keys) - 1
    for i, vis in enumerate(views[active][1]):
        fig.data[i].visible = vis
    fig.update_layout(
        width=None, height=None, autosize=True, title=None,
        font=dict(size=11), margin=dict(l=6, r=10, t=36, b=30),
        legend=dict(font=dict(size=10), tracegroupgap=2, itemsizing="constant"),
    )
    return fig, views, active


EMBED_CSS = """
html, body { margin: 0; height: 100%; overflow: hidden; background: #fff; }
body { display: flex; flex-direction: column; font-family: FONT; color: #333; }
.headline { font-size: 16px; text-align: center; padding: 10px 12px 6px; }
.methods { display: flex; flex-wrap: wrap; gap: 6px; padding: 0 10px 4px; }
.methods button { font: inherit; font-size: 13px; padding: 5px 12px; cursor: pointer;
  background: #fff; color: #333; border: 1px solid #d1d5db; border-radius: 4px; }
.methods button:hover { background: #f9fafb; }
.methods button.active { background: #e5e7eb; font-weight: 700; border-color: #9ca3af; }
.plot { flex: 1; min-height: 0; }
.plot > div, .plot .plotly-graph-div { height: 100%; }
"""

EMBED_JS = """
(function () {
  var views = VIEWS, gd = document.getElementById("plot");
  var head = document.querySelector(".headline");
  var btns = document.querySelectorAll(".methods button");
  function show(k) {
    Plotly.restyle(gd, { visible: views[k].visible });
    head.innerHTML = views[k].headline;
    btns.forEach(function (b, i) {
      b.classList.toggle("active", i === k);
      b.setAttribute("aria-pressed", i === k ? "true" : "false");
    });
  }
  btns.forEach(function (b, i) { b.addEventListener("click", function () { show(i); }); });
})();
"""


def _write_embed(fig, views, active: int, title: str, path: Path) -> None:
    """A standalone page: headline (HTML, 16px like the subplot titles), a row of method buttons
    (white; selected = grey + bold), then the Plotly figure filling the rest of the iframe."""
    plot_div = pio.to_html(
        fig, include_plotlyjs=False, full_html=False, div_id="plot",
        default_width="100%", default_height="100%",
        config={"responsive": True, "displaylogo": False},
    )
    buttons = "".join(
        f'<button type="button"{' class="active"' if k == active else ""} '
        f'aria-pressed="{"true" if k == active else "false"}">{html.escape(label)}</button>'
        for k, (label, _vis, _h) in enumerate(views)
    )
    data = json.dumps([{"visible": vis, "headline": head} for _l, vis, head in views])
    page = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{html.escape(title)}</title>"
        f"<script src='https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js'></script>"
        f"<style>{EMBED_CSS.replace('FONT', viz.FONT_FAMILY)}</style></head><body>"
        f"<div class='headline'>{views[active][2]}</div>"
        f"<div class='methods' role='group' aria-label='Routing method'>{buttons}</div>"
        f"<div class='plot'>{plot_div}</div>"
        f"<script>{EMBED_JS.replace('VIEWS', data)}</script></body></html>"
    )
    path.write_text(page, encoding="utf-8")


def results_name(n: int) -> str:
    return f"results_case_{n:03d}.html"


def _callout(n: int, title: str, table_md: str, attachments: str) -> str:
    body = [table_md, "", (
        f'{{{{< plot src="{attachments.rstrip("/")}/{results_name(n)}" '
        f'title="Case {n}: routed layouts per method" >}}}}'
    )]
    lines = [f"> [!note]- {title}"] + [f"> {ln}".rstrip() for ln in "\n".join(body).split("\n")]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", nargs="*", help="case numbers (default: all multi-sink, 5-18)")
    ap.add_argument(
        "--attachments", default=rp.ATTACHMENTS_PREFIX,
        help="iframe src prefix for the figures in results.md",
    )
    args = ap.parse_args()

    csv_path = cm.OUT_DIR / "metrics.csv"
    if not csv_path.exists():
        sys.exit("demo_output/compare/metrics.csv missing: run `uv run python compare_methods.py`")
    table_rows = {n: rows for n, _t, rows in cm._load_csv(csv_path)}

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    (BLOG / "layouts" / "shortcodes").mkdir(parents=True, exist_ok=True)
    (BLOG / "layouts" / "_default" / "_markup").mkdir(parents=True, exist_ok=True)
    (BLOG / "layouts" / "shortcodes" / "plot.html").write_text(SHORTCODE, encoding="utf-8")
    (BLOG / "layouts" / "_default" / "_markup" / "render-blockquote.html").write_text(
        RENDER_BLOCKQUOTE, encoding="utf-8"
    )

    callouts = []
    for title, sinks_xyz, obstacles in cm._cases(args.cases):
        n = int(title.split(".")[0])
        solved = {}
        for mk in cm.METHODS:
            tree, _m = cm._run(mk, sinks_xyz, obstacles)
            if tree is not None:
                cm._size(tree)
            solved[mk] = tree
        rows = table_rows.get(n) or {}
        fig, views, active = results_figure(title, sinks_xyz, obstacles, solved, rows)
        _write_embed(fig, views, active, title, FIG_DIR / results_name(n))
        callouts.append(_callout(n, title, cm._case_markdown(rows), args.attachments))
        print(f"  case {n:>2}: {title}")

    if not args.cases:
        results = cm._load_csv(csv_path)
        md = [
            "<!-- generated by render_results.py — tables from demo_output/compare/metrics.csv -->",
            "",
            cm._summary_markdown(results),
            "",
            "\n\n".join(callouts),
            "",
        ]
        (BLOG / "results.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n-> {BLOG}")


if __name__ == "__main__":
    main()

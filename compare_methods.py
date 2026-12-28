"""Side-by-side comparison of every routing method on every multi-sink /tests case.

Methods (all route the same source/sinks/obstacles; all scored with the same objective):
    continuous   `solve_tree`        JAX, one shared manifold, NO obstacle support (expect hits)
    stage1       `stage_draft`       sequential A* on the Hanan grid, picked by raw length
    steiner      `solve_steiner`     Stage 1 + Stage 2 corridor merge  (the shipped pipeline)
    bend_aware   `solve_bend_aware`  elbows priced inside A*, Prim growth (+ Stage 2)   [option B]
    hierarchical `solve_hierarchical` main -> wall runner -> stubs (+ Stage 2)          [option C]

Outputs (under demo_output/compare/):
    index.html      one summary table: every case x method, best per column highlighted, links
    case_NNN.html   one page per case: metrics table + one 3-D plot per method, side by side
    metrics.csv     the raw numbers
    tables.md       the index.html tables as markdown (the results tables in the blog post)
Each case gets its own page because browsers cap WebGL contexts (~16 3-D plots per page).

Run:
    uv run python compare_methods.py                 # all methods, all multi-sink cases
    uv run python compare_methods.py --cases 14 18   # just some cases
    uv run python compare_methods.py --methods steiner hierarchical
    uv run python compare_methods.py --from-csv      # rebuild index.html + tables.md, no solving
Runtimes are a single wall-clock run (the JAX solver's first call includes jit compile time).
"""

from __future__ import annotations

import argparse
import csv
import html
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import plotly.io as pio  # noqa: E402
from plotly.offline import get_plotlyjs_version  # noqa: E402

import route_simple_visualization as viz  # noqa: E402
from routing import Node, RoutingProblem, solve_steiner, solve_tree, stage_draft  # noqa: E402
from routing.hierarchical import solve_bend_aware, solve_hierarchical  # noqa: E402
from routing.metrics import tree_metrics  # noqa: E402
from sizing import size_tree  # noqa: E402
from test_routing import OBSTACLE_CASES, SLAB_CASES, TREE_CASES  # noqa: E402

OUT_DIR = ROOT / "demo_output" / "compare"
FLOW_PER_TERMINAL = 0.0005  # m^3/s per sink — only to colour pipes by DN in the plots
FALLBACK_DIAMETER = 0.02
# Boxes hidden from the PLOTS only (still routed against): a translucent floor/ceiling slab over
# the whole corridor case washes the view out.
HIDE_IN_PLOT = {"floor", "ceiling"}


def _stage1(source, sinks, obstacles):
    problem = RoutingProblem(source=source, sinks=list(sinks), obstacles=tuple(obstacles))
    return stage_draft(problem).to_tree(problem)


METHODS = {
    "continuous": ("Continuous (JAX, 1 manifold)", lambda s, k, o: solve_tree(s, k)),
    "stage1": ("Stage 1 (A* draft)", _stage1),
    "steiner": ("Steiner (Stage 1+2, shipped)", lambda s, k, o: solve_steiner(s, k, obstacles=o)),
    "bend_aware": ("Bend-aware A* (B)", lambda s, k, o: solve_bend_aware(s, k, obstacles=o)),
    "hierarchical": ("Hierarchical (C)", lambda s, k, o: solve_hierarchical(s, k, obstacles=o)),
}

# (column label, metric key, format, lower-is-better?) — what the tables show.
COLUMNS = [
    ("time s", "time_s", "{:.2f}", True),
    ("length m", "length_m", "{:.2f}", True),
    ("elbows", "elbows", "{:d}", True),
    ("tees", "tees", "{:d}", True),
    ("score", "score", "{:.2f}", True),
    ("turns/path (mean)", "turns_mean", "{:.2f}", True),
    ("turns/path (max)", "turns_max", "{:d}", True),
    ("z levels", "z_levels", "{:d}", True),
    ("horiz. tap m", "horizontal_tap_m", "{:.2f}", True),
    ("% over LB", "lb_gap_pct", "{:.1f}", True),
    ("clear", "collision_free", "{}", None),
]


def _cases(selected: list[str] | None):
    out = [(t, s, ()) for t, s, _aa in TREE_CASES]
    out += [(t, s, tuple(o)) for t, s, o in OBSTACLE_CASES + SLAB_CASES]
    if selected:
        out = [c for c in out if c[0].split(".")[0] in selected]
    return out


def _size(tree) -> None:
    try:
        size_tree(tree, flow_per_terminal=FLOW_PER_TERMINAL)
    except Exception:  # noqa: BLE001 - a comparison should still render an unsizeable tree
        for e in tree.edges:
            for seg in e.segments:
                seg.diameter = FALLBACK_DIAMETER


def _run(method_key, sinks_xyz, obstacles):
    source = Node([0, 0, 0], "source")
    sinks = [Node(p, "sink") for p in sinks_xyz]
    fn = METHODS[method_key][1]
    t0 = time.perf_counter()
    try:
        tree = fn(source, sinks, obstacles)
    except Exception as exc:  # noqa: BLE001 - record the failure, keep comparing
        return None, {"time_s": time.perf_counter() - t0, "error": f"{type(exc).__name__}: {exc}"}
    dt = time.perf_counter() - t0
    m = tree_metrics(tree, obstacles)
    m["time_s"] = dt
    return tree, m


def _w(label: str) -> int:
    """Console column width: wide enough for the header plus a gap."""
    return max(9, len(label) + 2)


def _fmt(m: dict, key: str, fmt: str) -> str:
    if "error" in m:
        return "error" if key != "time_s" else f"{m['time_s']:.2f}"
    v = m[key]
    if key == "collision_free":
        return "yes" if v else "HITS"
    return fmt.format(v)


def _best(rows: dict, key: str):
    vals = [m[key] for m in rows.values() if "error" not in m and m.get("collision_free")]
    return min(vals) if vals else None


def _metrics_table(rows: dict, link: dict | None = None) -> str:
    """HTML table: one row per method, one column per metric; best valid value per column bold."""
    head = "".join(f"<th>{html.escape(c)}</th>" for c, *_ in COLUMNS)
    body = []
    for mk, m in rows.items():
        cells = []
        for _label, key, fmt, lower in COLUMNS:
            txt = _fmt(m, key, fmt)
            cls = ""
            if key == "collision_free" and "error" not in m and not m[key]:
                cls = "bad"
            elif lower and "error" not in m and m.get("collision_free"):
                b = _best(rows, key)
                if b is not None and abs(m[key] - b) < 1e-9:
                    cls = "best"
            cells.append(f'<td class="{cls}">{txt}</td>')
        name = html.escape(METHODS[mk][0])
        body.append(f"<tr><th class='m'>{name}</th>{''.join(cells)}</tr>")
    return f"<table><tr><th></th>{head}</tr>{''.join(body)}</table>"


STYLE = """
:root{--bg:#fafafa;--card:#fff;--line:#e5e5e5;--ink:#222;--muted:#666;--best:#e6f4ea;--bad:#fde8e8}
body{margin:0;padding:16px;font-family:Inter,system-ui,sans-serif;background:var(--bg);color:var(--ink)}
h1{font-size:20px} h2{font-size:16px;margin:24px 0 8px} p{color:var(--muted);max-width:960px}
table{border-collapse:collapse;background:var(--card);font-size:13px;margin:8px 0 16px}
th,td{border:1px solid var(--line);padding:4px 8px;text-align:right;white-space:nowrap}
th.m{text-align:left} td.best{background:var(--best);font-weight:600} td.bad{background:var(--bad)}
.wrap{overflow-x:auto} .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:4px}
.err{color:#b00;padding:24px} a{color:#1a5fb4}
"""

LEGEND = (
    "<p><b>Reading the metrics.</b> <i>score</i> = length + 0.3·(elbows+tees) + 0.3·horizontal tap "
    "(the shared objective). <i>turns/path</i> counts direction changes along each source→sink path, "
    "including turns taken at a tee: that's the snaking measure. <i>z levels</i> = distinct "
    "elevations carrying horizontal pipe. <i>% over LB</i> is against the free-space bounding-box "
    "bound, so obstacle cases sit above it legitimately. Green = best among collision-free methods; "
    "red = cuts through an obstacle. Times are one wall-clock run (JAX includes jit compile).</p>"
)


def _case_page(n: int, title: str, rows: dict, figs: dict) -> str:
    cards = []
    for mk, fig in figs.items():
        if fig is None:
            err = html.escape(rows[mk].get("error", "failed"))
            cards.append(f"<div class='card'><div class='err'>{METHODS[mk][0]}: {err}</div></div>")
            continue
        div = pio.to_html(
            fig, include_plotlyjs=False, full_html=False,
            default_width="100%", default_height="520px",
        )
        cards.append(f"<div class='card'>{div}</div>")
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Case {n} comparison</title>"
        f"<script src='https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js'></script>"
        f"<style>{STYLE}</style></head><body>"
        f"<p><a href='index.html'>← all cases</a></p><h1>{html.escape(title)}</h1>"
        f"<div class='wrap'>{_metrics_table(rows)}</div>{LEGEND}"
        f"<div class='grid'>{''.join(cards)}</div></body></html>"
    )


SUMMARY_HEADERS = [
    "collision-free cases", "total time s", "total length m (valid)",
    "total fittings (valid)", "worst turns/path",
]


def _totals(results: list) -> dict:
    """Per-method totals across cases. Length/fittings/turns sum only collision-free cases."""
    present = {k for _, _, r in results for k in r}
    totals = {}
    for mk in METHODS:
        if mk not in present:
            continue
        vals = [r[mk] for _, _, r in results if mk in r]
        ok = [m for m in vals if "error" not in m and m["collision_free"]]
        totals[mk] = {
            "cases": len(vals),
            "valid": len(ok),
            "time_s": sum(m["time_s"] for m in vals),
            "length_m": sum(m["length_m"] for m in ok),
            "fittings": sum(m["fittings"] for m in ok),
            "turns_max": max((m["turns_max"] for m in ok), default=0),
        }
    return totals


def _markdown(results: list) -> str:
    """The SAME tables as index.html, as GitHub markdown: the summary, then one table per case with
    the same columns and the same 'best among collision-free' rule (bold here, green there)."""
    out = ["| Method | " + " | ".join(SUMMARY_HEADERS) + " |", "|---" * 6 + "|"]
    for mk, t in _totals(results).items():
        out.append(
            f"| {METHODS[mk][0]} | {t['valid']}/{t['cases']} | {t['time_s']:.2f} | "
            f"{t['length_m']:.2f} | {t['fittings']} | {t['turns_max']} |"
        )
    for n, title, rows in results:
        out += ["", f"**{title}**", "", _case_markdown(rows)]
    return "\n".join(out) + "\n"


def _summary_markdown(results: list) -> str:
    """Just the cross-case summary table (the first table of `_markdown`)."""
    return _markdown(results).split("\n\n", 1)[0]


def _case_markdown(rows: dict) -> str:
    """One case's metrics table (method x metric), best collision-free value per column in bold."""
    out = ["| Method | " + " | ".join(c for c, *_ in COLUMNS) + " |"]
    out.append("|---" * (len(COLUMNS) + 1) + "|")
    for mk, m in rows.items():
        cells = []
        for _label, key, fmt, lower in COLUMNS:
            txt = _fmt(m, key, fmt)
            if key == "collision_free" and "error" not in m and not m[key]:
                txt = "**HITS**"
            elif lower and "error" not in m and m.get("collision_free"):
                b = _best(rows, key)
                if b is not None and abs(m[key] - b) < 1e-9:
                    txt = f"**{txt}**"
            cells.append(txt)
        out.append(f"| {METHODS[mk][0]} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def _load_csv(path: Path) -> list:
    """Rebuild `results` from metrics.csv (so tables can be regenerated without re-solving)."""
    ints = {"elbows", "tees", "fittings", "turns_max", "z_levels"}
    results: dict = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m: dict = {"time_s": float(r["time_s"])}
            if r.get("error"):
                m["error"] = r["error"]
            else:
                for _c, key, *_ in COLUMNS:
                    if key in ("time_s", "collision_free"):
                        continue
                    m[key] = int(r[key]) if key in ints else float(r[key])
                m["fittings"] = int(r["fittings"])
                m["collision_free"] = r["collision_free"] == "True"
            n = int(r["case"])
            results.setdefault(n, (n, r["title"], {}))[2][r["method"]] = m
    return [results[n] for n in sorted(results)]


def _index_page(results: list) -> str:
    """Summary: for each case, the per-method metrics table, with a link to the plots."""
    blocks = []
    for n, title, rows in results:
        blocks.append(
            f"<h2><a href='case_{n:03d}.html'>{html.escape(title)}</a></h2>"
            f"<div class='wrap'>{_metrics_table(rows)}</div>"
        )
    rows = "".join(
        f"<tr><th class='m'>{html.escape(METHODS[mk][0])}</th><td>{t['valid']}/{t['cases']}</td>"
        f"<td>{t['time_s']:.2f}</td><td>{t['length_m']:.2f}</td><td>{t['fittings']}</td>"
        f"<td>{t['turns_max']}</td></tr>"
        for mk, t in _totals(results).items()
    )
    summary = (
        "<table><tr><th></th>" + "".join(f"<th>{h}</th>" for h in SUMMARY_HEADERS) + "</tr>"
        f"{rows}</table><p>Totals sum only each method's collision-free cases, so compare length "
        "and fittings between methods with the same valid count.</p>"
    )
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Routing methods compared</title><style>{STYLE}</style></head><body>"
        "<h1>Routing methods compared</h1>" + summary + LEGEND + "".join(blocks) + "</body></html>"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", nargs="*", help="case numbers to run (default: all multi-sink)")
    ap.add_argument("--methods", nargs="*", choices=list(METHODS), help="methods (default: all)")
    ap.add_argument("--no-html", action="store_true", help="print the table only")
    ap.add_argument(
        "--from-csv", action="store_true",
        help="don't solve: rebuild index.html + tables.md from the existing metrics.csv",
    )
    args = ap.parse_args()
    methods = args.methods or list(METHODS)
    if args.from_csv:
        results = _load_csv(OUT_DIR / "metrics.csv")
        (OUT_DIR / "index.html").write_text(_index_page(results), "utf-8")
        (OUT_DIR / "tables.md").write_text(_markdown(results), "utf-8")
        print(f"Rebuilt {OUT_DIR / 'index.html'} and {OUT_DIR / 'tables.md'} from metrics.csv")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results, csv_rows = [], []
    for title, sinks_xyz, obstacles in _cases(args.cases):
        n = int(title.split(".")[0])
        print(f"\n### {title}")
        print(f"  {'method':<30}" + "".join(f"{c:>{_w(c)}}" for c, *_ in COLUMNS[:9]))
        rows, figs = {}, {}
        shown = tuple(b for b in obstacles if (b.name or "") not in HIDE_IN_PLOT)
        for mk in methods:
            tree, m = _run(mk, sinks_xyz, obstacles)
            rows[mk] = m
            print(f"  {METHODS[mk][0]:<30}" + "".join(
                f"{_fmt(m, key, fmt):>{_w(c)}}" for c, key, fmt, _l in COLUMNS[:9]
            ) + ("" if "error" in m or m["collision_free"] else "   HITS OBSTACLE"))
            csv_rows.append({"case": n, "title": title, "method": mk, **m})
            if tree is not None and not args.no_html:
                _size(tree)
                figs[mk] = viz.case_figure(tree, METHODS[mk][0], obstacles=shown)
            else:
                figs[mk] = None
        results.append((n, title, rows))
        if not args.no_html:
            (OUT_DIR / f"case_{n:03d}.html").write_text(_case_page(n, title, rows, figs), "utf-8")

    keys = ["case", "title", "method", "time_s"] + [k for _c, k, *_ in COLUMNS if k != "time_s"]
    keys += ["fittings", "error"]
    with open(OUT_DIR / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(csv_rows)
    (OUT_DIR / "tables.md").write_text(_markdown(results), "utf-8")
    if not args.no_html:
        (OUT_DIR / "index.html").write_text(_index_page(results), "utf-8")
        print(f"\nComparison pages -> {OUT_DIR / 'index.html'}")
    print(f"Metrics CSV      -> {OUT_DIR / 'metrics.csv'}")
    print(f"Markdown tables  -> {OUT_DIR / 'tables.md'}  (same tables as index.html)")


if __name__ == "__main__":
    main()

# auto-piping

Automatic layout of pipe centrelines for building services. Given one source, a set of fixtures (sinks) and box obstacles (walls, slabs with openings), it finds a Manhattan pipe network that is short, uses few fittings and looks like what a designer would draw: a plumb riser, one straight runner per wet wall per storey, and short vertical drops to each fixture.

The problem is an obstacle-avoiding rectilinear Steiner tree, solved on a 3-D Hanan grid. Five approaches were tried, from a continuous JAX optimizer to a hierarchical grid router. All are compared on 18 progressively harder test cases.

This is the code behind the blog post *Automated Piping and Ducting: a Concept*, which walks through each approach, why it was kept or dropped, and the full results.

Scope: cold-water supply only, centrelines only (no pipe radius or clearances). Sizing is a simple velocity-band pass. Hot water, recirculation, drainage/vent and ducts are future work.

## Methods

| Solver | Module | Idea |
|---|---|---|
| `solve_tree` | `routing/continuous.py` | JAX + L-BFGS-B, one shared manifold, soft axis alignment. No obstacles. Reference only. |
| `stage_draft` | `routing/stage_draft.py` | Sequential A* on a generalized Hanan grid; tries every sink order (N ≤ 6). |
| `solve_steiner` | `routing/pipeline.py` | `stage_draft` + corridor merge (`stage_relax.py`). Length-only baseline. |
| `solve_bend_aware` | `routing/hierarchical.py` | Elbows priced inside A*, Prim-style growth. Ablation of the next one. |
| `solve_hierarchical` | `routing/hierarchical.py` | **Recommended.** Trunk → straight runner per fixture group → vertical stubs. |

On the 14 multi-sink cases, `solve_hierarchical` is never longer or worse-scoring than `solve_steiner`. In total it uses 315.0 m of pipe and 89 fittings, against 323.3 m and 125 for `solve_steiner`.

## Setup

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
```

## Usage

```python
import sys; sys.path.insert(0, "src")
from routing import Box, Node
from routing.hierarchical import solve_hierarchical
from routing.metrics import tree_metrics

source = Node([0, 0, 0], kind="source")
sinks = [Node([4, 3, 1.0], kind="sink"), Node([6, 3, 1.2], kind="sink"), Node([8, 3, 1.0], kind="sink")]
wall = Box(lo=[2, -1, -1], hi=[2.2, 2, 3])

tree = solve_hierarchical(source, sinks, obstacles=(wall,))
print(tree_metrics(tree, obstacles=(wall,)))
```

The modules in `src/` import each other by bare name (`from routing import ...`), so put `src/` on the path, as the scripts and tests do.

## Scripts

| Script | Writes |
|---|---|
| `uv run python compare_methods.py` | `demo_output/compare/`: an index page, a page per case with every method's 3-D plot, `metrics.csv`, `tables.md` |
| `uv run python render_problems.py` | `demo_output/blog/attachments/setup_case_NNN.png`: the problem setup per case |
| `uv run python render_results.py` | `demo_output/blog/`: an interactive figure per case and paste-ready markdown (run `compare_methods.py` first) |

`demo_output/` is generated and git-ignored. Open `demo_output/compare/index.html` in a browser to explore the results. The test cases are defined in [tests/test_routing.py](tests/test_routing.py) (`SINGLE_CASES`, `TREE_CASES`, `OBSTACLE_CASES`, `SLAB_CASES`), and the scripts read them from there.

## Layout

```
src/routing/            the routing package
  datamodel.py          Node, Segment, Fitting, Route, RouteTree, Box
  problem.py            RoutingProblem, RoutingParams (λ weights)
  grid.py               generalized Hanan grid, obstacle tests
  stage_draft.py        Stage 1: sequential A*
  stage_relax.py        Stage 2: corridor merge
  stage_refine.py       Stage 3: placeholder (no-op)
  pipeline.py           solve_steiner = Stage 1 → 2 → 3
  hierarchical.py       solve_hierarchical, solve_bend_aware, plan_groups
  continuous.py         solve_route, solve_tree (JAX)
  metrics.py, report.py scoring and text summaries
src/sizing.py           velocity-band pipe sizing (DN per segment)
src/route_simple_visualization.py   Plotly 3-D figures
tests/                  test cases 1–18 and their assertions
compare_methods.py      every solver on every case → demo_output/compare/
render_problems.py      problem-setup figures for the blog
render_results.py       per-case result figures for the blog
```

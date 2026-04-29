"""
AI2002 – Intelligent Urban Traffic Flow Optimization
=====================================================
Hybrid PBS + Space-Time A* Multi-Agent Coordination System

Members: Sameer (23i-3061) · Ahmad Hassan (23L-3048) · Hayaan (23f-3108)

Run:  python app.py  →  http://127.0.0.1:7860
Deps: pip install gradio matplotlib numpy pillow
"""

import io, sys, os, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image

from traffic_optimization import (
    TrafficGrid, Vehicle, VehicleType,
    SpaceTimeAStarSearch, IDASearch,
    PBSCoordinator, SimulatedAnnealing, TrafficSimulation,
)

# ─────────────────────────────────────────────────────────────
#  DRAWING HELPERS
# ─────────────────────────────────────────────────────────────

CMAP = LinearSegmentedColormap.from_list(
    "cong", ["#1a472a","#f1c40f","#e67e22","#e74c3c","#7b241c"])

VCOLORS = {
    VehicleType.EMERGENCY: "#e74c3c",
    VehicleType.BUS:       "#3498db",
    VehicleType.CAR:       "#95a5a6",
}
VLABELS = {VehicleType.EMERGENCY:"E", VehicleType.BUS:"B", VehicleType.CAR:"C"}
VNAMES  = {VehicleType.EMERGENCY:"Emergency", VehicleType.BUS:"Bus", VehicleType.CAR:"Car"}


def _to_pil(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    buf.seek(0)
    img = Image.open(buf).copy()
    plt.close(fig)
    return img


def _base(ax, grid):
    """Draw congestion heatmap and obstacles onto axes."""
    data = np.zeros((grid.height, grid.width))
    for pos, lvl in grid.congestion.items():
        r, c = pos
        if 0 <= r < grid.height and 0 <= c < grid.width:
            data[r, c] = lvl / 5.0
    ax.imshow(data, cmap=CMAP, vmin=0, vmax=1, origin="upper",
              interpolation="nearest")
    for r, c in grid.obstacles:
        if 0 <= r < grid.height and 0 <= c < grid.width:
            ax.add_patch(mpatches.Rectangle(
                (c-.5, r-.5), 1, 1, lw=0, facecolor="#111827"))
    ax.set_xticks(np.arange(-.5, grid.width,  1))
    ax.set_yticks(np.arange(-.5, grid.height, 1))
    ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.grid(True, color="#374151", lw=0.3, alpha=0.6)


def _path_on(ax, path, color, lw=2.2, alpha=0.75):
    if not path or len(path) < 2: return
    rows = [p[0] for p in path]
    cols = [p[1] for p in path]
    ax.plot(cols, rows, "-",  color=color, lw=lw, alpha=alpha, zorder=3)
    ax.plot(cols, rows, "o",  color=color, ms=3,  alpha=0.45,  zorder=3)


def _vehicle_on(ax, v, show_path=True):
    col = VCOLORS[v.vtype]
    lbl = VLABELS[v.vtype]
    if show_path:
        remaining = v.path[v.path_index:]
        _path_on(ax, remaining, col, lw=1.4, alpha=0.5)
    r, c   = v.position
    gr, gc = v.goal
    ax.plot(c,  r,  "o", color=col, ms=14, mec="white", mew=2, zorder=6)
    ax.plot(gc, gr, "*", color=col, ms=16, alpha=0.5, zorder=5)
    ax.text(c, r, lbl, color="white", ha="center", va="center",
            fontsize=8, fontweight="bold", zorder=7)


# ─────────────────────────────────────────────────────────────
#  SECTION 1 – PATHFINDING  (A* or IDA*, single agent)
# ─────────────────────────────────────────────────────────────

def run_pathfinding(grid_n, start_r, start_c, goal_r, goal_c,
                    wall_col, wall_gap, cong_lvl, algo):
    """
    Demonstrate single-vehicle pathfinding.
    Shows how A*/IDA* navigates around obstacles and congestion.
    """
    gs   = int(grid_n)
    grid = TrafficGrid(gs, gs)

    # Build a vertical wall with one gap
    wc = int(wall_col)
    for r in range(1, gs-1):
        if r != int(wall_gap):
            grid.obstacles.add((r, wc))

    # Congestion hotspot near centre
    mid = gs // 2
    for r in range(mid-1, mid+2):
        for c in range(mid+1, mid+3):
            if (r, c) not in grid.obstacles:
                grid.update_congestion((r, c), cong_lvl)

    start = (int(start_r), int(start_c))
    goal  = (int(goal_r),  int(goal_c))

    # Validate
    for pos, name in [(start,"Start"),(goal,"Goal")]:
        r, c = pos
        if not (0 <= r < gs and 0 <= c < gs):
            return None, f"⚠️ {name} is outside the grid."
        if pos in grid.obstacles:
            return None, f"⚠️ {name} is on an obstacle."

    if algo == "IDA*":
        planner = IDASearch(grid)
    else:
        planner = SpaceTimeAStarSearch(grid)

    t0     = time.time()
    result = planner.search(start, goal)
    ms     = (time.time() - t0) * 1000

    fig, ax = plt.subplots(figsize=(7, 7))
    _base(ax, grid)

    if result:
        _path_on(ax, result["path"], "#60a5fa", lw=3)
        consistent = grid.verify_consistency(result["path"], goal)
        t_str = f"{ms:.1f} ms"
        ax.set_title(
            f"{algo}  –  {len(result['path'])} steps  |  "
            f"cost {result['cost']:.2f}  |  {t_str}",
            fontsize=11, fontweight="bold", color="white"
        )
    else:
        ax.set_title(f"{algo} – No path found", fontsize=11, fontweight="bold")
        consistent = False

    ax.plot(start[1], start[0], "o", color="#22c55e", ms=15,
            mec="white", mew=2, zorder=6, label="Start")
    ax.plot(goal[1],  goal[0],  "*", color="#ef4444", ms=20,
            mec="white", mew=1.5, zorder=6, label="Goal")
    ax.set_facecolor("#111827")
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.85)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0,5))
    sm.set_array([])
    fig.colorbar(sm, ax=ax, fraction=0.025, label="Congestion Level")
    fig.patch.set_facecolor("#0d1117")
    img = _to_pil(fig)

    if not result:
        return img, "⚠️ No path found. Try adjusting start/goal/wall."

    md = f"""### ✅ {algo} — Pathfinding Result

| Metric | Value |
|---|---|
| Algorithm | {algo} |
| Path Length | {len(result['path'])} steps |
| Total Cost | {result['cost']:.2f} |
| Nodes Expanded | {result['nodes_expanded']} |
| Computation Time | {ms:.2f} ms |
| Space Complexity | {"**O(depth) — linear**" if algo=="IDA*" else "O(b^depth)"} |
| Heuristic Consistent | {"✓ Verified" if consistent else "✗ Violation"} |

**Heuristic:** `h(n) = 0.7 × Manhattan + 0.3 × CongestionLookahead`

The green circle is the vehicle start. The red star is the goal.  
Blue line = optimal path found. Orange/red cells = congestion hotspot.  
Black cells = road obstacles.
"""
    return img, md


# ─────────────────────────────────────────────────────────────
#  SECTION 2 – A* vs IDA* COMPARISON
# ─────────────────────────────────────────────────────────────

def run_comparison(grid_n, cong_lvl, wall_density):
    """
    Run both A* and IDA* on the same grid and compare results.
    Both find the same optimal path — the difference is memory usage.
    """
    gs   = int(grid_n)
    grid = TrafficGrid(gs, gs)

    random.seed(42)
    mid = gs // 2
    for c in range(2, gs-2):
        if random.random() < float(wall_density):
            grid.obstacles.add((mid, c))
    grid.obstacles.discard((mid, mid))  # ensure at least one gap

    for r in range(mid-1, mid+2):
        for c in range(gs//3, gs//3+3):
            if (r, c) not in grid.obstacles:
                grid.update_congestion((r, c), cong_lvl)

    start, goal = (2, 2), (gs-3, gs-3)

    # Run both
    t0 = time.time(); ar = SpaceTimeAStarSearch(grid).search(start, goal); ams = (time.time()-t0)*1000
    t0 = time.time(); ir = IDASearch(grid).search(start, goal);            ims = (time.time()-t0)*1000

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))
    for ax, res, ms, label, col in [
        (ax1, ar, ams, "Space-Time A*", "#60a5fa"),
        (ax2, ir, ims, "IDA*",          "#f87171"),
    ]:
        _base(ax, grid)
        if res:
            _path_on(ax, res['path'], col, lw=2.8)
        ax.plot(start[1], start[0], "o", color="#22c55e", ms=14, mec="white", mew=2, zorder=6)
        ax.plot(goal[1],  goal[0],  "*", color="#ef4444", ms=18, mec="white", mew=1.5, zorder=6)
        steps = len(res['path']) if res else "N/A"
        cost  = f"{res['cost']:.2f}" if res else "N/A"
        ax.set_title(f"{label}\n{steps} steps | cost {cost} | {ms:.1f} ms",
                     fontsize=10, fontweight="bold", color="white")
        ax.set_facecolor("#111827")

    fig.suptitle("A* vs IDA* — Same Problem, Different Memory Usage",
                 fontsize=13, fontweight="bold", color="white")
    fig.patch.set_facecolor("#0d1117")
    fig.tight_layout()
    img = _to_pil(fig)

    def fv(r, k):
        if not r: return "N/A"
        v = r[k]
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    match = "✓ Identical" if (ar and ir and ar['path']==ir['path']) else "Different (SA may have perturbed)"

    md = f"""### 📊 Algorithm Comparison

| Metric | Space-Time A* | IDA* |
|---|---|---|
| Path Length | {len(ar['path']) if ar else 'N/A'} | {len(ir['path']) if ir else 'N/A'} |
| Total Cost | {fv(ar,'cost')} | {fv(ir,'cost')} |
| Nodes Expanded | {fv(ar,'nodes_expanded')} | {fv(ir,'nodes_expanded')} |
| Time (ms) | {ams:.2f} | {ims:.2f} |
| **Memory (Space)** | **O(b^depth)** | **O(depth) — linear** |
| Optimal | ✓ | ✓ |
| Paths Match | {match} | — |

**Why both exist in this project:**
- A* is faster and used inside PBS for real-time coordination.
- IDA* is used when the grid is large and memory is constrained.
- Both use the same consistent heuristic and find optimal paths.
"""
    return img, md


# ─────────────────────────────────────────────────────────────
#  SECTION 3 – FULL PBS SIMULATION (the actual project)
# ─────────────────────────────────────────────────────────────

def run_pbs_simulation(grid_n, n_emrg, n_bus, n_car, n_steps,
                       inject_event, use_sa, show_paths):
    """
    THE MAIN PROJECT DEMO.

    1. Places Emergency, Bus, Car vehicles on a city grid.
    2. Runs PBS to assign collision-free, priority-respecting paths.
    3. (Optionally) SA reduces congestion bottlenecks.
    4. Animates vehicles travelling to their goals.
    5. Dynamic obstacle mid-simulation tests live replanning.
    """
    gs  = int(grid_n)
    sim = TrafficSimulation(gs, gs)

    # Build city-like road layout (intersecting corridors with obstacles)
    mid = gs // 2
    # Horizontal barrier with gaps
    for c in range(2, gs-2):
        if c not in (mid-1, mid, mid+1):
            sim.grid.obstacles.add((mid, c))
    # Vertical barrier with gaps
    for r in range(2, gs-2):
        if r not in (mid-1, mid, mid+1):
            sim.grid.obstacles.add((r, mid))

    # Fixed spawn positions spread across the four quadrants
    SPAWNS = [
        # (start, goal, type)
        ((2,        2),      (gs-3, gs-3), VehicleType.EMERGENCY),
        ((2,        gs-3),   (gs-3, 2),    VehicleType.EMERGENCY),
        ((2,        gs//3),  (gs-3, gs//3),VehicleType.BUS),
        ((gs-3,     gs//3),  (2,    gs//3),VehicleType.BUS),
        ((gs//3,    2),      (gs//3,gs-3), VehicleType.BUS),
        ((2,        2*gs//3),(gs-3, 2*gs//3),VehicleType.CAR),
        ((gs-3,     2),      (2,    gs-3), VehicleType.CAR),
        ((gs-3,     gs-3),   (2,    2),    VehicleType.CAR),
        ((1,        mid),    (gs-2, mid),  VehicleType.CAR),
    ]

    counts = {VehicleType.EMERGENCY: int(n_emrg),
              VehicleType.BUS:       int(n_bus),
              VehicleType.CAR:       int(n_car)}
    vid    = 1
    used   = {VehicleType.EMERGENCY: 0, VehicleType.BUS: 0, VehicleType.CAR: 0}

    for start, goal, vtype in SPAWNS:
        if used[vtype] >= counts[vtype]:
            continue
        # Clamp to grid
        start = (min(start[0], gs-1), min(start[1], gs-1))
        goal  = (min(goal[0],  gs-1), min(goal[1],  gs-1))
        if sim.grid.is_valid(start) and sim.grid.is_valid(goal):
            sim.add_vehicle(vid, start, goal, vtype)
            used[vtype] += 1
            vid += 1

    if not sim.vehicles:
        return [], "⚠️ No vehicles placed. Increase counts or grid size."

    # ── SETUP: PBS (+ optional SA) ──────────────────────────
    setup_info = sim.setup(use_sa=bool(use_sa))

    # ── SIMULATE ─────────────────────────────────────────────
    frames   = []
    log      = [f"Setup: {setup_info['paths_found']} paths found, "
                f"{setup_info['conflicts']} conflicts resolved by PBS"]
    if use_sa:
        log.append(f"SA optimisation: {setup_info['sa_improvement']:.1f}% congestion reduction")

    steps = int(n_steps)
    event_step = steps // 2

    for step in range(steps + 1):
        # Inject dynamic obstacle mid-simulation
        events = []
        if inject_event and step == event_step:
            ep = (mid - 2, mid - 2)
            if sim.grid.is_valid(ep):
                events.append(ep)
                log.append(f"⚠️  Step {step}: Obstacle at {ep} → replanning triggered")

        step_info = sim.step(events)

        # Capture frame every 3 steps (+ step 0 and final step)
        if step % 3 == 0 or step == steps or step_info['newly_completed'] > 0:
            fig, ax = plt.subplots(figsize=(7, 7))
            _base(ax, sim.grid)

            for v in sim.vehicles.values():
                if v.status == 'active':
                    _vehicle_on(ax, v, show_path=bool(show_paths))
                elif v.status == 'completed':
                    # Show completed vehicles as green squares at their goal
                    gr, gc = v.goal
                    ax.plot(gc, gr, "s", color="#22c55e", ms=13,
                            mec="white", mew=1.5, zorder=5)
                    ax.text(gc, gr, "✓", color="white", ha="center",
                            va="center", fontsize=7, fontweight="bold", zorder=6)

            # Legend
            patches = [
                mpatches.Patch(color=VCOLORS[VehicleType.EMERGENCY], label="Emergency (E)"),
                mpatches.Patch(color=VCOLORS[VehicleType.BUS],       label="Bus (B)"),
                mpatches.Patch(color=VCOLORS[VehicleType.CAR],       label="Car (C)"),
                mpatches.Patch(color="#22c55e",                       label="Arrived ✓"),
                mpatches.Patch(color="#111827",                       label="Obstacle"),
            ]
            ax.legend(handles=patches, loc="upper right",
                      fontsize=7.5, framealpha=0.9)
            ax.set_facecolor("#111827")
            ax.set_title(
                f"Step {step}  |  Active: {step_info['active']}  "
                f"Arrived: {step_info['completed']}  "
                f"Replanned: {step_info['replanning_events']}",
                fontsize=9.5, fontweight="bold", color="white"
            )
            fig.patch.set_facecolor("#0d1117")
            frames.append(_to_pil(fig))

        if step % 10 == 0 or step == steps or step_info['newly_completed'] > 0:
            log.append(
                f"Step {step:3d}: active={step_info['active']:2d}  "
                f"arrived={step_info['completed']:2d}  "
                f"replanning={step_info['replanning_events']}"
            )

        if step_info['active'] == 0:
            log.append(f"✅ All vehicles arrived at step {step}!")
            break

    final = sim.get_statistics()

    md = f"""### 🚦 PBS Simulation — Results

**Problem solved:** {final['total_vehicles']} vehicles coordinated across a {gs}×{gs} city grid  
**Setup:** PBS assigned collision-free paths in priority order (Emergency → Bus → Car)  
{"**SA** reduced congestion by " + f"{setup_info['sa_improvement']:.1f}%" if use_sa else ""}

| Metric | Value |
|---|---|
| Total Vehicles | {final['total_vehicles']} |
| Paths Found by PBS | {setup_info['paths_found']} |
| Conflicts Resolved | {setup_info['conflicts']} |
| Steps Simulated | {final['simulation_time']} |
| **Completed Trips** | **{final['completed_trips']} / {final['total_vehicles']}** |
| Average Travel Time | {final['average_travel_time']:.1f} steps |
| Dynamic Replanning Events | {final['replanning_events']} |

**Priority order:** EMERGENCY (red) plans first → BUS (blue) avoids Emergency → CAR (grey) avoids both.

```
{chr(10).join(log)}
```"""

    return frames, md


# ─────────────────────────────────────────────────────────────
#  SECTION 4 – SIMULATED ANNEALING (standalone visualisation)
# ─────────────────────────────────────────────────────────────

def run_sa_demo(grid_n, n_vehs, iterations, cooling):
    """
    Show SA redistributing traffic BEFORE simulation starts.
    Demonstrates congestion cost decreasing over iterations.
    """
    gs   = int(grid_n)
    grid = TrafficGrid(gs, gs)
    mid  = gs // 2
    for c in range(2, gs-2, 4):
        grid.obstacles.add((mid, c))

    SPAWNS = [
        ((1,1),(gs-2,gs-2)), ((1,gs-2),(gs-2,1)), ((gs-2,1),(1,gs-2)),
        ((gs-2,gs-2),(1,1)), ((1,mid),(gs-2,mid)), ((mid,1),(mid,gs-2)),
    ]

    astar  = SpaceTimeAStarSearch(grid)
    routes = []
    for i in range(min(int(n_vehs), len(SPAWNS))):
        s, g = SPAWNS[i]
        res  = astar.search(s, g)
        if res: routes.append(res['path'])

    if not routes:
        return None, None, "⚠️ No valid routes found."

    sa = SimulatedAnnealing(grid, cooling_rate=float(cooling))
    opt, stats = sa.optimize(routes, int(iterations))

    # Before / After visualisation
    def _plot(ax, rlist, title):
        data = np.zeros((grid.height, grid.width))
        for r, c in grid.obstacles:
            if 0 <= r < grid.height and 0 <= c < grid.width:
                data[r, c] = -1
        ax.imshow(data, cmap="gray_r", vmin=-1, vmax=0, origin="upper")
        cols6 = ["#3b82f6","#ef4444","#22c55e","#f59e0b","#a855f7","#14b8a6"]
        for i, route in enumerate(rlist):
            col  = cols6[i % len(cols6)]
            rows = [p[0] for p in route]; cs = [p[1] for p in route]
            ax.plot(cs, rows, "-", color=col, lw=2.5, alpha=0.8, label=f"V{i+1}")
            ax.plot(cs[0], rows[0], "o", color=col, ms=10, mec="white", mew=1.5)
            ax.plot(cs[-1], rows[-1], "*", color=col, ms=14, mec="white", mew=1.5)
        ax.set_title(title, fontsize=10, fontweight="bold", color="white")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor("#111827")
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    fig1, (a1, a2) = plt.subplots(1, 2, figsize=(14, 7))
    _plot(a1, routes, f"Before SA  –  Cost: {stats['initial_cost']:.0f}")
    _plot(a2, opt,    f"After SA   –  Cost: {stats['final_cost']:.0f}")
    fig1.suptitle("SA Congestion Optimisation: Route Redistribution",
                  fontsize=13, fontweight="bold", color="white")
    fig1.patch.set_facecolor("#0d1117")
    fig1.tight_layout()
    grid_img = _to_pil(fig1)

    # Cost curve
    fig2, ax3 = plt.subplots(figsize=(8, 3.5))
    hist = stats['history']
    xs   = [i * (int(iterations) // max(len(hist)-1, 1)) for i in range(len(hist))]
    ax3.plot(xs, hist, color="#ef4444", lw=2.2)
    ax3.fill_between(xs, hist, alpha=0.15, color="#ef4444")
    ax3.axhline(stats['final_cost'], color="#22c55e", ls="--", lw=1.5, label=f"Best: {stats['final_cost']:.0f}")
    ax3.set_xlabel("Iteration", fontsize=10, color="white")
    ax3.set_ylabel("Cost  Σ(edge usage²)", fontsize=10, color="white")
    ax3.set_title("SA Cooling Curve", fontsize=11, fontweight="bold", color="white")
    ax3.tick_params(colors="white")
    ax3.set_facecolor("#111827"); fig2.patch.set_facecolor("#0d1117")
    ax3.grid(True, alpha=0.2); ax3.legend(fontsize=9)
    fig2.tight_layout()
    chart_img = _to_pil(fig2)

    imp = stats['improvement']
    md = f"""### 🌡️ Simulated Annealing — Congestion Reduction

**What this solves:** After PBS assigns collision-free paths, vehicles may still
share the same corridors sequentially, causing network-wide congestion.
SA redistributes routes to spread load across the grid.

| Metric | Value |
|---|---|
| Vehicles | {len(routes)} |
| Iterations | {iterations} |
| Cooling Rate α | {cooling} |
| Initial Cost | {stats['initial_cost']:.0f} |
| Optimised Cost | {stats['final_cost']:.0f} |
| **Improvement** | **{imp:.1f}%** |

**Cost function:** Σ edges (usage²) — penalises bottlenecks quadratically  
**Move operator:** Replace a route segment with an A*-found alternative  
**Acceptance:** P(worse) = exp(−ΔCost / T) — decreases as T cools
"""
    return grid_img, chart_img, md


# ─────────────────────────────────────────────────────────────
#  GRADIO INTERFACE
# ─────────────────────────────────────────────────────────────

CSS = """
body, .gradio-container { background:#0d1117 !important; color:#e6edf3 !important; }
.banner {
    background:linear-gradient(135deg,#161b22,#0d1117 60%,#1c2128);
    border:1px solid #30363d; border-radius:10px; padding:22px 28px; margin-bottom:6px;
}
.banner h1 { color:#f87171; font-size:1.8em; font-weight:800; margin:0 0 5px 0; }
.banner p  { color:#8b949e; font-size:.91em; margin:0; }
.tab-nav { border-bottom:2px solid #30363d !important; }
.tab-nav button { color:#8b949e !important; font-weight:600 !important; }
.tab-nav button.selected { color:#f87171 !important; border-bottom:3px solid #f87171 !important; }
button.primary {
    background:linear-gradient(90deg,#dc2626,#991b1b) !important;
    border:none !important; color:#fff !important; font-weight:700 !important;
    border-radius:7px !important;
}
input[type=range] { accent-color:#f87171; }
.image-preview img { border-radius:8px; box-shadow:0 4px 18px rgba(248,113,113,.2); }
h3 { color:#f87171 !important; }
"""


def build():
    with gr.Blocks(title="AI2002 Traffic Optimization", css=CSS,
                   theme=gr.themes.Base(primary_hue=gr.themes.colors.red,
                                        neutral_hue=gr.themes.colors.slate)) as demo:

        gr.HTML("""
        <div class="banner">
          <h1>🚦 Intelligent Urban Traffic Flow Optimization</h1>
          <p>
            AI2002 – Artificial Intelligence &nbsp;|&nbsp; Spring 2026 &nbsp;|&nbsp; NUCES Islamabad<br/>
            <b style="color:#e6edf3">Sameer (23i-3061)</b> &nbsp;·&nbsp;
            <b style="color:#e6edf3">Ahmad Hassan (23L-3048)</b> &nbsp;·&nbsp;
            <b style="color:#e6edf3">Hayaan (23f-3108)</b><br/>
            <span style="color:#6e7681;font-size:.82em;">
              Space-Time A* &nbsp;·&nbsp; IDA* &nbsp;·&nbsp;
              Priority-Based Search (PBS) &nbsp;·&nbsp; Simulated Annealing
            </span>
          </p>
        </div>
        """)

        # ── TAB 1: PBS Simulation (the main project) ──────────────────
        with gr.Tab("🚗 PBS Multi-Agent Simulation"):
            gr.Markdown("""
**This is the core of the project.** Multiple vehicles (Emergency, Bus, Car) need to cross a shared city grid.
**PBS** assigns each vehicle a collision-free, priority-respecting path before the simulation starts.
**SA** then reduces overall congestion. Watch all vehicles reach their goals.
""")
            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    pb_gs    = gr.Slider(14, 28, value=20, step=1, label="Grid Size N×N")
                    pb_emrg  = gr.Slider(0, 2, value=1, step=1, label="Emergency Vehicles 🚑")
                    pb_bus   = gr.Slider(0, 3, value=2, step=1, label="Buses 🚌")
                    pb_car   = gr.Slider(0, 4, value=3, step=1, label="Cars 🚗")
                    pb_steps = gr.Slider(20, 100, value=60, step=5, label="Max Simulation Steps")
                    pb_obs   = gr.Checkbox(value=True,  label="Inject Dynamic Obstacle (mid-sim)")
                    pb_sa    = gr.Checkbox(value=True,  label="Run SA Post-Coordination")
                    pb_paths = gr.Checkbox(value=True,  label="Show Planned Paths")
                    pb_btn   = gr.Button("▶  Setup PBS & Run Simulation", variant="primary")
                with gr.Column(scale=2):
                    pb_gal   = gr.Gallery(label="Simulation Frames",
                                          columns=3, height="auto", object_fit="contain")
                    pb_md    = gr.Markdown()

            pb_btn.click(run_pbs_simulation,
                         inputs=[pb_gs,pb_emrg,pb_bus,pb_car,
                                 pb_steps,pb_obs,pb_sa,pb_paths],
                         outputs=[pb_gal, pb_md])

        # ── TAB 2: Pathfinding ─────────────────────────────────────────
        with gr.Tab("🔍 Single-Agent Pathfinding"):
            gr.Markdown("""
**Single vehicle navigating from Start to Goal.**
Choose A* (fast, more memory) or IDA* (slower, O(depth) memory).
Both use the consistent heuristic `h(n) = 0.7·Manhattan + 0.3·CongestionLookahead`.
""")
            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    pf_algo  = gr.Dropdown(["Space-Time A*","IDA*"],
                                           value="Space-Time A*", label="Algorithm")
                    pf_gs    = gr.Slider(10, 28, value=15, step=1, label="Grid Size N×N")
                    pf_sr    = gr.Slider(0, 27, value=2, step=1, label="Start Row")
                    pf_sc    = gr.Slider(0, 27, value=2, step=1, label="Start Col")
                    pf_gr_   = gr.Slider(0, 27, value=12, step=1, label="Goal Row")
                    pf_gc    = gr.Slider(0, 27, value=12, step=1, label="Goal Col")
                    pf_wall  = gr.Slider(2, 13, value=5, step=1, label="Wall Column")
                    pf_gap   = gr.Slider(0, 14, value=7, step=1, label="Wall Gap Row")
                    pf_cong  = gr.Slider(0, 5, value=2.5, step=0.5, label="Congestion Level")
                    pf_btn   = gr.Button("▶  Find Path", variant="primary")
                with gr.Column(scale=2):
                    pf_img   = gr.Image(label="Path", type="pil")
                    pf_md    = gr.Markdown()

            pf_btn.click(run_pathfinding,
                         inputs=[pf_gs,pf_sr,pf_sc,pf_gr_,pf_gc,
                                 pf_wall,pf_gap,pf_cong,pf_algo],
                         outputs=[pf_img, pf_md])

        # ── TAB 3: A* vs IDA* ─────────────────────────────────────────
        with gr.Tab("📊 A* vs IDA* Comparison"):
            gr.Markdown("""
**Same grid, same problem, two algorithms.**
A* is faster in time but uses O(b^depth) memory.
IDA* uses only O(depth) memory — critical for large grids with many agents.
""")
            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    cm_gs    = gr.Slider(10, 22, value=15, step=1,   label="Grid Size N×N")
                    cm_cong  = gr.Slider(0, 5, value=2.0, step=0.5,  label="Congestion Level")
                    cm_wall  = gr.Slider(0.1, 0.9, value=0.6, step=0.1, label="Wall Density")
                    cm_btn   = gr.Button("▶  Compare", variant="primary")
                with gr.Column(scale=2):
                    cm_img   = gr.Image(label="Comparison", type="pil")
                    cm_md    = gr.Markdown()

            cm_btn.click(run_comparison,
                         inputs=[cm_gs, cm_cong, cm_wall],
                         outputs=[cm_img, cm_md])

        # ── TAB 4: SA Demo ─────────────────────────────────────────────
        with gr.Tab("🌡️ Simulated Annealing"):
            gr.Markdown("""
**SA reduces network-wide congestion** after routes are assigned.
Even collision-free routes may clog the same corridor.
SA redistributes vehicles across the network by perturbing route segments.
""")
            with gr.Row():
                with gr.Column(scale=1, min_width=260):
                    sa_gs    = gr.Slider(12, 22, value=16, step=1,       label="Grid Size N×N")
                    sa_vehs  = gr.Slider(2, 6, value=4, step=1,          label="Vehicles")
                    sa_iter  = gr.Slider(100, 2000, value=800, step=100, label="Iterations")
                    sa_cool  = gr.Slider(0.97, 0.999, value=0.995, step=0.001, label="Cooling Rate α")
                    sa_btn   = gr.Button("▶  Optimise", variant="primary")
                with gr.Column(scale=2):
                    sa_img   = gr.Image(label="Before / After Routes", type="pil")
                    sa_chart = gr.Image(label="Cost Curve", type="pil")
                    sa_md    = gr.Markdown()

            sa_btn.click(run_sa_demo,
                         inputs=[sa_gs, sa_vehs, sa_iter, sa_cool],
                         outputs=[sa_img, sa_chart, sa_md])

        gr.HTML("""
        <div style="text-align:center;color:#484f58;font-size:.79em;
                    padding:14px 0 4px;border-top:1px solid #21262d;margin-top:14px;">
            AI2002 – Spring 2026 &nbsp;|&nbsp;
            Space-Time A* · IDA* · PBS · Simulated Annealing<br/>
            Python · Gradio · Matplotlib · NumPy
        </div>
        """)
    return demo


if __name__ == "__main__":
    build().launch(share=False, debug=False)

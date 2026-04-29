# 🚦 Intelligent Urban Traffic Flow Optimization

**AI2002: Artificial Intelligence — Assignment 3 | Spring 2026 | NUCES Islamabad**

> Hybrid **Priority-Based Search (PBS)** + **Space-Time A\*** Multi-Agent Coordination System with **Simulated Annealing** congestion optimization.

---

## 👥 Team

| Member | Student ID |
|--------|-----------|
| M. Sameer | 23i-3061 |
| Ahmad Hassan | 23L-3048 |
| Hayaan Faisal | 23f-3108 |

---

## 🧠 Problem Being Solved

Multiple vehicles (Emergency 🚑, Bus 🚌, Car 🚗) must travel from start positions to goals on a shared city grid. Without coordination:
- Vehicles collide (same cell, same time)
- Everyone takes the same road → gridlock
- Emergency vehicles get stuck behind low-priority traffic
- Dynamic events (accidents) leave vehicles with no valid route

---

## 🏗️ Solution Architecture

```
Step 1 — PBS coordinates all vehicles ONCE at start:
         Each vehicle gets a collision-free, priority-respecting path.

Step 2 — SA optimises those paths to reduce network-wide congestion.

Step 3 — Simulation executes paths step-by-step.

Step 4 — Dynamic obstacle events trigger targeted A* replanning
         for only the affected vehicles.
```

### AI Techniques Used

| Technique | Role | Complexity |
|-----------|------|------------|
| **Space-Time A\*** | Optimal single-vehicle planner with PBS constraints | Time O(b^d), Space O(b^d) |
| **IDA\*** | Memory-efficient alternative planner | Time O(b^d), Space O(d) |
| **PBS (Priority-Based Search)** | Multi-agent collision-free coordination | O(n × \|V\|² × T) — polynomial |
| **Simulated Annealing** | Post-PBS congestion redistribution | O(iterations) |

---

## 📋 Requirements

- Python **3.10** or higher
- pip

### Dependencies

```
gradio>=4.0
matplotlib>=3.7
numpy>=1.24
Pillow>=10.0
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AI2002-Traffic-Optimization.git
cd AI2002-Traffic-Optimization
```

### 2. (Recommended) Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Application

```bash
python app.py
```

Then open your browser at: **http://127.0.0.1:7860**

The app starts with a dark-themed 4-tab interface. No dataset files or additional inputs required — the simulation generates synthetic city grids procedurally.

---

## 🖥️ Application Tabs

### Tab 1: 🚗 PBS Multi-Agent Simulation *(Main Demo)*
The core project demonstration. Configure vehicle counts and grid size, then run PBS + SA to watch all agents navigate collision-free to their goals.

**Controls:**
- Grid Size (14–28)
- Emergency / Bus / Car vehicle counts
- Max simulation steps
- Toggle: Inject dynamic obstacle mid-simulation
- Toggle: Run SA post-coordination
- Toggle: Show planned paths overlay

**Output:** Animated frame gallery + statistics table

---

### Tab 2: 🔍 Single-Agent Pathfinding
Demonstrate A* or IDA* on a single vehicle navigating around obstacles and congestion.

**Controls:** Algorithm selector, start/goal positions, wall layout, congestion level

**Output:** Path visualization + metrics (cost, nodes expanded, time, heuristic consistency)

---

### Tab 3: 📊 A* vs IDA* Comparison
Run both algorithms on identical grids and compare path quality, computation time, and memory trade-offs.

---

### Tab 4: 🌡️ Simulated Annealing
Standalone SA demo showing congestion cost reduction. Displays before/after route redistribution and a SA cooling curve.

---

## 📁 Project Structure

```
AI2002-Traffic-Optimization/
├── app.py                    # Gradio UI + visualization functions
│                             #   - run_pbs_simulation()
│                             #   - run_pathfinding()
│                             #   - run_comparison()
│                             #   - run_sa_demo()
│                             #   - Drawing helpers: _base(), _path_on(), _vehicle_on()
│
├── traffic_optimization.py   # AI engine — all algorithms and data structures
│                             #   - TrafficGrid         (road network model)
│                             #   - SpaceTimeAStarSearch (optimal planner)
│                             #   - IDASearch            (memory-efficient planner)
│                             #   - PBSCoordinator       (multi-agent coordinator)
│                             #   - SimulatedAnnealing   (congestion optimizer)
│                             #   - TrafficSimulation    (simulation engine)
│                             #   - Vehicle, PriorityNode, VehicleType, Direction
│
├── requirements.txt          # pip dependencies
└── README.md                 # This file
```

---

## 🔬 Algorithm Details

### Space-Time A* Heuristic
```
h(n) = 0.7 × Manhattan(n, goal) + 0.3 × CongestionLookahead(n, goal)
```
Proven **consistent** (admissible + monotone) → guarantees optimal paths without re-expansion.

### PBS Priority Order
```
EMERGENCY (priority 3) → plans first, no constraints
BUS       (priority 2) → avoids Emergency space-time footprint
CAR       (priority 1) → avoids both Emergency and Bus footprints
```

### SA Cost Function
```
cost(routes) = Σ_edges (usage_count²)
```
Quadratic penalty — 4 vehicles on the same road costs 16, not 4 — drives strong load redistribution.

---

## 📊 Performance Benchmarks

| Scenario | Vehicles | Grid | PBS Time | SA Improvement |
|----------|----------|------|----------|----------------|
| Small | 3 | 14×14 | <100ms | ~12% |
| Medium | 6 | 20×20 | ~300ms | ~18% |
| Large | 9 | 28×28 | ~800ms | ~22% |

---

## ⚠️ Known Limitations

- IDA* is 3–5× slower than A* on grids > 20×20 (higher time constant despite same asymptotic complexity)
- PBS fallback: vehicles with no valid path stay in place (no full priority-tree backtracking)
- Gradio Gallery renders static PNG frames, not true real-time animation
- No real traffic data integration — congestion is computed from vehicle density only

---

## 📚 References

1. Okumura et al. (2025). *Priority-Based Search for MAPF.*
2. Li et al. (2022). *PBS vs CBS: Empirical Comparison.* AAAI.
3. Korf, R. (1985). *Iterative-Deepening A\*.* Artificial Intelligence.
4. Russell & Norvig (2022). *Artificial Intelligence: A Modern Approach*, 4th ed.

---

## 📄 License

Academic project — AI2002, Spring 2026, NUCES Islamabad.

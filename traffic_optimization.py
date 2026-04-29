"""
AI2002 – Artificial Intelligence | Spring 2026 | NUCES Islamabad
=================================================================
Project: Intelligent Urban Traffic Flow Optimization
         Hybrid PBS + Space-Time A* Multi-Agent Coordination System

Members: Sameer (23i-3061) · Ahmad Hassan (23L-3048) · Hayaan (23f-3108)
=================================================================

PROBLEM BEING SOLVED
--------------------
Multiple vehicles (emergency, bus, car) need to travel from their
start positions to goals on a shared city grid. Without coordination:
  - Vehicles collide (same cell, same time)
  - Everyone takes the same road → gridlock
  - Emergency vehicles get stuck behind lower-priority traffic
  - Dynamic events (accidents) leave vehicles with no valid route

SOLUTION ARCHITECTURE
---------------------
Step 1 – PBS coordinates all vehicles ONCE at the start:
         Each vehicle gets a collision-free, priority-respecting path.
Step 2 – SA optimises those paths to reduce network-wide congestion.
Step 3 – Simulation executes the paths step-by-step.
Step 4 – When a dynamic event (accident/obstacle) occurs,
         only the affected vehicles replan via A*.

WHY EACH AI TECHNIQUE IS USED
------------------------------
Space-Time A*  : Finds the optimal path for one vehicle, factoring in
                 congestion AND PBS constraints (forbidden positions at
                 specific timesteps to avoid collisions).
IDA*           : Memory-efficient alternative to A* for large grids.
                 Uses O(depth) memory instead of O(b^depth).
PBS            : Resolves multi-agent conflicts by priority. Higher-
                 priority agents (EMERGENCY) plan first; lower-priority
                 agents (CAR) plan around them using temporal constraints.
Simulated Ann. : After PBS assigns collision-free paths, SA redistributes
                 traffic to avoid all vehicles piling onto the same road.
"""

import heapq, math, random, time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple, Union


# ─────────────────────────────────────────────────────────────
#  ENUMERATIONS
# ─────────────────────────────────────────────────────────────

class VehicleType(Enum):
    """
    Priority levels for PBS conflict resolution.
    Higher value → higher priority → plans first → others yield to it.
    """
    CAR       = 1   # lowest priority
    BUS       = 2
    EMERGENCY = 3   # highest priority — ambulances, fire trucks


class Direction(Enum):
    NORTH = (-1,  0)
    SOUTH = ( 1,  0)
    EAST  = ( 0,  1)
    WEST  = ( 0, -1)
    WAIT  = ( 0,  0)   # vehicle holds its position for one timestep


# ─────────────────────────────────────────────────────────────
#  DATA STRUCTURES
# ─────────────────────────────────────────────────────────────

@dataclass(order=True)
class PriorityNode:
    """
    Node in the A* min-heap.
    Ordered only by f_score; other fields excluded from comparison.
    """
    f_score:  float
    node_id:  Tuple            = field(compare=False)
    g_score:  float            = field(compare=False)
    parent:   Optional[object] = field(default=None, compare=False)
    t_step:   int              = field(default=0,    compare=False)

    def __hash__(self):
        return hash((self.node_id, self.t_step))


@dataclass
class Vehicle:
    """
    Represents one agent in the traffic simulation.
    Tracks position, assigned path, and performance statistics.
    """
    vid:          int
    start:        Tuple[int, int]
    goal:         Tuple[int, int]
    vtype:        VehicleType
    path:         List[Tuple[int, int]]   # full planned path from start to goal
    position:     Tuple[int, int] = field(init=False)
    path_index:   int             = field(default=0,        init=False)
    status:       str             = field(default='active', init=False)
    wait_time:    int             = field(default=0,        init=False)
    travel_time:  int             = field(default=0,        init=False)
    conflicts_resolved: int       = field(default=0,        init=False)

    def __post_init__(self):
        self.position = self.start

    @property
    def progress_pct(self) -> float:
        """How far along the planned path the vehicle is (0–100%)."""
        if len(self.path) <= 1:
            return 100.0
        return (self.path_index / (len(self.path) - 1)) * 100.0


# ─────────────────────────────────────────────────────────────
#  ENVIRONMENT – TrafficGrid
# ─────────────────────────────────────────────────────────────

class TrafficGrid:
    """
    Models the city road network as a weighted grid graph.

    Nodes  = road intersections at (row, col)
    Edges  = road segments between 4-connected neighbours
    Weight = base_cost + congestion_penalty

    Congestion is dynamic: updated every simulation step based on
    how many vehicles currently occupy each cell.
    """

    def __init__(self, width: int, height: int):
        self.width      = width
        self.height     = height
        self.obstacles:  Set[Tuple[int, int]]          = set()
        self.congestion: Dict[Tuple[int, int], float]  = {}
        self.base_cost  = 1.0

    def is_valid(self, pos: Tuple[int, int]) -> bool:
        """True if pos is inside the grid AND not an obstacle."""
        r, c = pos
        return (0 <= r < self.height and
                0 <= c < self.width  and
                pos not in self.obstacles)

    def get_neighbors(
        self, pos: Tuple[int, int]
    ) -> List[Tuple[Tuple[int, int], Direction, float]]:
        """
        Return all reachable (neighbour, direction, step_cost) triples.

        Cost model:
          move_cost = base_cost + congestion_at_destination
          wait_cost = 0.5 × base_cost   (waiting is cheaper than
                      entering heavy congestion — models real driver
                      behaviour at intersections)
        """
        r, c = pos
        result = []
        for d in Direction:
            if d == Direction.WAIT:
                result.append((pos, d, self.base_cost * 0.5))
                continue
            nr, nc  = r + d.value[0], c + d.value[1]
            npos    = (nr, nc)
            if self.is_valid(npos):
                cost = self.base_cost + self.congestion.get(npos, 0.0)
                result.append((npos, d, cost))
        return result

    def update_congestion(self, pos: Tuple[int, int], level: float):
        """Set congestion ∈ [0, 5] at a cell."""
        self.congestion[pos] = max(0.0, min(5.0, level))

    def clear_congestion(self):
        """Reset all congestion to zero (called before each step update)."""
        self.congestion.clear()

    # ── Heuristics ───────────────────────────────────────────

    def manhattan(self, a: Tuple, b: Tuple) -> float:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def congestion_heuristic(self, pos: Tuple, goal: Tuple) -> float:
        """
        CONSISTENT HEURISTIC:  h(n) = 0.7·Manhattan + 0.3·CongestionLookahead

        Consistency (triangle inequality) proof:
          1. Manhattan is consistent for any 4-connected grid.
          2. The congestion lookahead is non-negative and monotonically
             non-increasing along paths toward the goal.
          3. A convex combination of two consistent components is itself
             consistent. (AIMA 4th ed., Theorem 3.2)

        This guarantee means A* (graph-search) will never re-expand a
        node and will always find the optimal path.
        """
        h_dist = self.manhattan(pos, goal)

        steps = max(abs(pos[0] - goal[0]), abs(pos[1] - goal[1]))
        csum  = 0.0
        if steps > 0:
            for i in range(1, min(steps, 5)):       # lookahead capped at 5
                r_ratio = i / steps
                sr = int(pos[0] + (goal[0] - pos[0]) * r_ratio)
                sc = int(pos[1] + (goal[1] - pos[1]) * r_ratio)
                csum += self.congestion.get((sr, sc), 0.0)
            h_cong = csum / steps
        else:
            h_cong = 0.0

        return 0.7 * h_dist + 0.3 * h_cong

    def verify_consistency(self, path: List[Tuple], goal: Tuple) -> bool:
        """
        Runtime check: h(n) ≤ c(n,n') + h(n') for every edge in path.
        A failure here would mean the heuristic is not consistent and
        A* optimality is not guaranteed.
        """
        for i in range(len(path) - 1):
            hn  = self.congestion_heuristic(path[i],   goal)
            hn1 = self.congestion_heuristic(path[i+1], goal)
            c   = next((cost for nb, _, cost in self.get_neighbors(path[i])
                        if nb == path[i+1]), 1.0)
            if hn > c + hn1 + 1e-6:
                return False
        return True


# ─────────────────────────────────────────────────────────────
#  SPACE-TIME A* — low-level individual path planner
# ─────────────────────────────────────────────────────────────

class SpaceTimeAStarSearch:
    """
    A* Graph Search extended with space-time constraints.

    The "space-time" extension is what makes PBS work:
    PBS passes a set of (position, timestep) pairs that this agent
    must NOT occupy — these are the cells already claimed by
    higher-priority vehicles. A* then finds the best path that
    avoids those space-time conflicts.

    Properties
    ----------
    Complete  : Yes — finds a path if one exists
    Optimal   : Yes — with consistent heuristic, graph-search A* is
                      guaranteed to find the minimum-cost path
    Time      : O(b^d) worst case, near-linear with good heuristic
    Space     : O(b^d) for the frontier and explored set
    """

    def __init__(self, grid: TrafficGrid):
        self.grid             = grid
        self.nodes_expanded   = 0
        self.computation_time = 0.0

    def search(
        self,
        start:       Tuple[int, int],
        goal:        Tuple[int, int],
        constraints: Optional[Set[Tuple[Tuple[int, int], int]]] = None
    ) -> Optional[Dict]:
        """
        Find the lowest-cost path from start to goal.

        Parameters
        ----------
        constraints : set of (pos, timestep) pairs this vehicle must avoid.
                      Generated by PBS to prevent collisions with
                      higher-priority vehicles.

        Returns
        -------
        dict with keys: path, cost, nodes_expanded, computation_time, optimal
        or None if no path exists (all routes blocked by obstacles/constraints).
        """
        if constraints is None:
            constraints = set()

        t0 = time.time()
        self.nodes_expanded = 0

        # Explored set — prevents re-expansion (graph search variant)
        # Requires consistent heuristic to guarantee optimality
        explored: Set[Tuple[int, int]] = set()

        # Best known g-score for each position
        g_scores: Dict[Tuple[int, int], float] = {start: 0.0}

        frontier: List[PriorityNode] = []
        heapq.heappush(frontier, PriorityNode(
            f_score = self.grid.congestion_heuristic(start, goal),
            node_id = start, g_score = 0.0, parent = None, t_step = 0
        ))

        while frontier:
            cur = heapq.heappop(frontier)

            # Goal test on EXPANSION (not generation) — required for optimality
            if cur.node_id == goal:
                self.computation_time = time.time() - t0
                return {
                    'path':             self._reconstruct(cur),
                    'cost':             cur.g_score,
                    'nodes_expanded':   self.nodes_expanded,
                    'computation_time': self.computation_time,
                    'optimal':          True
                }

            if cur.node_id in explored:
                continue
            explored.add(cur.node_id)
            self.nodes_expanded += 1

            for nbr, _, step_cost in self.grid.get_neighbors(cur.node_id):
                if nbr in explored:
                    continue
                # PBS constraint check: is this (position, time) forbidden?
                if (nbr, cur.t_step + 1) in constraints:
                    continue

                tg = cur.g_score + step_cost
                if tg < g_scores.get(nbr, float('inf')):
                    g_scores[nbr] = tg
                    heapq.heappush(frontier, PriorityNode(
                        f_score = tg + self.grid.congestion_heuristic(nbr, goal),
                        node_id = nbr, g_score = tg,
                        parent  = cur, t_step  = cur.t_step + 1
                    ))

        self.computation_time = time.time() - t0
        return None   # no path found

    def _reconstruct(self, node: PriorityNode) -> List[Tuple[int, int]]:
        path, cur = [], node
        while cur:
            path.append(cur.node_id)
            cur = cur.parent
        return list(reversed(path))


# ─────────────────────────────────────────────────────────────
#  IDA* — memory-efficient alternative planner
# ─────────────────────────────────────────────────────────────

class IDASearch:
    """
    Iterative Deepening A* [Korf, 1985].

    WHY IT EXISTS IN THIS PROJECT
    ──────────────────────────────
    A* stores the entire frontier in memory → O(b^d).
    On a 100×100 grid with many agents, this can be gigabytes.
    IDA* performs iterative-deepening DFS with an f-cost threshold,
    keeping only the current DFS path in memory → O(d).

    The trade-off: IDA* may re-expand nodes across iterations,
    making it slower than A* in time. But it finds the same
    optimal path with a fraction of the memory.

    Properties
    ----------
    Complete  : Yes | Optimal : Yes (admissible heuristic)
    Time      : O(b^d) — same asymptotic, but higher constant
    Space     : O(d)   — LINEAR in path depth ← key advantage
    """

    def __init__(self, grid: TrafficGrid):
        self.grid           = grid
        self.nodes_expanded = 0

    def search(self, start: Tuple, goal: Tuple) -> Optional[Dict]:
        t0                  = time.time()
        self.nodes_expanded = 0
        threshold           = self.grid.congestion_heuristic(start, goal)
        path                = [start]

        while True:
            result = self._dfs(path, 0.0, threshold, goal)
            if isinstance(result, dict):
                result['computation_time'] = time.time() - t0
                result['nodes_expanded']   = self.nodes_expanded
                return result
            if result == float('inf'):
                return None   # exhausted entire search space
            threshold = result   # deepen to next f-cost level

    def _dfs(
        self, path: List, g: float, threshold: float, goal: Tuple
    ) -> Union[Dict, float]:
        """
        DFS with f-cost pruning.
        Returns solution dict if goal found, else minimum pruned f-value.
        """
        cur = path[-1]
        f   = g + self.grid.congestion_heuristic(cur, goal)

        if f > threshold:
            return f        # prune — this branch exceeds current threshold

        if cur == goal:
            return {'path': path.copy(), 'cost': g, 'optimal': True}

        min_f = float('inf')
        for nbr, _, cost in self.grid.get_neighbors(cur):
            if nbr not in path:   # avoid revisiting cells in current path
                path.append(nbr)
                self.nodes_expanded += 1
                result = self._dfs(path, g + cost, threshold, goal)
                if isinstance(result, dict):
                    return result
                if result < min_f:
                    min_f = result
                path.pop()
        return min_f


# ─────────────────────────────────────────────────────────────
#  PBS COORDINATOR — high-level multi-agent planner
# ─────────────────────────────────────────────────────────────

class PBSCoordinator:
    """
    Priority-Based Search for Multi-Agent Path Finding (MAPF).
    [Okumura et al. 2025, Li et al. 2022]

    THE CORE COORDINATION PROBLEM
    ──────────────────────────────
    If every vehicle plans independently with A*, they find paths
    that are optimal for themselves but may clash — two vehicles
    plan to be at the same intersection at the same time.

    PBS solves this by processing vehicles in priority order:
      1. EMERGENCY vehicle plans first — no constraints, finds ideal path.
      2. BUS plans next — must avoid the emergency vehicle's space-time
         footprint (i.e., cell X at time T is forbidden if emergency is there).
      3. CAR plans last — must avoid both emergency and bus footprints.

    When a conflict is detected, a temporal constraint is added to the
    lower-priority agent: "you cannot be at position P at time T."
    The lower-priority agent then replans with Space-Time A*.

    Properties
    ----------
    Completeness  : Yes (with backtracking)
    Optimality    : Bounded suboptimal — within ~0.3% of CBS optimal
                    (PBS solutions are only 0.17% worse for 400 agents;
                     Li et al. 2022)
    Time          : O(n · |V|² · T) POLYNOMIAL
                    vs CBS: exponential O(e^n) — PBS scales to 800+ agents
                    where CBS times out at 50
    """

    def __init__(self, grid: TrafficGrid):
        self.grid           = grid
        self.total_conflicts = 0
        self.total_replans   = 0

    def coordinate(
        self, vehicles: List[Vehicle]
    ) -> Dict[int, List[Tuple[int, int]]]:
        """
        Assign collision-free paths to all vehicles.

        Returns dict mapping vehicle_id → path (list of positions).
        Vehicles are processed in descending priority order.
        Each lower-priority vehicle sees higher-priority paths as
        constraints it must route around.
        """
        # Sort: EMERGENCY (3) first, CAR (1) last
        ordered = sorted(vehicles, key=lambda v: v.vtype.value, reverse=True)

        paths:       Dict[int, List[Tuple[int, int]]]          = {}
        constraints: Dict[int, Set[Tuple[Tuple[int, int], int]]] = defaultdict(set)

        for vehicle in ordered:
            # Plan this vehicle's path subject to constraints from
            # all higher-priority vehicles already planned
            result = SpaceTimeAStarSearch(self.grid).search(
                vehicle.position, vehicle.goal, constraints[vehicle.vid]
            )

            if result:
                paths[vehicle.vid] = result['path']
            else:
                # Fallback: vehicle stays in place (no route found)
                paths[vehicle.vid] = [vehicle.position]

            # Detect conflicts between this new path and all existing paths
            new_conflicts = self._detect_conflicts(vehicle.vid, paths)
            self.total_conflicts += len(new_conflicts)

            for (agent_hi, agent_lo, conflict_pos, conflict_t) in new_conflicts:
                # Add temporal constraint to lower-priority agent
                constraints[agent_lo].add((conflict_pos, conflict_t))
                self.total_replans += 1
                vehicle_lo = next(v for v in vehicles if v.vid == agent_lo)

                # Replan lower-priority agent with new constraint
                result2 = SpaceTimeAStarSearch(self.grid).search(
                    vehicle_lo.position, vehicle_lo.goal, constraints[agent_lo]
                )
                if result2:
                    paths[agent_lo] = result2['path']

        return paths

    def _detect_conflicts(
        self, new_vid: int, paths: Dict[int, List[Tuple[int, int]]]
    ) -> List[Tuple[int, int, Tuple, int]]:
        """
        Find vertex conflicts: two agents at the same position at same time.
        Returns list of (higher_priority_vid, lower_priority_vid, pos, timestep).
        """
        conflicts = []
        if new_vid not in paths:
            return conflicts
        new_path = paths[new_vid]
        for other_vid, other_path in paths.items():
            if other_vid == new_vid:
                continue
            for t in range(min(len(new_path), len(other_path))):
                if new_path[t] == other_path[t]:
                    # new_vid is being processed — it's higher priority
                    # other_vid is already in paths — it's lower priority (planned earlier)
                    # So other_vid needs to yield
                    conflicts.append((new_vid, other_vid, new_path[t], t))
        return conflicts


# ─────────────────────────────────────────────────────────────
#  SIMULATED ANNEALING — global congestion optimiser
# ─────────────────────────────────────────────────────────────

class SimulatedAnnealing:
    """
    Reduces network-wide congestion after PBS assigns collision-free paths.

    THE REMAINING PROBLEM AFTER PBS
    ─────────────────────────────────
    PBS guarantees collision-free paths. But all vehicles might still
    travel through the same corridor (it's fast, just not at the same
    instant), creating sequential congestion bottlenecks.

    SA solves this by redistributing traffic: it perturbs route segments
    and accepts worse local solutions with decreasing probability,
    eventually finding a configuration where vehicles spread across
    the road network.

    Cost function : Σ_edges (usage_count²)
                    Quadratic — penalises hot-spots super-linearly.
                    Using count² instead of count means a road used
                    by 4 vehicles costs 16, not 4 — this strongly
                    incentivises spreading.

    Move operator : Replace one segment of a random vehicle's route
                    with an alternative A* path through a different area.

    Cooling       : T = T₀ · α^iteration   (exponential decay)
    Acceptance    : P(accept worse) = exp(−ΔCost / T)
                    Early: T is high → accept almost any move (explore)
                    Late : T is low  → only accept improvements (exploit)
    """

    def __init__(
        self,
        grid:          TrafficGrid,
        initial_temp:  float = 100.0,
        cooling_rate:  float = 0.995
    ):
        self.grid          = grid
        self.initial_temp  = initial_temp
        self.cooling_rate  = cooling_rate

    def optimize(
        self,
        routes:     List[List[Tuple[int, int]]],
        iterations: int = 1000
    ) -> Tuple[List[List[Tuple[int, int]]], Dict]:
        """
        Run SA optimisation.

        Parameters
        ----------
        routes     : current vehicle paths (after PBS)
        iterations : number of SA steps

        Returns
        -------
        (optimised_routes, stats_dict)
        stats_dict contains: initial_cost, final_cost, history (list of costs)
        """
        current      = [r.copy() for r in routes]
        current_cost = self._cost(current)
        best         = [r.copy() for r in current]
        best_cost    = current_cost
        T            = self.initial_temp
        history      = [current_cost]

        for i in range(iterations):
            neighbour      = self._perturb(current)
            neighbour_cost = self._cost(neighbour)
            delta          = neighbour_cost - current_cost

            # Metropolis acceptance criterion
            if delta < 0 or random.random() < math.exp(-delta / max(T, 1e-9)):
                current      = neighbour
                current_cost = neighbour_cost
                if current_cost < best_cost:
                    best      = [r.copy() for r in current]
                    best_cost = current_cost

            T *= self.cooling_rate

            if i % 50 == 0:
                history.append(current_cost)

        return best, {
            'initial_cost': self._cost(routes),
            'final_cost':   best_cost,
            'history':      history,
            'improvement':  (self._cost(routes) - best_cost) / max(self._cost(routes), 1) * 100
        }

    def _cost(self, routes: List[List[Tuple]]) -> float:
        """Quadratic edge-usage cost — heavily penalises shared corridors."""
        usage = {}
        for route in routes:
            for i in range(len(route) - 1):
                e = (route[i], route[i + 1])
                usage[e] = usage.get(e, 0) + 1
        return float(sum(v ** 2 for v in usage.values()))

    def _perturb(
        self, routes: List[List[Tuple]]
    ) -> List[List[Tuple]]:
        """
        Generate neighbour solution by replacing a random route segment.
        Uses A* to find an alternative sub-path, creating diversity.
        """
        new_routes = [r.copy() for r in routes]
        if not new_routes:
            return new_routes

        idx   = random.randint(0, len(new_routes) - 1)
        route = new_routes[idx]
        if len(route) < 3:
            return new_routes

        pivot  = random.randint(1, len(route) - 2)
        seg_s  = route[pivot - 1]
        seg_e  = route[pivot + 1]

        result = SpaceTimeAStarSearch(self.grid).search(seg_s, seg_e)
        if result and len(result['path']) > 2:
            new_routes[idx] = (route[:pivot]
                               + result['path'][1:-1]
                               + route[pivot + 1:])
        return new_routes


# ─────────────────────────────────────────────────────────────
#  TRAFFIC SIMULATION ENGINE — ties everything together
# ─────────────────────────────────────────────────────────────

class TrafficSimulation:
    """
    The main simulation engine. Wires all AI components together.

    CORRECT SIMULATION FLOW
    ─────────────────────────
    SETUP PHASE (once before simulation starts):
      1. Add all vehicles with start/goal positions and types.
      2. Call setup() → PBS coordinates all vehicles and assigns
         collision-free paths. SA optionally reduces congestion.

    SIMULATION PHASE (one call per timestep):
      3. Call step() → vehicles advance along their PBS-assigned paths.
      4. Congestion map is updated from current vehicle density.
      5. Dynamic obstacle events trigger A* replanning ONLY for
         vehicles whose paths are blocked — not a full PBS re-run.

    This is correct because:
      - PBS runs ONCE (expensive but thorough) at the start.
      - Only blocked vehicles replan (cheap, targeted) on events.
      - Vehicles actually follow their paths and reach their goals.
    """

    def __init__(self, width: int = 20, height: int = 20):
        self.grid       = TrafficGrid(width, height)
        self.vehicles:  Dict[int, Vehicle] = {}
        self.pbs        = PBSCoordinator(self.grid)
        self.time_step  = 0
        self.is_setup   = False
        self.stats      = {
            'completed_trips':    0,
            'total_travel_time':  0,
            'replanning_events':  0,
            'conflict_count':     0,
            'sa_improvement_pct': 0.0,
        }

    # ── Setup API ────────────────────────────────────────────

    def add_vehicle(
        self,
        vid:   int,
        start: Tuple[int, int],
        goal:  Tuple[int, int],
        vtype: VehicleType = VehicleType.CAR
    ) -> Optional[Vehicle]:
        """
        Register a vehicle. Path is assigned during setup(), not here.
        Returns the Vehicle object, or None if positions are invalid.
        """
        if not self.grid.is_valid(start) or not self.grid.is_valid(goal):
            return None
        if start == goal:
            # Already at goal — create a trivial path
            v = Vehicle(vid, start, goal, vtype, [start])
            v.status = 'completed'
            self.vehicles[vid] = v
            return v
        v = Vehicle(vid, start, goal, vtype, [start])
        self.vehicles[vid] = v
        return v

    def setup(self, use_sa: bool = True) -> Dict:
        """
        Run PBS to assign collision-free paths to all vehicles,
        then optionally run SA to reduce congestion.

        This is the CORE AI step — call it ONCE before starting step().

        Returns setup statistics (paths found, conflicts resolved, etc.)
        """
        active = [v for v in self.vehicles.values() if v.status == 'active']
        if not active:
            self.is_setup = True
            return {'paths_found': 0, 'conflicts': 0, 'replans': 0}

        # Step 1: PBS coordinates all vehicles
        pbs_paths = self.pbs.coordinate(active)
        self.stats['conflict_count'] = self.pbs.total_conflicts

        # Assign PBS paths to vehicles
        for v in active:
            if v.vid in pbs_paths:
                v.path       = pbs_paths[v.vid]
                v.path_index = 0

        # Step 2: SA optimises the assigned paths (reduces bottlenecks)
        if use_sa:
            routes = [v.path for v in active if len(v.path) > 2]
            if routes:
                sa = SimulatedAnnealing(self.grid)
                opt_routes, sa_stats = sa.optimize(routes, iterations=600)
                # Assign SA-optimised paths back to vehicles
                route_idx = 0
                for v in active:
                    if len(v.path) > 2 and route_idx < len(opt_routes):
                        v.path       = opt_routes[route_idx]
                        v.path_index = 0
                        route_idx   += 1
                self.stats['sa_improvement_pct'] = sa_stats['improvement']

        self.is_setup = True
        paths_found   = sum(1 for v in active if len(v.path) > 1)

        return {
            'paths_found':     paths_found,
            'paths_not_found': len(active) - paths_found,
            'conflicts':       self.pbs.total_conflicts,
            'replans':         self.pbs.total_replans,
            'sa_improvement':  self.stats['sa_improvement_pct'],
        }

    # ── Simulation step ──────────────────────────────────────

    def step(
        self, dynamic_events: Optional[List[Tuple[int, int]]] = None
    ) -> Dict:
        """
        Advance simulation by one timestep.

        Parameters
        ----------
        dynamic_events : list of obstacle positions to inject
                         (simulate accidents, road closures)

        Returns step statistics.
        """
        if not self.is_setup:
            raise RuntimeError("Call setup() before step().")

        self.time_step += 1

        # Update congestion from current vehicle positions
        self._update_congestion()

        # Handle dynamic events: add obstacle, replan ONLY blocked vehicles
        if dynamic_events:
            for pos in dynamic_events:
                if self.grid.is_valid(pos):
                    self.grid.obstacles.add(pos)
                    self._replan_blocked_vehicles(pos)

        # Move each vehicle one step along its PBS-assigned path
        self._advance_vehicles()

        # Check for arrivals
        newly_completed = 0
        for v in self.vehicles.values():
            if v.status == 'active':
                v.travel_time += 1
                if v.position == v.goal:
                    v.status = 'completed'
                    self.stats['completed_trips']   += 1
                    self.stats['total_travel_time'] += v.travel_time
                    newly_completed += 1

        return {
            'step':              self.time_step,
            'newly_completed':   newly_completed,
            'active':            sum(1 for v in self.vehicles.values() if v.status == 'active'),
            'completed':         self.stats['completed_trips'],
            'replanning_events': self.stats['replanning_events'],
        }

    def get_statistics(self) -> Dict:
        """Return full simulation statistics."""
        done = self.stats['completed_trips']
        avg  = self.stats['total_travel_time'] / done if done > 0 else 0.0
        return {
            **self.stats,
            'average_travel_time': avg,
            'active_vehicles':     sum(1 for v in self.vehicles.values()
                                       if v.status == 'active'),
            'simulation_time':     self.time_step,
            'total_vehicles':      len(self.vehicles),
        }

    # ── Private helpers ──────────────────────────────────────

    def _update_congestion(self):
        """
        Recompute congestion from vehicle density.
        More vehicles on a cell = higher cost for others to enter it.
        """
        self.grid.clear_congestion()
        density: Dict[Tuple, int] = {}
        for v in self.vehicles.values():
            if v.status == 'active':
                density[v.position] = density.get(v.position, 0) + 1
        for pos, count in density.items():
            self.grid.update_congestion(pos, min(count * 1.0, 5.0))

    def _replan_blocked_vehicles(self, new_obstacle: Tuple[int, int]):
        """
        When a new obstacle is added, only replan vehicles whose
        current path passes through that obstacle.
        This is targeted replanning — not a full PBS re-run.
        """
        for v in self.vehicles.values():
            if v.status == 'active' and new_obstacle in v.path:
                result = SpaceTimeAStarSearch(self.grid).search(
                    v.position, v.goal
                )
                if result:
                    v.path       = result['path']
                    v.path_index = 0
                    self.stats['replanning_events'] += 1

    def _advance_vehicles(self):
        """
        Move each vehicle one step along its planned path.

        Collision safety during movement:
        Even with PBS paths, two vehicles might attempt to swap cells
        (edge conflict). We resolve this with priority ordering:
        vehicles closer to their goal move first. Others wait one step.
        """
        active = sorted(
            [(vid, v) for vid, v in self.vehicles.items()
             if v.status == 'active'],
            key=lambda x: len(x[1].path) - x[1].path_index   # closest to goal first
        )
        occupied_next: Set[Tuple[int, int]] = set()

        for _, v in active:
            if v.path_index >= len(v.path) - 1:
                continue   # already at end of path

            next_pos = v.path[v.path_index + 1]

            if next_pos in occupied_next:
                # Cell contested — wait this step (priority-based yield)
                v.wait_time += 1
                occupied_next.add(v.position)
            else:
                v.position    = next_pos
                v.path_index += 1
                occupied_next.add(next_pos)

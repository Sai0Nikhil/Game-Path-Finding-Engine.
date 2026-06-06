"""
CO2: BFS/DFS/UCS; A* and Greedy; heuristic design and evaluation;
admissibility/consistency intuition; closed/open sets; tie-breaking strategies;
memory-bounded variants concept (IDA* idea only);
empirical profiling (node expansions, runtime, peak memory);
search on graphs & implicit state spaces (puzzles).
"""

import time
import sys
import math
from typing import List, Dict, Set, Tuple, Optional, Callable, Any
from co1_agent_basics import State, Action, ACTIONS, GridEnvironment, PriorityQueue, trace_logger

# ==========================================
# 1. HEURISTIC DESIGNS
# ==========================================
def heuristic_manhattan(s: State, goal: State) -> float:
    return float(abs(s.x - goal.x) + abs(s.y - goal.y))

def heuristic_euclidean(s: State, goal: State) -> float:
    return math.sqrt((s.x - goal.x)**2 + (s.y - goal.y)**2)

def heuristic_diagonal(s: State, goal: State) -> float:
    # Allows diagonal-like movement steps or serves as another admissible heuristic
    dx = abs(s.x - goal.x)
    dy = abs(s.y - goal.y)
    return float(max(dx, dy))

def heuristic_zero(s: State, goal: State) -> float:
    """Trivial heuristic (makes A* behave exactly like UCS/Dijkstra). Always admissible."""
    return 0.0

# ==========================================
# 2. ADMISSIBILITY & CONSISTENCY CHECKER
# ==========================================
def verify_heuristic(env: GridEnvironment, goal: State, heuristic_fn: Callable[[State, State], float]) -> Dict[str, Any]:
    """
    Computes true shortest path distances from all valid states to goal,
    then evaluates if the given heuristic is Admissible (h(s) <= h*(s))
    and Consistent (h(s) <= cost(s, a, s') + h(s')).
    """
    # 1. Compute true shortest paths using UCS from goal (backward Dijkstra)
    true_cost: Dict[State, float] = {goal: 0.0}
    pq = PriorityQueue()
    pq.put(goal, 0.0)

    while not pq.empty():
        curr = pq.get()
        curr_cost = true_cost[curr]

        for action in ACTIONS.values():
            if action.name == 'WAIT':
                continue
            # Go backward from curr
            prev = State(curr.x - action.dx, curr.y - action.dy)
            if env.is_valid(prev):
                # cost from prev to curr
                step_c = env.step_cost(prev, action, curr)
                if prev not in true_cost or true_cost[prev] > curr_cost + step_c:
                    true_cost[prev] = curr_cost + step_c
                    pq.put(prev, true_cost[prev])

    # 2. Verify Admissibility and Consistency
    violations_admissible = []
    violations_consistent = []

    for state, h_star in true_cost.items():
        h = heuristic_fn(state, goal)
        
        # Admissibility check: h(s) <= h*(s)
        # Using tolerance for floating point calculations
        if h > h_star + 1e-9:
            violations_admissible.append((state, h, h_star))

        # Consistency check: h(s) <= c(s, a, s') + h(s')
        for action in ACTIONS.values():
            if action.name == 'WAIT':
                continue
            nxt = env.transition(state, action)
            if nxt != state and nxt in true_cost:
                h_nxt = heuristic_fn(nxt, goal)
                cost = env.step_cost(state, action, nxt)
                if h > cost + h_nxt + 1e-9:
                    violations_consistent.append((state, nxt, h, cost, h_nxt))

    is_admissible = len(violations_admissible) == 0
    is_consistent = len(violations_consistent) == 0

    return {
        "is_admissible": is_admissible,
        "is_consistent": is_consistent,
        "admissible_violations": violations_admissible[:5], # Return first 5 violations for inspection
        "consistent_violations": violations_consistent[:5]
    }

# ==========================================
# 3. CLASSICAL SEARCH ALGORITHMS
# ==========================================
def reconstruct_path(came_from: Dict[State, Tuple[State, Action]], current: State) -> List[Tuple[State, Optional[Action]]]:
    path: List[Tuple[State, Optional[Action]]] = [(current, None)]
    while current in came_from:
        prev, action = came_from[current]
        # Replace the None action of previous node with the action that led to current
        path.insert(0, (prev, action))
        current = prev
    return path

def run_bfs(env: GridEnvironment, start: State, goal: State) -> Dict[str, Any]:
    trace_logger.log(f"BFS execution initiated from {start} to {goal}")
    start_time = time.perf_counter()
    
    queue: List[State] = [start]
    visited: Set[State] = {start}
    came_from: Dict[State, Tuple[State, Action]] = {}
    expansions = 0
    max_memory_states = 1

    while queue:
        max_memory_states = max(max_memory_states, len(queue) + len(visited))
        curr = queue.pop(0)
        expansions += 1

        if curr == goal:
            path = reconstruct_path(came_from, curr)
            runtime = time.perf_counter() - start_time
            trace_logger.log(f"BFS: Goal reached! Nodes expanded: {expansions}, Path Length: {len(path)-1}")
            return {
                "success": True,
                "path": path,
                "expansions": expansions,
                "runtime_ms": runtime * 1000.0,
                "estimated_memory_bytes": max_memory_states * sys.getsizeof(State(0,0))
            }

        for name, action in ACTIONS.items():
            if name == 'WAIT':
                continue
            nxt = env.transition(curr, action)
            if nxt not in visited and nxt != curr:
                visited.add(nxt)
                came_from[nxt] = (curr, action)
                queue.append(nxt)

    runtime = time.perf_counter() - start_time
    return {"success": False, "expansions": expansions, "runtime_ms": runtime * 1000.0, "estimated_memory_bytes": max_memory_states * sys.getsizeof(State(0,0))}

def run_dfs(env: GridEnvironment, start: State, goal: State) -> Dict[str, Any]:
    trace_logger.log(f"DFS execution initiated from {start} to {goal}")
    start_time = time.perf_counter()
    
    stack: List[State] = [start]
    visited: Set[State] = set()
    came_from: Dict[State, Tuple[State, Action]] = {}
    expansions = 0
    max_memory_states = 1

    while stack:
        max_memory_states = max(max_memory_states, len(stack) + len(visited))
        curr = stack.pop()
        
        if curr in visited:
            continue
        visited.add(curr)
        expansions += 1

        if curr == goal:
            path = reconstruct_path(came_from, curr)
            runtime = time.perf_counter() - start_time
            trace_logger.log(f"DFS: Goal reached! Nodes expanded: {expansions}, Path Length: {len(path)-1}")
            return {
                "success": True,
                "path": path,
                "expansions": expansions,
                "runtime_ms": runtime * 1000.0,
                "estimated_memory_bytes": max_memory_states * sys.getsizeof(State(0,0))
            }

        for name, action in ACTIONS.items():
            if name == 'WAIT':
                continue
            nxt = env.transition(curr, action)
            if nxt not in visited and nxt != curr:
                # To trace DFS properly without overriding parent path info incorrectly, 
                # we only record parent relations that are new
                if nxt not in came_from:
                    came_from[nxt] = (curr, action)
                stack.append(nxt)

    runtime = time.perf_counter() - start_time
    return {"success": False, "expansions": expansions, "runtime_ms": runtime * 1000.0, "estimated_memory_bytes": max_memory_states * sys.getsizeof(State(0,0))}

def run_ucs(env: GridEnvironment, start: State, goal: State) -> Dict[str, Any]:
    trace_logger.log(f"UCS execution initiated from {start} to {goal}")
    start_time = time.perf_counter()
    
    pq = PriorityQueue()
    pq.put(start, 0.0)
    
    came_from: Dict[State, Tuple[State, Action]] = {}
    cost_so_far: Dict[State, float] = {start: 0.0}
    expansions = 0
    max_memory_states = 1

    while not pq.empty():
        max_memory_states = max(max_memory_states, len(pq.elements) + len(cost_so_far))
        curr = pq.get()
        expansions += 1

        if curr == goal:
            path = reconstruct_path(came_from, curr)
            runtime = time.perf_counter() - start_time
            trace_logger.log(f"UCS: Goal reached! Nodes expanded: {expansions}, Path Cost: {cost_so_far[curr]}")
            return {
                "success": True,
                "path": path,
                "expansions": expansions,
                "runtime_ms": runtime * 1000.0,
                "estimated_memory_bytes": max_memory_states * sys.getsizeof(State(0,0))
            }

        for name, action in ACTIONS.items():
            if name == 'WAIT':
                continue
            nxt = env.transition(curr, action)
            if nxt == curr:
                continue
            
            new_cost = cost_so_far[curr] + env.step_cost(curr, action, nxt)
            if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                cost_so_far[nxt] = new_cost
                # Tie-breaking: priority queue uses (new_cost, counter, state)
                pq.put(nxt, new_cost)
                came_from[nxt] = (curr, action)

    runtime = time.perf_counter() - start_time
    return {"success": False, "expansions": expansions, "runtime_ms": runtime * 1000.0, "estimated_memory_bytes": max_memory_states * sys.getsizeof(State(0,0))}

def run_astar(env: GridEnvironment, start: State, goal: State, heuristic_fn: Callable[[State, State], float]) -> Dict[str, Any]:
    trace_logger.log(f"A* execution initiated from {start} to {goal} using {heuristic_fn.__name__}")
    start_time = time.perf_counter()
    
    pq = PriorityQueue()
    pq.put(start, 0.0)
    
    came_from: Dict[State, Tuple[State, Action]] = {}
    cost_so_far: Dict[State, float] = {start: 0.0}
    expansions = 0
    max_memory_states = 1

    while not pq.empty():
        max_memory_states = max(max_memory_states, len(pq.elements) + len(cost_so_far))
        curr = pq.get()
        expansions += 1

        if curr == goal:
            path = reconstruct_path(came_from, curr)
            runtime = time.perf_counter() - start_time
            trace_logger.log(f"A*: Goal reached! Nodes expanded: {expansions}, Path Cost: {cost_so_far[curr]}")
            return {
                "success": True,
                "path": path,
                "expansions": expansions,
                "runtime_ms": runtime * 1000.0,
                "estimated_memory_bytes": max_memory_states * sys.getsizeof(State(0,0))
            }

        for name, action in ACTIONS.items():
            if name == 'WAIT':
                continue
            nxt = env.transition(curr, action)
            if nxt == curr:
                continue
            
            new_cost = cost_so_far[curr] + env.step_cost(curr, action, nxt)
            if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                cost_so_far[nxt] = new_cost
                # f(n) = g(n) + h(n)
                f_score = new_cost + heuristic_fn(nxt, goal)
                pq.put(nxt, f_score)
                came_from[nxt] = (curr, action)

    runtime = time.perf_counter() - start_time
    return {"success": False, "expansions": expansions, "runtime_ms": runtime * 1000.0, "estimated_memory_bytes": max_memory_states * sys.getsizeof(State(0,0))}

def run_greedy(env: GridEnvironment, start: State, goal: State, heuristic_fn: Callable[[State, State], float]) -> Dict[str, Any]:
    trace_logger.log(f"Greedy Best-First execution initiated from {start} to {goal} using {heuristic_fn.__name__}")
    start_time = time.perf_counter()
    
    pq = PriorityQueue()
    pq.put(start, heuristic_fn(start, goal))
    
    came_from: Dict[State, Tuple[State, Action]] = {}
    visited: Set[State] = {start}
    expansions = 0
    max_memory_states = 1

    while not pq.empty():
        max_memory_states = max(max_memory_states, len(pq.elements) + len(visited))
        curr = pq.get()
        expansions += 1

        if curr == goal:
            path = reconstruct_path(came_from, curr)
            runtime = time.perf_counter() - start_time
            trace_logger.log(f"Greedy: Goal reached! Nodes expanded: {expansions}, Path Length: {len(path)-1}")
            return {
                "success": True,
                "path": path,
                "expansions": expansions,
                "runtime_ms": runtime * 1000.0,
                "estimated_memory_bytes": max_memory_states * sys.getsizeof(State(0,0))
            }

        for name, action in ACTIONS.items():
            if name == 'WAIT':
                continue
            nxt = env.transition(curr, action)
            if nxt not in visited and nxt != curr:
                visited.add(nxt)
                h_score = heuristic_fn(nxt, goal)
                pq.put(nxt, h_score)
                came_from[nxt] = (curr, action)

    runtime = time.perf_counter() - start_time
    return {"success": False, "expansions": expansions, "runtime_ms": runtime * 1000.0, "estimated_memory_bytes": max_memory_states * sys.getsizeof(State(0,0))}

# ==========================================
# 4. MEMORY-BOUNDED VARIANT: IDA* (CONCEPT ONLY)
# ==========================================
def run_ida_star(env: GridEnvironment, start: State, goal: State, heuristic_fn: Callable[[State, State], float]) -> Dict[str, Any]:
    """Iterative Deepening A* (IDA*) implementation concept.
    Reduces memory to O(d) search depth rather than storing open/closed sets.
    """
    trace_logger.log(f"IDA* execution initiated from {start} to {goal}")
    start_time = time.perf_counter()
    expansions = 0
    max_depth = 0

    def search(path: List[State], g: float, f_limit: float) -> Tuple[float, Optional[List[State]]]:
        nonlocal expansions, max_depth
        curr = path[-1]
        f = g + heuristic_fn(curr, goal)
        max_depth = max(max_depth, len(path))
        if f > f_limit:
            return f, None
        if curr == goal:
            return f, path
        
        min_val = float('inf')
        expansions += 1
        
        for name, action in ACTIONS.items():
            if name == 'WAIT':
                continue
            nxt = env.transition(curr, action)
            if nxt != curr and nxt not in path:
                path.append(nxt)
                # cost is edge weight
                step_c = env.step_cost(curr, action, nxt)
                temp_f, result = search(path, g + step_c, f_limit)
                if result is not None:
                    return temp_f, result
                if temp_f < min_val:
                    min_val = temp_f
                path.pop()
        
        return min_val, None

    f_limit = heuristic_fn(start, goal)
    path = [start]
    
    # Run iterations
    while True:
        f_limit, result = search(path, 0.0, f_limit)
        if result is not None:
            runtime = time.perf_counter() - start_time
            trace_logger.log(f"IDA*: Goal reached at f-limit {f_limit}! Expansions: {expansions}")
            # Format the output matching path structure: list of (State, Action)
            # Reconstruct dummy actions for path visualization
            formatted_path: List[Tuple[State, Optional[Action]]] = []
            for i in range(len(result)):
                state = result[i]
                if i < len(result) - 1:
                    nxt = result[i+1]
                    # deduce action
                    act = None
                    for name, action in ACTIONS.items():
                        if State(state.x + action.dx, state.y + action.dy) == nxt:
                            act = action
                            break
                    formatted_path.append((state, act))
                else:
                    formatted_path.append((state, None))

            return {
                "success": True,
                "path": formatted_path,
                "expansions": expansions,
                "runtime_ms": runtime * 1000.0,
                # O(depth) memory: only stores current recursion stack
                "estimated_memory_bytes": max_depth * sys.getsizeof(State(0,0))
            }
        if f_limit == float('inf'):
            break

    runtime = time.perf_counter() - start_time
    return {"success": False, "expansions": expansions, "runtime_ms": runtime * 1000.0, "estimated_memory_bytes": max_depth * sys.getsizeof(State(0,0))}

# ==========================================
# 5. PYCHARM EXECUTION & PROFILING
# ==========================================
def run_profiling():
    print("----- RUNNING CO2 PROFILING AND HEURISTIC EVALUATION -----")
    trace_logger.clear()
    
    # Initialize a larger 10x10 maze grid
    # S = (0,0), G = (9,9)
    # Walls block standard path forcing detours
    env = GridEnvironment(
        width=10,
        height=10,
        walls={
            State(1, 1), State(1, 2), State(1, 3), State(1, 4),
            State(3, 5), State(3, 6), State(3, 7), State(3, 8), State(3, 9),
            State(5, 0), State(5, 1), State(5, 2), State(5, 3), State(5, 4),
            State(7, 5), State(7, 6), State(7, 7), State(7, 8)
        },
        traps={State(4, 4), State(8, 8)}
    )
    
    start = State(0, 0)
    goal = State(9, 9)

    # 1. Evaluate Heuristics
    print("\n--- Heuristic Admissibility & Consistency Check ---")
    for heur_fn in [heuristic_manhattan, heuristic_euclidean, heuristic_diagonal, heuristic_zero]:
        verif = verify_heuristic(env, goal, heur_fn)
        print(f"Heuristic: {heur_fn.__name__}")
        print(f"  Admissible: {verif['is_admissible']} (Violations: {len(verif['admissible_violations'])})")
        print(f"  Consistent: {verif['is_consistent']} (Violations: {len(verif['consistent_violations'])})")

    # 2. Benchmark search algorithms
    print("\n--- Search Algorithm Profiling Results ---")
    algorithms = {
        "BFS": lambda: run_bfs(env, start, goal),
        "DFS": lambda: run_dfs(env, start, goal),
        "UCS": lambda: run_ucs(env, start, goal),
        "A* (Manhattan)": lambda: run_astar(env, start, goal, heuristic_manhattan),
        "A* (Euclidean)": lambda: run_astar(env, start, goal, heuristic_euclidean),
        "Greedy (Manhattan)": lambda: run_greedy(env, start, goal, heuristic_manhattan),
        "IDA* (Manhattan)": lambda: run_ida_star(env, start, goal, heuristic_manhattan)
    }

    print(f"{'Algorithm':<22} | {'Success':<8} | {'Expansions':<10} | {'Time (ms)':<10} | {'Est. Memory (B)':<15}")
    print("-" * 75)
    for name, run_fn in algorithms.items():
        res = run_fn()
        success = str(res["success"])
        expansions = res["expansions"]
        time_ms = f"{res['runtime_ms']:.3f}"
        memory = res["estimated_memory_bytes"]
        print(f"{name:<22} | {success:<8} | {expansions:<10} | {time_ms:<10} | {memory:<15}")

    print("\n----- CO2 PROFILING COMPLETED -----")

if __name__ == "__main__":
    run_profiling()

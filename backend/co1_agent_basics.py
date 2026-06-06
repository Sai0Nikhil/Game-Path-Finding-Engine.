"""
CO1: Agent model (PEAS), environment types; problem formulation (state/action/transition/cost);
knowledge representation types: graphs, trees, rule sets, constraints;
Python essentials for AI algorithms: functions, recursion, classes for state, dataclasses, typing hints, complexity-aware coding;
core DS in Python: dict/set/list, heaps/priority queue;
trace logging & step-by-step reasoning; testing small algorithm units.
"""

import heapq
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple, Optional, Any, Callable

# ==========================================
# 1. TRACE LOGGER & STEP-BY-STEP REASONING
# ==========================================
class TraceLogger:
    """Custom logger to collect step-by-step trace explanations for both CLI and API response."""
    def __init__(self):
        self.logs: List[str] = []

    def log(self, message: str):
        formatted = f"[Trace] {message}"
        self.logs.append(formatted)
        print(formatted)

    def clear(self):
        self.logs.clear()

    def get_logs(self) -> List[str]:
        return self.logs

# Global trace logger for algorithms
trace_logger = TraceLogger()

# ==========================================
# 2. STATE, ACTION, AND TRANSITION FORMULATION
# ==========================================
@dataclass(frozen=True, order=True)
class State:
    """Represents a state in the grid environment.
    Using frozen=True makes it hashable for set operations and dict keys.
    Custom sorting is done primarily by coordinate for priority queue tie-breaking.
    """
    x: int
    y: int

@dataclass(frozen=True)
class Action:
    """Represents an action the agent can execute."""
    name: str
    dx: int
    dy: int

# Define standard movements (Actuators)
ACTIONS = {
    'UP': Action('UP', 0, -1),
    'DOWN': Action('DOWN', 0, 1),
    'LEFT': Action('LEFT', -1, 0),
    'RIGHT': Action('RIGHT', 1, 0),
    'WAIT': Action('WAIT', 0, 0)
}

# ==========================================
# 3. PEAS AGENT MODEL & ENVIRONMENT
# ==========================================
@dataclass
class PEASConfig:
    """PEAS Specification: Performance, Environment, Actuators, Sensors"""
    performance_description: str = (
        "Maximize score: +100 for reaching goal, -1 per step taken, -50 for hitting a trap."
    )
    environment_description: str = (
        "Grid map of size N x M. Contains walls (impassable), dynamic adversaries, and hidden traps."
    )
    actuators_description: str = "Motors to move in 4 cardinal directions (UP, DOWN, LEFT, RIGHT) or WAIT."
    sensors_description: str = "GPS (x,y coordinate), LIDAR (obstacle occupancy), Risk Scanner (noisy signal)."

@dataclass
class GridEnvironment:
    """Represents the environmental system (deterministic vs stochastic, fully vs partially observable)."""
    width: int
    height: int
    walls: Set[State] = field(default_factory=set)
    traps: Set[State] = field(default_factory=set)
    adversaries: Dict[State, str] = field(default_factory=dict) # State -> ID
    
    # Environment characteristics (CO1 Environment Types)
    is_deterministic: bool = True
    is_fully_observable: bool = True
    is_static: bool = True

    def is_valid(self, state: State) -> bool:
        """Constraint: State must be within boundary and not a wall."""
        in_bounds = 0 <= state.x < self.width and 0 <= state.y < self.height
        not_wall = state not in self.walls
        return in_bounds and not_wall

    def transition(self, state: State, action: Action) -> State:
        """Transition model: T(s, a) -> s'"""
        next_state = State(state.x + action.dx, state.y + action.dy)
        if self.is_valid(next_state):
            return next_state
        return state # If invalid, state remains same

    def step_cost(self, from_state: State, action: Action, to_state: State) -> float:
        """Cost function: c(s, a, s') -> float"""
        if from_state == to_state and action.name != 'WAIT':
            return 10.0 # Collision penalty
        
        cost = 1.0 # Base movement cost
        if to_state in self.traps:
            cost += 50.0 # Trap penalty
        return cost

# ==========================================
# 4. KNOWLEDGE REPRESENTATION
# ==========================================
class GraphRepresentation:
    """Explicit Graph Knowledge Representation (Adjacency List)."""
    def __init__(self, env: GridEnvironment):
        self.adj_list: Dict[State, List[Tuple[State, float]]] = {}
        for x in range(env.width):
            for y in range(env.height):
                state = State(x, y)
                if state in env.walls:
                    continue
                self.adj_list[state] = []
                for action in ACTIONS.values():
                    if action.name == 'WAIT':
                        continue
                    next_state = env.transition(state, action)
                    if next_state != state: # Valid move
                        cost = env.step_cost(state, action, next_state)
                        self.adj_list[state].append((next_state, cost))

class TreeNode:
    """Tree Knowledge Representation: Useful for search tree expansions."""
    def __init__(self, state: State, parent: Optional['TreeNode'] = None, action: Optional[Action] = None, path_cost: float = 0.0):
        self.state = state
        self.parent = parent
        self.action = action
        self.path_cost = path_cost
        self.children: List['TreeNode'] = []

    def add_child(self, child_node: 'TreeNode'):
        self.children.append(child_node)

class RuleEngine:
    """Rule Set Knowledge Representation: IF-THEN rules for safety policies."""
    def __init__(self, env: GridEnvironment):
        self.env = env

    def evaluate_safety_rules(self, state: State) -> List[str]:
        rules_fired = []
        # Rule 1: Hit walls
        if state in self.env.walls:
            rules_fired.append("CRITICAL: Position is in a wall boundary.")
        
        # Rule 2: Near adversary
        for adv_state in self.env.adversaries:
            dist = abs(state.x - adv_state.x) + abs(state.y - adv_state.y)
            if dist == 1:
                rules_fired.append(f"WARNING: Adversary nearby at {adv_state}.")
            elif dist == 0:
                rules_fired.append("DANGER: Overlapping with adversary!")

        # Rule 3: Hidden hazard signal
        if state in self.env.traps:
            rules_fired.append("DANGER: Landed on a trap!")

        return rules_fired

# ==========================================
# 5. CORE DATA STRUCTURES & PYTHON ESSENTIALS
# ==========================================
class PriorityQueue:
    """Priority Queue wrapper using Python's heapq (complexity-aware coding, O(log N) operations)."""
    def __init__(self):
        self.elements: List[Tuple[float, int, State]] = []
        self.counter = 0 # Unique ID to serve as a tie-breaker

    def empty(self) -> bool:
        return len(self.elements) == 0

    def put(self, item: State, priority: float):
        heapq.heappush(self.elements, (priority, self.counter, item))
        self.counter += 1

    def get(self) -> State:
        return heapq.heappop(self.elements)[2]

# Recursive path validator demo (Python essential recursion)
def recursive_path_check(state: State, goal: State, visited: Set[State], env: GridEnvironment, depth: int = 0) -> bool:
    """Recursively check if a path exists (DFS style, up to a limited depth)."""
    if state == goal:
        return True
    if depth > 50: # Avoid recursion depth overflow
        return False
    
    visited.add(state)
    for name, action in ACTIONS.items():
        if name == 'WAIT':
            continue
        nxt = env.transition(state, action)
        if nxt not in visited and nxt != state:
            if recursive_path_check(nxt, goal, visited, env, depth + 1):
                return True
    return False

# ==========================================
# 6. TESTING UNITS (For PyCharm execution)
# ==========================================
def run_unit_tests():
    print("----- RUNNING CO1 UNIT TESTS -----")
    trace_logger.clear()
    trace_logger.log("Initializing Test Grid (5x5)")
    
    env = GridEnvironment(
        width=5, 
        height=5, 
        walls={State(1, 1), State(1, 2), State(2, 2)},
        traps={State(3, 3)}
    )
    
    # Test State and Transitions
    s0 = State(0, 0)
    trace_logger.log(f"Starting state: {s0}")
    
    # Test transition constraint
    action_right = ACTIONS['RIGHT']
    s1 = env.transition(s0, action_right)
    trace_logger.log(f"Moved Right -> {s1}")
    assert s1 == State(1, 0), "Should move to (1, 0)"

    # Test wall constraint
    s_wall_test = State(0, 1)
    s_blocked = env.transition(s_wall_test, ACTIONS['RIGHT'])
    trace_logger.log(f"Attempting to move from {s_wall_test} Right (towards wall at 1,1). Result: {s_blocked}")
    assert s_blocked == s_wall_test, "Should block move due to wall constraint at (1, 1)"

    # Test Step Cost
    c_normal = env.step_cost(s0, ACTIONS['RIGHT'], s1)
    c_trap = env.step_cost(State(2, 3), ACTIONS['RIGHT'], State(3, 3))
    trace_logger.log(f"Cost of standard move: {c_normal}, Cost of moving into trap: {c_trap}")
    assert c_normal == 1.0, "Standard step cost should be 1.0"
    assert c_trap == 51.0, "Trap step cost should be 51.0"

    # Test Rule engine
    rules = RuleEngine(env)
    env.adversaries[State(0, 1)] = "patroller_1"
    triggered_rules = rules.evaluate_safety_rules(State(0, 0))
    trace_logger.log(f"Fired rules at (0, 0): {triggered_rules}")
    assert len(triggered_rules) > 0, "Should fire warning for adjacent adversary"

    # Test Priority Queue
    pq = PriorityQueue()
    pq.put(State(0, 0), 10.0)
    pq.put(State(4, 4), 2.5)
    pq.put(State(2, 2), 5.0)
    best = pq.get()
    trace_logger.log(f"Priority queue pop (lowest cost first): {best}")
    assert best == State(4, 4), "Should extract element with priority 2.5"

    # Test recursion
    visited_set: Set[State] = set()
    reachable = recursive_path_check(State(0, 0), State(4, 4), visited_set, env)
    trace_logger.log(f"Recursive check (0,0) -> (4,4) reachable: {reachable}")
    assert reachable is True, "Path should be found recursively"

    print("----- CO1 ALL TESTS PASSED SUCCESSFULLY -----")

if __name__ == "__main__":
    run_unit_tests()

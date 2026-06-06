"""
CO3: CSP modeling; backtracking; constraint propagation (forward checking, arc consistency intuition);
heuristics MRV/degree/LCV; local search for CSP (min-conflicts);
scheduling/timetabling; SAT-intuition (very light) as modeling tool;
explainability: why a constraint failed.
"""

import random
from typing import List, Dict, Set, Tuple, Optional, Any
from co1_agent_basics import State, GridEnvironment, trace_logger

# ==========================================
# 1. CSP PROBLEM REPRESENTATION
# ==========================================
class CSP:
    """
    CSP model for placing K Checkpoints on a Grid.
    Variables: C1, C2, ..., CK (checkpoint variables)
    Domain: Valid cells (non-wall, non-trap, non-start, non-goal)
    Constraints:
      1. Distance constraint: Checkpoints must be at least min_dist apart.
      2. Distance to endpoints: Checkpoints must be at least end_dist from start and goal.
      3. Order constraint: Checkpoints must have progressive X or Y coordinates (to encourage path flow).
    """
    def __init__(self, variables: List[str], domains: Dict[str, List[State]], 
                 neighbors: Dict[str, List[str]], start: State, goal: State, 
                 min_dist: int, end_dist: int):
        self.variables = variables
        self.domains = domains # Variable -> List[State]
        self.neighbors = neighbors # Variable -> List[Variables]
        self.start = start
        self.goal = goal
        self.min_dist = min_dist
        self.end_dist = end_dist

        # Constraints track failures for explainability
        self.failure_reasons: List[str] = []

    def satisfies_constraints(self, var: str, val: State, assignment: Dict[str, State]) -> bool:
        """Checks if assigning value val to variable var is consistent with current assignment."""
        # 1. Check distance to start and goal
        dist_start = abs(val.x - self.start.x) + abs(val.y - self.start.y)
        dist_goal = abs(val.x - self.goal.x) + abs(val.y - self.goal.y)
        if dist_start < self.end_dist:
            return False
        if dist_goal < self.end_dist:
            return False

        # 2. Check pairwise constraints with already assigned neighbors
        for neighbor in self.neighbors.get(var, []):
            if neighbor in assignment:
                neighbor_val = assignment[neighbor]
                # Distance constraint between checkpoints
                dist = abs(val.x - neighbor_val.x) + abs(val.y - neighbor_val.y)
                if dist < self.min_dist:
                    return False
                
                # Order constraint (C_j must have index order flow)
                # If var is lexicographically larger, it should be closer to goal than neighbor
                if var > neighbor:
                    # Let's say it has to be closer to goal than its neighbor
                    dist_neigh_goal = abs(neighbor_val.x - self.goal.x) + abs(neighbor_val.y - self.goal.y)
                    if dist_goal >= dist_neigh_goal:
                        return False
        return True

# ==========================================
# 2. ARC CONSISTENCY (AC-3)
# ==========================================
def run_ac3(csp: CSP) -> bool:
    """
    AC-3 algorithm for arc consistency propagation.
    Reduces domains of variables to satisfy binary constraints before backtracking.
    Returns False if a domain becomes empty (inconsistent), True otherwise.
    """
    queue: List[Tuple[str, str]] = []
    # Initialize queue with all directed arcs
    for v in csp.variables:
        for n in csp.neighbors.get(v, []):
            queue.append((v, n))

    while queue:
        xi, xj = queue.pop(0)
        if revise(csp, xi, xj):
            if not csp.domains[xi]:
                csp.failure_reasons.append(
                    f"AC-3 failure: Domain of {xi} became empty while revising arc ({xi} -> {xj})"
                )
                return False
            for xk in csp.neighbors.get(xi, []):
                if xk != xj:
                    queue.append((xk, xi))
    return True

def revise(csp: CSP, xi: str, xj: str) -> bool:
    """Revises domain of xi to ensure consistency with xj. Returns True if domain is modified."""
    revised = False
    to_remove = []
    for x_val in csp.domains[xi]:
        # Check if there is ANY value in xj's domain that satisfies the pairwise constraint with xi=x_val
        found_match = False
        for y_val in csp.domains[xj]:
            # Simulate a temporary assignment to test compatibility
            temp_assignment = {xj: y_val}
            if csp.satisfies_constraints(xi, x_val, temp_assignment):
                found_match = True
                break
        if not found_match:
            to_remove.append(x_val)
            revised = True

    for val in to_remove:
        csp.domains[xi].remove(val)
    return revised

# ==========================================
# 3. BACKTRACKING SEARCH WITH HEURISTICS
# ==========================================
class BacktrackingSolver:
    def __init__(self, csp: CSP):
        self.csp = csp
        self.steps_count = 0

    def solve(self) -> Optional[Dict[str, State]]:
        trace_logger.log("Initiating CSP Backtracking search...")
        # Preprocess domains with AC-3
        ac3_ok = run_ac3(self.csp)
        if not ac3_ok:
            trace_logger.log("CSP: Preprocessing with AC-3 detected inconsistency. Backtracking aborted.")
            return None
        trace_logger.log("AC-3 completed successfully. Reduced domains pre-search.")
        return self._backtrack({})

    def _select_unassigned_variable(self, assignment: Dict[str, State]) -> str:
        """MRV (Minimum Remaining Values) with Degree Heuristic tie-breaking."""
        unassigned = [v for v in self.csp.variables if v not in assignment]
        
        # 1. MRV: Find variables with minimum domain size
        min_domain_size = min(len(self.csp.domains[v]) for v in unassigned)
        candidates = [v for v in unassigned if len(self.csp.domains[v]) == min_domain_size]

        if len(candidates) == 1:
            return candidates[0]

        # 2. Degree Heuristic: Tie-breaker - variable with most constraints on other unassigned variables
        def degree(v: str) -> int:
            return sum(1 for neighbor in self.csp.neighbors.get(v, []) if neighbor not in assignment)

        return max(candidates, key=degree)

    def _order_domain_values(self, var: str, assignment: Dict[str, State]) -> List[State]:
        """LCV (Least Constraining Value) Heuristic."""
        # For simplicity, count how many domain values are ruled out in neighbor variables
        def count_eliminations(val: State) -> int:
            eliminated = 0
            temp_assignment = assignment.copy()
            temp_assignment[var] = val
            for neighbor in self.csp.neighbors.get(var, []):
                if neighbor not in assignment:
                    for n_val in self.csp.domains[neighbor]:
                        # If assigning val to var makes n_val invalid, it's an elimination
                        if not self.csp.satisfies_constraints(neighbor, n_val, temp_assignment):
                            eliminated += 1
            return eliminated

        return sorted(self.csp.domains[var], key=count_eliminations)

    def _backtrack(self, assignment: Dict[str, State]) -> Optional[Dict[str, State]]:
        self.steps_count += 1
        if len(assignment) == len(self.csp.variables):
            return assignment

        var = self._select_unassigned_variable(assignment)
        ordered_vals = self._order_domain_values(var, assignment)

        if not ordered_vals:
            self.csp.failure_reasons.append(
                f"Backtrack failure: Variable {var} has no valid values left in domain."
            )

        for val in ordered_vals:
            if self.csp.satisfies_constraints(var, val, assignment):
                assignment[var] = val
                
                # Forward checking: temporarily reduce domains of neighbors
                saved_domains = {n: list(self.csp.domains[n]) for n in self.csp.neighbors.get(var, []) if n not in assignment}
                forward_check_ok = True
                
                # Check neighbors' domains
                for neighbor in saved_domains.keys():
                    # Keep only consistent values
                    self.csp.domains[neighbor] = [
                        n_val for n_val in self.csp.domains[neighbor]
                        if self.csp.satisfies_constraints(neighbor, n_val, assignment)
                    ]
                    if not self.csp.domains[neighbor]:
                        forward_check_ok = False
                        self.csp.failure_reasons.append(
                            f"Forward checking failed: Domain of neighbor {neighbor} wiped out by assigning {var} -> {val}"
                        )
                        break

                if forward_check_ok:
                    result = self._backtrack(assignment)
                    if result is not None:
                        return result

                # Backtrack: restore domains and delete assignment
                for neighbor, domain_values in saved_domains.items():
                    self.csp.domains[neighbor] = domain_values
                del assignment[var]

        return None

# ==========================================
# 4. LOCAL SEARCH (MIN-CONFLICTS)
# ==========================================
class MinConflictsSolver:
    def __init__(self, csp: CSP, max_steps: int = 1000):
        self.csp = csp
        self.max_steps = max_steps

    def solve(self) -> Optional[Dict[str, State]]:
        trace_logger.log("Initiating Min-Conflicts Local Search...")
        
        # 1. Initialize assignment randomly from domains (ensure non-empty)
        assignment: Dict[str, State] = {}
        for var in self.csp.variables:
            if not self.csp.domains[var]:
                trace_logger.log(f"Min-Conflicts aborted: Empty domain for {var}")
                return None
            assignment[var] = random.choice(self.csp.domains[var])

        for step in range(self.max_steps):
            # Find conflicting variables
            conflicted_vars = []
            for var in self.csp.variables:
                if not self.csp.satisfies_constraints(var, assignment[var], self._exclude(assignment, var)):
                    conflicted_vars.append(var)

            # If no conflicts, solution found
            if not conflicted_vars:
                trace_logger.log(f"Min-Conflicts: Solution found in {step} steps.")
                return assignment

            # Choose a conflicted variable randomly
            var = random.choice(conflicted_vars)
            
            # Find value that minimizes conflicts
            best_val = assignment[var]
            min_conflicts = float('inf')
            best_candidates = []

            for val in self.csp.domains[var]:
                temp_assign = assignment.copy()
                temp_assign[var] = val
                conflicts = self._count_conflicts(temp_assign)
                if conflicts < min_conflicts:
                    min_conflicts = conflicts
                    best_candidates = [val]
                elif conflicts == min_conflicts:
                    best_candidates.append(val)

            # Assign value
            assignment[var] = random.choice(best_candidates)

        trace_logger.log(f"Min-Conflicts: Failed to find solution within {self.max_steps} steps.")
        return None

    def _exclude(self, d: Dict[str, State], key: str) -> Dict[str, State]:
        return {k: v for k, v in d.items() if k != key}

    def _count_conflicts(self, assignment: Dict[str, State]) -> int:
        conflicts = 0
        # Check start/goal boundary violations
        for var, val in assignment.items():
            dist_start = abs(val.x - self.csp.start.x) + abs(val.y - self.csp.start.y)
            dist_goal = abs(val.x - self.csp.goal.x) + abs(val.y - self.csp.goal.y)
            if dist_start < self.csp.end_dist:
                conflicts += 1
            if dist_goal < self.csp.end_dist:
                conflicts += 1

            # Check neighbors
            for neighbor in self.csp.neighbors.get(var, []):
                neighbor_val = assignment[neighbor]
                dist = abs(val.x - neighbor_val.x) + abs(val.y - neighbor_val.y)
                if dist < self.csp.min_dist:
                    conflicts += 1
                
                # Order violation
                if var > neighbor:
                    dist_neigh_goal = abs(neighbor_val.x - self.csp.goal.x) + abs(neighbor_val.y - self.csp.goal.y)
                    if dist_goal >= dist_neigh_goal:
                        conflicts += 1
        return conflicts

# ==========================================
# 5. SAT-INTUITION MODELING (LIGHT)
# ==========================================
def sat_intuition_check(csp: CSP) -> str:
    """Provides lightweight explanation mapping our CSP to a boolean SAT problem.
    Variables represented as: X_v_c (Variable v is at cell c).
    Clause types:
      1. AtLeastOne: (X_v_c1 V X_v_c2 V ...)
      2. AtMostOne: (~X_v_ci V ~X_v_cj) for all ci != cj.
      3. Distance Exclusion clauses: (~X_v1_c1 V ~X_v2_c2) if distance(c1, c2) < min_dist.
    """
    sample_clauses = []
    # AtLeastOne for variable C1
    v = "C1"
    cells = csp.domains[v][:3] # Take first 3 for representation
    clause1 = " V ".join([f"{v}_at_{c.x}_{c.y}" for c in cells]) + " V ..."
    sample_clauses.append(f"AtLeastOne Clause: ({clause1})")

    # Conflict clause between C1 and C2
    c1_cell = State(0, 0)
    c2_cell = State(0, 1) # Adjacent cell, violates min_dist (min_dist=2)
    sample_clauses.append(f"Conflict Exclusion Clause: (~C1_at_0_0 V ~C2_at_0_1)")

    intuition_str = (
        "--- SAT Intuition Mapping ---\n"
        f"Mapping CSP with {len(csp.variables)} variables to Boolean Satisfiability (SAT).\n"
        + "\n".join(sample_clauses)
    )
    return intuition_str

# ==========================================
# 6. PYCHARM EXECUTION & TESTING
# ==========================================
def test_csp_solvers():
    print("----- RUNNING CO3 CSP SOLVER TESTS -----")
    trace_logger.clear()

    # Create map variables and setup
    start = State(0, 0)
    goal = State(6, 6)
    
    # Domain: all cells in 7x7 grid except start/goal and some simulated walls/traps
    valid_cells = []
    walls = {State(2, 2), State(3, 3), State(4, 4)}
    traps = {State(1, 5)}
    
    for x in range(7):
        for y in range(7):
            cell = State(x, y)
            if cell != start and cell != goal and cell not in walls and cell not in traps:
                valid_cells.append(cell)

    # Let's place 3 checkpoints: C1, C2, C3
    variables = ["C1", "C2", "C3"]
    
    # Adjacency/constraints: C1 neighbors C2, C2 neighbors C3, C1 neighbors C3 (fully connected constraint graph)
    neighbors = {
        "C1": ["C2", "C3"],
        "C2": ["C1", "C3"],
        "C3": ["C1", "C2"]
    }

    # Setup CSP: checkpoints must be >= 2 steps apart, and >= 1 step away from start/goal
    csp_instance = CSP(
        variables=variables,
        domains={v: list(valid_cells) for v in variables},
        neighbors=neighbors,
        start=start,
        goal=goal,
        min_dist=2,
        end_dist=1
    )

    # 1. Run Backtracking Solver
    solver_bt = BacktrackingSolver(csp_instance)
    solution_bt = solver_bt.solve()
    
    trace_logger.log(f"Backtracking Solution found: {solution_bt}")
    if solution_bt:
        assert len(solution_bt) == 3, "Should assign all 3 checkpoints"
        for v, val in solution_bt.items():
            assert val != start and val != goal, "Checkpoint cannot be start or goal"
    else:
        print("Failure log traces:\n", "\n".join(csp_instance.failure_reasons))

    # 2. Run Min-Conflicts Solver
    # Re-initialize domains (since AC-3 in backtracking solver modified them in-place)
    csp_instance_mc = CSP(
        variables=variables,
        domains={v: list(valid_cells) for v in variables},
        neighbors=neighbors,
        start=start,
        goal=goal,
        min_dist=2,
        end_dist=1
    )
    solver_mc = MinConflictsSolver(csp_instance_mc)
    solution_mc = solver_mc.solve()
    trace_logger.log(f"Min-Conflicts Solution found: {solution_mc}")

    # 3. Print SAT Intuition
    sat_info = sat_intuition_check(csp_instance)
    print(sat_info)

    # 4. Demonstrate Failure Explainability
    # Create an impossible CSP instance (e.g. min_dist=10 on 7x7 grid)
    impossible_csp = CSP(
        variables=variables,
        domains={v: list(valid_cells) for v in variables},
        neighbors=neighbors,
        start=start,
        goal=goal,
        min_dist=10, # IMPOSSIBLE distance on 7x7 map
        end_dist=2
    )
    solver_fail = BacktrackingSolver(impossible_csp)
    fail_sol = solver_fail.solve()
    trace_logger.log(f"Impossible CSP Solved? {fail_sol is not None}")
    trace_logger.log(f"Failure reasoning sample:\n{impossible_csp.failure_reasons[-1]}")

    print("----- CO3 CSP TESTS COMPLETED -----")

if __name__ == "__main__":
    test_csp_solvers()

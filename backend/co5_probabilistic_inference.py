"""
CO5: Probability review only as required; Bayes rule; Bayesian networks (structure, CPT);
inference by variable elimination (worked examples), belief propagation intuition;
sampling inference (rejection/likelihood weighting concept); Markov chains & HMM intuition for tracking;
sensor fusion reasoning cases; uncertainty-aware decisions (expected utility concept).
"""

import random
from typing import List, Dict, Set, Tuple, Optional, Any
from co1_agent_basics import State, Action, ACTIONS, GridEnvironment, trace_logger

# ==========================================
# 1. BAYESIAN NETWORK & VARIABLE ELIMINATION
# ==========================================
class BayesNetNode:
    """Represents a node in a Bayesian Network with its CPT (Conditional Probability Table)."""
    def __init__(self, name: str, parents: List[str], cpt: Dict[Tuple[bool, ...], float]):
        self.name = name
        self.parents = parents
        # cpt format: key is a tuple of parent values (True/False), value is P(Node=True | Parents)
        # For nodes with no parents, key is empty tuple ()
        self.cpt = cpt

    def get_prob(self, val: bool, parent_vals: Dict[str, bool]) -> float:
        parent_tuple = tuple(parent_vals[p] for p in self.parents)
        p_true = self.cpt[parent_tuple]
        return p_true if val else (1.0 - p_true)

class Factor:
    """A factor represents a multi-dimensional table over variables, used in Variable Elimination."""
    def __init__(self, variables: List[str], values: Dict[Tuple[bool, ...], float]):
        self.variables = variables
        self.values = values # key is tuple of bools matching variables order, value is float

    def restrict(self, var: str, value: bool) -> 'Factor':
        """Restricts a variable to a specific value, reducing the factor's dimensions."""
        if var not in self.variables:
            return self
        
        idx = self.variables.index(var)
        new_vars = [v for v in self.variables if v != var]
        new_values = {}

        for k, v in self.values.items():
            if k[idx] == value:
                new_key = k[:idx] + k[idx+1:]
                new_values[new_key] = v

        return Factor(new_vars, new_values)

    def multiply(self, other: 'Factor') -> 'Factor':
        """Multiplies this factor by another factor."""
        new_vars = list(set(self.variables) | set(other.variables))
        new_values = {}

        # Generate all assignments for the union of variables
        def get_all_assignments(vars_list: List[str]) -> List[Dict[str, bool]]:
            if not vars_list:
                return [{}]
            first = vars_list[0]
            rest = get_all_assignments(vars_list[1:])
            res = []
            for r in rest:
                res.append({first: True, **r})
                res.append({first: False, **r})
            return res

        assignments = get_all_assignments(new_vars)
        for assign in assignments:
            # Get key for self
            self_key = tuple(assign[v] for v in self.variables)
            other_key = tuple(assign[v] for v in other.variables)
            
            val_self = self.values.get(self_key, 1.0)
            val_other = other.values.get(other_key, 1.0)
            
            new_key = tuple(assign[v] for v in new_vars)
            new_values[new_key] = val_self * val_other

        return Factor(new_vars, new_values)

    def sum_out(self, var: str) -> 'Factor':
        """Sums out a variable, removing it from the factor."""
        if var not in self.variables:
            return self
        
        idx = self.variables.index(var)
        new_vars = [v for v in self.variables if v != var]
        new_values: Dict[Tuple[bool, ...], float] = {}

        for k, v in self.values.items():
            new_key = k[:idx] + k[idx+1:]
            new_values[new_key] = new_values.get(new_key, 0.0) + v

        return Factor(new_vars, new_values)

    def normalize(self) -> 'Factor':
        """Normalizes factor values so they sum to 1.0."""
        total = sum(self.values.values())
        if total == 0:
            return self
        normalized_values = {k: v / total for k, v in self.values.items()}
        return Factor(self.variables, normalized_values)

    def __repr__(self) -> str:
        lines = [f"Factor({self.variables}):"]
        for k, v in self.values.items():
            assignment = ", ".join(f"{var}={val}" for var, val in zip(self.variables, k))
            lines.append(f"  [{assignment}] -> {v:.4f}")
        return "\n".join(lines)


def variable_elimination(nodes: Dict[str, BayesNetNode], query: str, evidence: Dict[str, bool]) -> Factor:
    """
    Executes exact inference using Variable Elimination.
    Provides worked reasoning logs to trace step-by-step reduction.
    """
    trace_logger.log(f"Starting Variable Elimination for Query={query} given Evidence={evidence}")
    
    # 1. Initialize factors from node CPTs
    factors: List[Factor] = []
    for name, node in nodes.items():
        # Build factor for P(Node | Parents)
        vars_in_factor = [node.name] + node.parents
        values = {}
        
        # Generate assignments
        def gen_vals(vars_list: List[str], current: Dict[str, bool]):
            if not vars_list:
                node_val = current[node.name]
                p_vals = current
                p_true = node.cpt[tuple(p_vals[p] for p in node.parents)]
                prob = p_true if node_val else (1.0 - p_true)
                key = tuple(current[v] for v in vars_in_factor)
                values[key] = prob
                return
            first = vars_list[0]
            gen_vals(vars_list[1:], {first: True, **current})
            gen_vals(vars_list[1:], {first: False, **current})

        gen_vals(vars_in_factor, {})
        factors.append(Factor(vars_in_factor, values))

    # 2. Restrict factors according to evidence
    for var, val in evidence.items():
        trace_logger.log(f"Restricting factors for evidence {var} = {val}")
        factors = [f.restrict(var, val) for f in factors]
        # Remove empty factors that have no variables left
        factors = [f for f in factors if f.variables]

    # 3. Sum out hidden variables one by one
    hidden_vars = [v for v in nodes.keys() if v != query and v not in evidence]
    trace_logger.log(f"Hidden variables to eliminate: {hidden_vars}")
    
    for var in hidden_vars:
        # Collect factors containing var
        relevant_factors = [f for f in factors if var in f.variables]
        if not relevant_factors:
            continue
        
        # Multiply them together
        trace_logger.log(f"Multiplying factors containing {var}...")
        combined = relevant_factors[0]
        for f in relevant_factors[1:]:
            combined = combined.multiply(f)
        
        # Sum out the variable
        trace_logger.log(f"Summing out {var} from factor...")
        summed = combined.sum_out(var)
        
        # Update factors list
        factors = [f for f in factors if var not in f.variables]
        if summed.variables:
            factors.append(summed)

    # 4. Multiply remaining factors and normalize
    if not factors:
        return Factor([query], {(True,): 0.5, (False,): 0.5})
    
    final_factor = factors[0]
    for f in factors[1:]:
        final_factor = final_factor.multiply(f)
        
    normalized = final_factor.normalize()
    trace_logger.log(f"Final normalized distribution:\n{normalized}")
    return normalized

# ==========================================
# 2. SAMPLING INFERENCE: LIKELIHOOD WEIGHTING
# ==========================================
def likelihood_weighting(nodes: Dict[str, BayesNetNode], query: str, evidence: Dict[str, bool], num_samples: int = 1000) -> Dict[bool, float]:
    """
    Approximate inference via Likelihood Weighting.
    Samples non-evidence variables topologically and weights samples by evidence likelihood.
    """
    # Topological sort (Zone -> Trap -> Sensor)
    # For our simple network, the order is: Zone (Z), Trap (T), Sensor (S)
    topological_order = ["Zone", "Trap", "Sensor"]
    
    weights: Dict[bool, float] = {True: 0.0, False: 0.0}
    
    for _ in range(num_samples):
        sample: Dict[str, bool] = {}
        w = 1.0
        
        for var in topological_order:
            node = nodes[var]
            if var in evidence:
                # Evidence variable: fix value and adjust weight
                val = evidence[var]
                sample[var] = val
                w *= node.get_prob(val, sample)
            else:
                # Query/Hidden variable: sample from distribution
                p_true = node.cpt[tuple(sample[p] for p in node.parents)]
                sampled_val = (random.random() < p_true)
                sample[var] = sampled_val
                
        # Accumulate weights
        query_val = sample[query]
        weights[query_val] += w

    total_weight = sum(weights.values())
    if total_weight == 0:
        return {True: 0.5, False: 0.5}
    return {k: v / total_weight for k, v in weights.items()}

# ==========================================
# 3. HMM FILTERING FOR ADVERSARY TRACKING
# ==========================================
class HMMTracker:
    """
    HMM tracking of a dynamic adversary.
    Hidden State: Actual State(x,y) of the adversary.
    Observation: Noisy sensor blip State(x,y).
    """
    def __init__(self, env: GridEnvironment):
        self.env = env
        # Prior: uniform distribution over all valid grid cells
        self.valid_states = [State(x, y) for x in range(env.width) for y in range(env.height) if env.is_valid(State(x, y))]
        n = len(self.valid_states)
        self.belief: Dict[State, float] = {s: 1.0 / n for s in self.valid_states}

    def predict(self):
        """Markov Transition: Update belief using motion model P(X_t | X_t-1)."""
        new_belief = {s: 0.0 for s in self.valid_states}
        
        for s_prev, prob_prev in self.belief.items():
            if prob_prev == 0:
                continue
            
            # Transition profile: 
            # 60% stays in place or moves toward closest grid direction, 40% moves to any adjacent cells
            neighbors = []
            for act in ACTIONS.values():
                if act.name == 'WAIT':
                    continue
                nxt = self.env.transition(s_prev, act)
                if nxt != s_prev:
                    neighbors.append(nxt)
            
            if not neighbors:
                new_belief[s_prev] += prob_prev
                continue
                
            # Distribute probabilities
            # 20% stay in place
            new_belief[s_prev] += prob_prev * 0.2
            
            # 80% split among neighbors
            share = (prob_prev * 0.8) / len(neighbors)
            for nxt in neighbors:
                if nxt in new_belief:
                    new_belief[nxt] += share

        self.belief = new_belief

    def update(self, noisy_blip: State):
        """Sensor Update: Update belief using observation model P(E_t | X_t)."""
        new_belief = {}
        total = 0.0
        
        for s, prob in self.belief.items():
            # Emission probability: decays with Manhattan distance from noisy blip
            dist = abs(s.x - noisy_blip.x) + abs(s.y - noisy_blip.y)
            # Probability formula: P(Sensor=blip | State=s) = 0.6^dist
            sensor_likelihood = math.pow(0.5, dist)
            
            post_prob = prob * sensor_likelihood
            new_belief[s] = post_prob
            total += post_prob

        # Normalize
        if total > 0:
            self.belief = {s: p / total for s, p in new_belief.items()}
        else:
            # Reset to uniform if anomaly occurs
            self.belief = {s: 1.0 / len(self.valid_states) for s in self.valid_states}

# ==========================================
# 4. SENSOR FUSION & EXPECTED UTILITY
# ==========================================
def calculate_expected_utility(
    action: Action,
    curr_state: State,
    goal: State,
    env: GridEnvironment,
    trap_prob_map: Dict[State, float],
    adversary_belief: Dict[State, float]
) -> float:
    """
    Sensor Fusion & Bounded Rationality Decision:
    Combines Bayes Net trap estimates and HMM adversary location beliefs to evaluate Expected Utility of a move.
    EU(a) = P(Safe) * U(Safe) + P(Trap) * U(Trap) + P(Adversary) * U(Caught)
    """
    next_state = env.transition(curr_state, action)
    
    # 1. Base Utility: Step cost and distance to goal reward
    dist = abs(next_state.x - goal.x) + abs(next_state.y - goal.y)
    u_safe = 100.0 - 2.0 * dist # Standard utility of cell
    
    # 2. Risk 1: Hidden Trap (Bayes Net)
    p_trap = trap_prob_map.get(next_state, 0.05) # Default prior if not computed
    u_trap = -150.0 # High penalty
    
    # 3. Risk 2: Adversary Collision (HMM Tracker)
    p_adversary = adversary_belief.get(next_state, 0.0)
    u_caught = -1000.0 # Catastrophic penalty
    
    # 4. Fusion Calculation
    p_safe = (1.0 - p_trap) * (1.0 - p_adversary)
    
    expected_val = (p_safe * u_safe) + (p_trap * u_trap) + (p_adversary * u_caught)
    return expected_val

# ==========================================
# 5. PYCHARM RUNNER & VERIFICATION
# ==========================================
def run_probabilistic_tests():
    print("----- RUNNING CO5 PROBABILISTIC INFERENCE TESTS -----")
    trace_logger.clear()

    # 1. Initialize Bayesian Network for Cell Trap Risk
    # Network structure: Zone -> Trap -> Sensor
    # Zone: True = High Risk Region, False = Low Risk Region
    # Trap: True = Cell has trap, False = Cell is safe
    # Sensor: True = Sensor fires spikes detected, False = Sensor quiet
    
    zone_node = BayesNetNode(name="Zone", parents=[], cpt={(): 0.2}) # 20% cells are in high-risk zones
    
    trap_node = BayesNetNode(name="Trap", parents=["Zone"], cpt={
        (True,): 0.8,   # 80% traps in high-risk zones
        (False,): 0.1   # 10% traps in low-risk zones
    })
    
    sensor_node = BayesNetNode(name="Sensor", parents=["Trap"], cpt={
        (True,): 0.9,   # 90% true positive rate
        (False,): 0.15  # 15% false alarm rate (false positive)
    })

    network = {"Zone": zone_node, "Trap": trap_node, "Sensor": sensor_node}

    # Worked Example: Given Sensor is Active, what is P(Trap)?
    exact_res = variable_elimination(network, query="Trap", evidence={"Sensor": True})
    print("\n--- Exact Inference (Variable Elimination) ---")
    print(exact_res)

    # Validate results using approximate sampling
    approx_res = likelihood_weighting(network, query="Trap", evidence={"Sensor": True}, num_samples=10000)
    print("\n--- Approximate Sampling (Likelihood Weighting) ---")
    print(f"P(Trap=True | Sensor=True) ~ {approx_res[True]:.4f}")
    print(f"P(Trap=False | Sensor=True) ~ {approx_res[False]:.4f}")

    assert abs(exact_res.values[(True,)] - approx_res[True]) < 0.05, "Sampling estimate should be close to exact VE"

    # 2. Test HMM Adversary Tracking
    env = GridEnvironment(width=5, height=5)
    tracker = HMMTracker(env)
    
    trace_logger.log(f"Initial belief state at (2,2): {tracker.belief[State(2,2)]:.4f}")
    
    # Simulate Predict and Update steps
    tracker.predict()
    trace_logger.log("HMM Step: Predict completed (motion drift applied)")
    
    sensor_blip = State(3, 3)
    tracker.update(sensor_blip)
    trace_logger.log(f"HMM Step: Update completed with noisy sensor blip at {sensor_blip}")
    
    # State near sensor blip should have highest probability
    best_guess = max(tracker.belief, key=tracker.belief.get)
    trace_logger.log(f"HMM Tracker: Most likely adversary location: {best_guess} (Belief={tracker.belief[best_guess]:.4f})")
    assert best_guess in {State(3,3), State(3,2), State(2,3), State(4,3), State(3,4)}, "Best guess should be close to sensor blip"

    # 3. Expected Utility Selection
    # Setup simulated risk profiles
    trap_prob_map = {State(1, 0): 0.85, State(0, 1): 0.05} # Cell (1,0) has high trap probability
    adversary_belief = {State(1, 0): 0.0, State(0, 1): 0.0}
    
    eu_move_x = calculate_expected_utility(ACTIONS['RIGHT'], State(0,0), State(2,0), env, trap_prob_map, adversary_belief)
    eu_move_y = calculate_expected_utility(ACTIONS['DOWN'], State(0,0), State(2,0), env, trap_prob_map, adversary_belief)
    
    trace_logger.log(f"Expected Utility moving RIGHT (Trap risk 85%): {eu_move_x:.2f}")
    trace_logger.log(f"Expected Utility moving DOWN (Trap risk 5%): {eu_move_y:.2f}")
    
    assert eu_move_y > eu_move_x, "Agent should choose DOWN to maximize expected utility"

    print("----- CO5 ALL PROBABILISTIC TESTS PASSED SUCCESSFULY -----")

if __name__ == "__main__":
    run_probabilistic_tests()

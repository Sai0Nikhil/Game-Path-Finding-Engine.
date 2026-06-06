"""
CO6: Combine search + CSP + probabilistic inference + decision logic;
hybrid architectures (rule + search + probabilistic);
explainable reasoning traces; performance engineering and failure analysis;
ethics/limitations (technical: bias in heuristics, uncertainty miscalibration).
"""

import sys
from typing import List, Dict, Set, Tuple, Optional, Any

# Import previous CO structures
from co1_agent_basics import State, Action, ACTIONS, GridEnvironment, trace_logger
from co2_classical_search import run_astar, heuristic_manhattan
from co3_csp_solver import CSP, BacktrackingSolver
from co4_adversarial_search import AdversarialGameState, expectimax_decision
from co5_probabilistic_inference import BayesNetNode, variable_elimination, HMMTracker, calculate_expected_utility

# ==========================================
# 1. HYBRID PATHFINDING ARCHITECTURE
# ==========================================
class HybridGameEngine:
    """
    Integrates Search + CSP + Probabilistic Tracking + Decision Logic.
    
    Architecture Workflow:
      1. CSP: Solves checkpoint locations on the map that the agent must visit in order.
      2. HMM: Tracks the dynamic adversary location belief using noisy sensors.
      3. Bayes Net: Estimates trap probabilities dynamically as the agent senses spike triggers.
      4. Decision Logic: Calculates Expected Utility to adapt path costs dynamically.
      5. Routing: Uses A* to find the best path through checkpoints, avoiding high-risk zones.
      6. Adversarial Lookahead: If the adversary gets close, Expectimax determines local evasion.
    """
    def __init__(self, width: int, height: int, start: State, goal: State, 
                 walls: Set[State], traps: Set[State], min_checkpoint_dist: int = 2):
        self.env = GridEnvironment(width, height, walls=walls, traps=traps)
        self.start = start
        self.goal = goal
        self.current_pos = start
        self.min_checkpoint_dist = min_checkpoint_dist

        # Probabilistic Bayes Net setup for Trap risk
        self.zone_node = BayesNetNode(name="Zone", parents=[], cpt={(): 0.25})
        self.trap_node = BayesNetNode(name="Trap", parents=["Zone"], cpt={(True,): 0.7, (False,): 0.08})
        self.sensor_node = BayesNetNode(name="Sensor", parents=["Trap"], cpt={(True,): 0.85, (False,): 0.12})
        self.bayes_net = {"Zone": self.zone_node, "Trap": self.trap_node, "Sensor": self.sensor_node}
        
        # Keep track of active sensor readings for cells
        self.cell_sensors: Dict[State, bool] = {}
        # Dynamic cache of computed trap probabilities
        self.trap_probabilities: Dict[State, float] = {t: 0.1 for t in traps}

        # HMM Tracker for adversary
        self.hmm_tracker = HMMTracker(self.env)
        self.adversary_actual_pos = State(width - 1, height - 1) # Starts at corner

        # Checkpoint variables
        self.checkpoints: List[State] = []

    def setup_csp_checkpoints(self) -> bool:
        """Runs CSP backtracking solver to place 2 safety checkpoints between start and goal."""
        trace_logger.log("[Hybrid Engine] [Phase 1: CSP] Placing path safety checkpoints...")
        
        # Domain: all walkable cells except start, goal, and traps
        valid_cells = []
        for x in range(self.env.width):
            for y in range(self.env.height):
                cell = State(x, y)
                if self.env.is_valid(cell) and cell != self.start and cell != self.goal and cell not in self.env.traps:
                    valid_cells.append(cell)

        variables = ["Checkpoint_1", "Checkpoint_2"]
        neighbors = {"Checkpoint_1": ["Checkpoint_2"], "Checkpoint_2": ["Checkpoint_1"]}

        csp_model = CSP(
            variables=variables,
            domains={v: list(valid_cells) for v in variables},
            neighbors=neighbors,
            start=self.start,
            goal=self.goal,
            min_dist=self.min_checkpoint_dist,
            end_dist=1
        )

        solver = BacktrackingSolver(csp_model)
        solution = solver.solve()

        if solution:
            # Sort checkpoints so Checkpoint_1 is closer to start
            self.checkpoints = [solution["Checkpoint_1"], solution["Checkpoint_2"]]
            trace_logger.log(f"[CSP Success] Positioned Checkpoints: {self.checkpoints}")
            return True
        else:
            trace_logger.log("[CSP Failure] Unable to place checkpoints satisfying constraints. Proceeding without them.")
            return False

    def update_sensor_observations(self, sensor_readings: Dict[State, bool]):
        """Updates sensor readings and recalculates cell trap probabilities using Bayes Net exact inference."""
        trace_logger.log("[Hybrid Engine] [Phase 2: Bayes Net] Fusing sensor feedback...")
        self.cell_sensors.update(sensor_readings)

        for cell, active in sensor_readings.items():
            # Run Variable Elimination: P(Trap | Sensor = active)
            factor_res = variable_elimination(self.bayes_net, query="Trap", evidence={"Sensor": active})
            # extract P(Trap=True)
            p_true = factor_res.values.get((True,), 0.05)
            self.trap_probabilities[cell] = p_true
            trace_logger.log(f"Bayes Net Inference: P(Trap at {cell} | Sensor={active}) = {p_true:.3f}")

    def update_adversary_tracking(self, noisy_blip: State):
        """HMM filter tracking step."""
        trace_logger.log(f"[Hybrid Engine] [Phase 3: HMM] Tracking adversary with blip at {noisy_blip}...")
        self.hmm_tracker.predict()
        self.hmm_tracker.update(noisy_blip)
        
        # Simulate adversary actual move (closer to agent)
        best_move = self.adversary_actual_pos
        min_dist = float('inf')
        for act in ACTIONS.values():
            if act.name == 'WAIT':
                continue
            nxt = self.env.transition(self.adversary_actual_pos, act)
            dist = abs(nxt.x - self.current_pos.x) + abs(nxt.y - self.current_pos.y)
            if dist < min_dist:
                min_dist = dist
                best_move = nxt
        self.adversary_actual_pos = best_move

    def compute_hybrid_path(self) -> List[State]:
        """
        Computes the complete routing path.
        Uses A* Search, but modifies the step costs dynamically based on the Expected Utility of each cell,
        integrating our probabilistic trap risk and adversary location beliefs.
        """
        trace_logger.log("[Hybrid Engine] [Phase 4: Decision-Logic Pathfinding] Re-routing path...")
        
        # Build path targets: Start -> Checkpoint 1 -> Checkpoint 2 -> Goal
        targets = [self.current_pos]
        for cp in self.checkpoints:
            if cp not in targets:
                targets.append(cp)
        if self.goal not in targets:
            targets.append(self.goal)

        full_path: List[State] = []

        # Define custom cost function that fuses probabilities
        def custom_step_cost(from_s: State, action: Action, to_s: State) -> float:
            # EU values range from -1000 to +100.
            # We want cost to be positive. If EU is high (+100), cost is low (1.0).
            # If EU is extremely negative (-1000), cost is massive (1000.0).
            eu = calculate_expected_utility(
                action, from_s, self.goal, self.env, 
                self.trap_probabilities, self.hmm_tracker.belief
            )
            # Map expected utility to cost
            cost = max(1.0, 100.0 - eu)
            return cost

        # Override the step_cost function of our env temporarily
        original_step_cost = self.env.step_cost
        self.env.step_cost = custom_step_cost

        # Perform sequential A* searches between sub-goals
        success = True
        for i in range(len(targets) - 1):
            sub_start = targets[i]
            sub_goal = targets[i+1]
            
            res = run_astar(self.env, sub_start, sub_goal, heuristic_manhattan)
            if res["success"]:
                # Path contains list of (State, Action)
                segment = [state for state, _ in res["path"]]
                if i > 0:
                    segment = segment[1:] # Avoid duplicating sub-goals
                full_path.extend(segment)
            else:
                success = False
                break

        # Restore original step cost
        self.env.step_cost = original_step_cost

        if success:
            trace_logger.log(f"[Decision Success] Calculated optimal utility-aware path: {full_path}")
            return full_path
        else:
            trace_logger.log("[Decision Failure] Standard utility routing blocked by obstacles/risks. Recalculating path directly...")
            # Fallback to standard A* ignoring trap costs
            fallback_res = run_astar(self.env, self.current_pos, self.goal, heuristic_manhattan)
            if fallback_res["success"]:
                return [s for s, _ in fallback_res["path"]]
            return []

    def execute_next_step(self, sensor_readings: Dict[State, bool], noisy_blip: State) -> Tuple[State, str]:
        """
        Executes one movement step of the hybrid engine.
        If adversary is too close (distance <= 2), triggers Expectimax lookahead (CO4) for tactical evasion.
        Otherwise, follows the global utility path.
        """
        trace_logger.log(f"\n--- Executive Step Initiated. Agent at {self.current_pos} ---")
        
        # 1. Update belief models
        self.update_sensor_observations(sensor_readings)
        self.update_adversary_tracking(noisy_blip)

        # 2. Check for tactical adversary threat (Distance <= 2)
        dist_adv = abs(self.current_pos.x - self.adversary_actual_pos.x) + abs(self.current_pos.y - self.adversary_actual_pos.y)
        
        if dist_adv <= 2:
            trace_logger.log(f"[TACTICAL THREAT] Adversary is at {self.adversary_actual_pos} (distance {dist_adv}). Triggering Expectimax evasion...")
            
            # Setup adversarial game state
            game_state = AdversarialGameState(
                agent_pos=self.current_pos,
                adversary_pos=self.adversary_actual_pos,
                turn='MAX',
                env=self.env,
                goal=self.goal
            )
            # Run Expectimax with depth 3
            evasion_action, score, _ = expectimax_decision(game_state, depth_limit=3)
            next_pos = self.env.transition(self.current_pos, evasion_action)
            reason = f"Adversary too close! Triggered Expectimax. Evasion Action chosen: {evasion_action.name} (Value: {score:.2f})"
            self.current_pos = next_pos
            return next_pos, reason

        # 3. Else, route globally
        path = self.compute_hybrid_path()
        if len(path) > 1:
            next_pos = path[1]
            reason = f"Following optimal utility path towards checkpoint/goal. Moving to {next_pos}."
            self.current_pos = next_pos
            return next_pos, reason
        else:
            reason = "No path found! Agent stands still."
            return self.current_pos, reason

# ==========================================
# 2. ETHICS & LIMITATIONS DISCUSSION
# ==========================================
def print_ethical_and_failure_analysis():
    analysis = """
=============================================================================
             TECHNICAL ETHICS & FAILURE ANALYSIS (CO6)
=============================================================================

1. BIAS IN HEURISTICS (CO2 Limitations)
   - Admissibility Bias: The Manhattan distance heuristic used in routing assumes 4-directional moves.
     If the engine is updated to support diagonal moves, Manhattan distance ceases to be admissible 
     (as Euclidean distance is shorter), causing A* to find sub-optimal paths.
   - Spatial Bias: Heuristics do not account for path constraints or dynamic hazards, leading to 
     over-expansion of dead-end nodes in narrow corridors containing walls.

2. UNCERTAINTY MISCALIBRATION (CO5 Limitations)
   - Sensor Overconfidence: The Bayes Net calculates trap probabilities based on discrete prior settings.
     If the sensor noise model is miscalibrated (e.g. false alarms are much higher than specified),
     the agent will take long detour paths, creating excessive battery/fuel usage over phantom risks.
   - HMM Drift: The HMM tracker assumes standard random-pursuit movement. If the adversary behaves 
     intelligently (e.g. using A* to intercept the agent), the HMM tracking distribution will misalign, 
     causing the agent to walk directly into the adversary.

3. EXPLICIT EXPLAINABILITY
   - Every movement decision includes a traceable justification fusing probability matrices 
     and utility computations. This guarantees auditability, ensuring failures can be mathematically traced
     back to sensor failures, constraint contradictions, or heuristic limitations.
=============================================================================
"""
    print(analysis)

# ==========================================
# 3. PYCHARM EXECUTION & SIMULATION
# ==========================================
def run_hybrid_simulation():
    print("----- RUNNING CO6 HYBRID GAME ENGINE DEMO -----")
    trace_logger.clear()

    # Create a 6x6 grid with walls and traps
    # S = (0,0), G = (5,5)
    walls = {State(2, 1), State(2, 2), State(2, 3)}
    traps = {State(3, 4)}

    engine = HybridGameEngine(
        width=6, height=6, 
        start=State(0, 0), goal=State(5, 5),
        walls=walls, traps=traps
    )

    # Step 1: CSP initialization
    engine.setup_csp_checkpoints()

    # Step 2: Simulate 3 turns of agent movement
    # Turn 1: Sensor quiet, adversary at distance
    sensor_t1 = {State(3, 4): False}
    blip_t1 = State(4, 5) # Blip far away
    pos1, r1 = engine.execute_next_step(sensor_t1, blip_t1)
    print(f"Turn 1 Result: Agent at {pos1} - Reason: {r1}")

    # Turn 2: Sensor active on trap cell (3,4) -> Bayes net will recalculate risk
    sensor_t2 = {State(3, 4): True}
    blip_t2 = State(4, 4)
    pos2, r2 = engine.execute_next_step(sensor_t2, blip_t2)
    print(f"Turn 2 Result: Agent at {pos2} - Reason: {r2}")

    # Turn 3: Adversary gets extremely close (simulated blip near agent)
    # We move agent close to adversary to force expectimax activation
    engine.current_pos = State(3, 3)
    engine.adversary_actual_pos = State(4, 3)
    sensor_t3 = {}
    blip_t3 = State(4, 3)
    pos3, r3 = engine.execute_next_step(sensor_t3, blip_t3)
    print(f"Turn 3 Result: Agent at {pos3} - Reason: {r3}")

    # Step 3: Print Ethical & Failure analysis
    print_ethical_and_failure_analysis()

    print("----- CO6 HYBRID ENGINE SIMULATION COMPLETED -----")

if __name__ == "__main__":
    run_hybrid_simulation()

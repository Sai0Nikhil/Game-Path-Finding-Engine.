"""
CO4: Utility functions; minimax; alpha-beta pruning; evaluation functions;
depth limits; iterative deepening concept; stochastic decisions overview (expectimax concept);
bounded rationality; policy selection; multi-agent reasoning basics.
"""

import time
import math
from typing import List, Dict, Tuple, Optional, Any
from co1_agent_basics import State, Action, ACTIONS, GridEnvironment, trace_logger

# ==========================================
# 1. ADVERSARIAL GAME STATE MODEL
# ==========================================
class AdversarialGameState:
    """
    Represents the state of a two-player grid game:
      - Agent (MAX player trying to reach goal)
      - Adversary (MIN player trying to block/catch agent)
    """
    def __init__(self, agent_pos: State, adversary_pos: State, turn: str, env: GridEnvironment, goal: State):
        self.agent_pos = agent_pos
        self.adversary_pos = adversary_pos
        self.turn = turn # 'MAX' (Agent) or 'MIN' (Adversary)
        self.env = env
        self.goal = goal

    def is_terminal(self) -> bool:
        """Terminal if agent reached goal, or adversary caught agent."""
        agent_caught = (self.agent_pos == self.adversary_pos)
        reached_goal = (self.agent_pos == self.goal)
        return agent_caught or reached_goal

    def utility(self) -> float:
        """Utility function for terminal states."""
        if self.agent_pos == self.goal:
            return 1000.0 # High positive value for Agent success
        if self.agent_pos == self.adversary_pos:
            return -1000.0 # High negative value for Agent failure (caught)
        return 0.0

    def get_legal_actions(self) -> List[Action]:
        """Returns valid movement actions for the current active player."""
        actions = []
        curr_pos = self.agent_pos if self.turn == 'MAX' else self.adversary_pos
        
        for act in ACTIONS.values():
            if act.name == 'WAIT':
                # Allow waiting as a valid defensive move
                actions.append(act)
                continue
            nxt = self.env.transition(curr_pos, act)
            if nxt != curr_pos: # Valid move in bounds
                actions.append(act)
        return actions

    def generate_successor(self, action: Action) -> 'AdversarialGameState':
        """Generates the successor state after executing action."""
        if self.turn == 'MAX':
            new_agent_pos = self.env.transition(self.agent_pos, action)
            return AdversarialGameState(new_agent_pos, self.adversary_pos, 'MIN', self.env, self.goal)
        else:
            new_adv_pos = self.env.transition(self.adversary_pos, action)
            return AdversarialGameState(self.agent_pos, new_adv_pos, 'MAX', self.env, self.goal)

# ==========================================
# 2. EVALUATION FUNCTIONS & BOUNDED RATIONALITY
# ==========================================
def evaluation_function(state: AdversarialGameState) -> float:
    """
    Evaluation function for non-terminal states.
    Combines:
      1. Distance from agent to goal (minimize)
      2. Distance from agent to adversary (maximize)
      3. Trap proximity (avoidance)
    """
    if state.is_terminal():
        return state.utility()

    # Manhattan distances
    dist_to_goal = abs(state.agent_pos.x - state.goal.x) + abs(state.agent_pos.y - state.goal.y)
    dist_to_adversary = abs(state.agent_pos.x - state.adversary_pos.x) + abs(state.agent_pos.y - state.adversary_pos.y)

    # Base score: Closer to goal is better, further from adversary is safer
    score = -2.0 * dist_to_goal + 1.5 * dist_to_adversary
    
    # Penalize if agent is on a trap cell
    if state.agent_pos in state.env.traps:
        score -= 100.0

    return score

# ==========================================
# 3. MINIMAX & ALPHA-BETA PRUNING
# ==========================================
def minimax_decision(state: AdversarialGameState, depth_limit: int) -> Tuple[Action, float, int]:
    """Computes the best action using standard Minimax search. Returns (action, score, node_count)."""
    node_count = 0

    def value(s: AdversarialGameState, depth: int) -> float:
        nonlocal node_count
        node_count += 1
        
        if s.is_terminal():
            return s.utility()
        if depth == depth_limit:
            return evaluation_function(s)

        if s.turn == 'MAX':
            return max_value(s, depth)
        else:
            return min_value(s, depth)

    def max_value(s: AdversarialGameState, depth: int) -> float:
        v = float('-inf')
        for action in s.get_legal_actions():
            v = max(v, value(s.generate_successor(action), depth + 1))
        return v

    def min_value(s: AdversarialGameState, depth: int) -> float:
        v = float('inf')
        for action in s.get_legal_actions():
            v = min(v, value(s.generate_successor(action), depth + 1))
        return v

    best_action = ACTIONS['WAIT']
    best_score = float('-inf')
    
    for action in state.get_legal_actions():
        score = value(state.generate_successor(action), 1)
        if score > best_score:
            best_score = score
            best_action = action

    return best_action, best_score, node_count

def alphabeta_decision(state: AdversarialGameState, depth_limit: int) -> Tuple[Action, float, int]:
    """Computes the best action using Alpha-Beta Pruning. Returns (action, score, node_count)."""
    node_count = 0

    def value(s: AdversarialGameState, depth: int, alpha: float, beta: float) -> float:
        nonlocal node_count
        node_count += 1
        
        if s.is_terminal():
            return s.utility()
        if depth == depth_limit:
            return evaluation_function(s)

        if s.turn == 'MAX':
            return max_value(s, depth, alpha, beta)
        else:
            return min_value(s, depth, alpha, beta)

    def max_value(s: AdversarialGameState, depth: int, alpha: float, beta: float) -> float:
        v = float('-inf')
        for action in s.get_legal_actions():
            v = max(v, value(s.generate_successor(action), depth + 1, alpha, beta))
            if v >= beta:
                return v
            alpha = max(alpha, v)
        return v

    def min_value(s: AdversarialGameState, depth: int, alpha: float, beta: float) -> float:
        v = float('inf')
        for action in s.get_legal_actions():
            v = min(v, value(s.generate_successor(action), depth + 1, alpha, beta))
            if v <= alpha:
                return v
            beta = min(beta, v)
        return v

    best_action = ACTIONS['WAIT']
    best_score = float('-inf')
    alpha = float('-inf')
    beta = float('inf')
    
    for action in state.get_legal_actions():
        score = value(state.generate_successor(action), 1, alpha, beta)
        if score > best_score:
            best_score = score
            best_action = action
        alpha = max(alpha, best_score)

    return best_action, best_score, node_count

# ==========================================
# 4. EXPECTIMAX (STOCHASTIC DECISIONS)
# ==========================================
def expectimax_decision(state: AdversarialGameState, depth_limit: int) -> Tuple[Action, float, int]:
    """
    Computes action for agent (MAX) assuming the adversary (MIN) moves stochastically.
    Here, the adversary chooses a move leading towards the agent with 70% probability,
    and moves randomly with 30% probability.
    """
    node_count = 0

    def value(s: AdversarialGameState, depth: int) -> float:
        nonlocal node_count
        node_count += 1
        
        if s.is_terminal():
            return s.utility()
        if depth == depth_limit:
            return evaluation_function(s)

        if s.turn == 'MAX':
            return max_value(s, depth)
        else:
            return expected_value(s, depth)

    def max_value(s: AdversarialGameState, depth: int) -> float:
        v = float('-inf')
        for action in s.get_legal_actions():
            v = max(v, value(s.generate_successor(action), depth + 1))
        return v

    def expected_value(s: AdversarialGameState, depth: int) -> float:
        # Adversary probability model (Sensor/Movement uncertainty)
        actions = s.get_legal_actions()
        if not actions:
            return 0.0

        # Calculate distances for each successor state to identify which is 'closer' to agent
        successors = [(act, s.generate_successor(act)) for act in actions]
        distances = []
        for act, succ in successors:
            dist = abs(succ.adversary_pos.x - succ.agent_pos.x) + abs(succ.adversary_pos.y - succ.agent_pos.y)
            distances.append((dist, succ))

        # Sort successors: index 0 is closest (best pursuit move)
        distances.sort(key=lambda item: item[0])
        
        # Probabilities:
        # 70% divided among the top closest pursuit moves
        # 30% divided among all moves (random exploration)
        num_actions = len(actions)
        probs = [0.3 / num_actions] * num_actions
        
        # Give extra weight to closest move (assume 1 closest move gets the 70% boost)
        probs[0] += 0.7
        
        # Calculate expected value
        ev = 0.0
        for i, (dist, succ) in enumerate(distances):
            ev += probs[i] * value(succ, depth + 1)
        return ev

    best_action = ACTIONS['WAIT']
    best_score = float('-inf')
    
    for action in state.get_legal_actions():
        score = value(state.generate_successor(action), 1)
        if score > best_score:
            best_score = score
            best_action = action

    return best_action, best_score, node_count

# ==========================================
# 5. ITERATIVE DEEPENING & POLICY SELECTION
# ==========================================
def iterative_deepening_decision(state: AdversarialGameState, max_time_ms: float = 100.0) -> Tuple[Action, int]:
    """
    Iterative Deepening Search wrapper.
    Increases depth limit until max_time_ms is exceeded, returning the last fully completed decision.
    """
    start_time = time.perf_counter()
    depth = 1
    best_action = ACTIONS['WAIT']
    total_nodes = 0

    while True:
        elapsed = (time.perf_counter() - start_time) * 1000.0
        if elapsed >= max_time_ms:
            break
        
        try:
            # Perform Alpha-Beta pruning at current depth
            action, score, nodes = alphabeta_decision(state, depth)
            best_action = action
            total_nodes += nodes
            depth += 1
        except Exception:
            break
            
    trace_logger.log(f"Iterative Deepening: Finished search at depth {depth-1}. Visited {total_nodes} nodes.")
    return best_action, total_nodes

# ==========================================
# 6. PYCHARM EXECUTION & BENCHMARKS
# ==========================================
def run_adversarial_tests():
    print("----- RUNNING CO4 ADVERSARIAL SEARCH TESTS -----")
    trace_logger.clear()

    # Create grid: Agent at (0,0), Adversary at (3,3), Goal at (4,4)
    env = GridEnvironment(width=5, height=5, traps={State(2, 2)})
    initial_state = AdversarialGameState(
        agent_pos=State(0, 0),
        adversary_pos=State(3, 3),
        turn='MAX',
        env=env,
        goal=State(4, 4)
    )

    # 1. Test Minimax vs Alpha-Beta Node Expansions (Equivalence Check)
    # Search depth = 4
    act_minimax, score_minimax, nodes_minimax = minimax_decision(initial_state, depth_limit=4)
    act_ab, score_ab, nodes_ab = alphabeta_decision(initial_state, depth_limit=4)

    trace_logger.log(f"Minimax: Action={act_minimax.name}, Score={score_minimax}, Nodes Expanded={nodes_minimax}")
    trace_logger.log(f"AlphaBeta: Action={act_ab.name}, Score={score_ab}, Nodes Expanded={nodes_ab}")

    assert act_minimax == act_ab, "Minimax and AlphaBeta actions must be identical."
    assert score_minimax == score_ab, "Minimax and AlphaBeta scores must be identical."
    assert nodes_ab < nodes_minimax, "Alpha-Beta should expand fewer nodes than Minimax due to pruning."

    # 2. Test Expectimax
    act_expecti, score_expecti, nodes_expecti = expectimax_decision(initial_state, depth_limit=4)
    trace_logger.log(f"Expectimax: Action={act_expecti.name}, Score={score_expecti:.2f}, Nodes Expanded={nodes_expecti}")

    # 3. Test Iterative Deepening
    act_id, id_nodes = iterative_deepening_decision(initial_state, max_time_ms=50)
    trace_logger.log(f"Iterative Deepening selection: {act_id.name} ({id_nodes} nodes)")

    print("----- CO4 ADVERSARIAL TESTS COMPLETED SUCCESSFULLY -----")

if __name__ == "__main__":
    run_adversarial_tests()

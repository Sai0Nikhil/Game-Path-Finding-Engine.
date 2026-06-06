import sys
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Set, Tuple, Optional, Any

# Ensure current folder is in path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import outcomes
from co1_agent_basics import State, Action, ACTIONS, GridEnvironment, trace_logger
from co2_classical_search import (
    run_bfs, run_dfs, run_ucs, run_astar, run_greedy, run_ida_star,
    heuristic_manhattan, heuristic_euclidean, heuristic_diagonal, heuristic_zero
)
from co3_csp_solver import CSP, BacktrackingSolver, MinConflictsSolver, sat_intuition_check
from co5_probabilistic_inference import BayesNetNode, variable_elimination, likelihood_weighting, HMMTracker, calculate_expected_utility
from co6_hybrid_engine import HybridGameEngine

app = FastAPI(title="AI Pathfinding Engine API", version="1.0.0")

# CORS middleware to allow React frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# PYDANTIC INPUT MODELS
# ==========================================
class GridCellModel(BaseModel):
    x: int
    y: int

class SearchRequest(BaseModel):
    width: int
    height: int
    start: GridCellModel
    goal: GridCellModel
    walls: List[GridCellModel]
    traps: List[GridCellModel]
    algorithm: str # 'BFS', 'DFS', 'UCS', 'ASTAR_MANHATTAN', 'ASTAR_EUCLIDEAN', 'GREEDY_MANHATTAN', 'IDA_STAR'

class CSPRequest(BaseModel):
    width: int
    height: int
    start: GridCellModel
    goal: GridCellModel
    walls: List[GridCellModel]
    traps: List[GridCellModel]
    min_dist: int
    end_dist: int
    method: str # 'backtracking' or 'min_conflicts'

class BayesRequest(BaseModel):
    sensor_active: bool
    num_samples: int = 1000

class HMMRequest(BaseModel):
    width: int
    height: int
    walls: List[GridCellModel]
    noisy_blip: GridCellModel
    previous_belief: Optional[List[Dict[str, Any]]] = None # [{x: int, y: int, p: float}]

class HybridStepRequest(BaseModel):
    width: int
    height: int
    start: GridCellModel
    goal: GridCellModel
    walls: List[GridCellModel]
    traps: List[GridCellModel]
    agent_pos: GridCellModel
    adversary_pos: GridCellModel
    checkpoints: List[GridCellModel]
    sensor_readings: Dict[str, bool] # key is x,y coordinate string e.g. "3,4", value is bool
    noisy_blip: GridCellModel

# ==========================================
# ENDPOINTS
# ==========================================
@app.get("/")
def read_root():
    return {"message": "AI Pathfinding Engine API is active."}

@app.post("/api/search")
def api_search(req: SearchRequest):
    trace_logger.clear()
    
    # 1. Rebuild environment
    env = GridEnvironment(
        width=req.width,
        height=req.height,
        walls={State(c.x, c.y) for c in req.walls},
        traps={State(c.x, c.y) for c in req.traps}
    )
    start = State(req.start.x, req.start.y)
    goal = State(req.goal.x, req.goal.y)

    # 2. Select and execute algorithm
    algo = req.algorithm.upper()
    try:
        if algo == 'BFS':
            res = run_bfs(env, start, goal)
        elif algo == 'DFS':
            res = run_dfs(env, start, goal)
        elif algo == 'UCS':
            res = run_ucs(env, start, goal)
        elif algo == 'ASTAR_MANHATTAN':
            res = run_astar(env, start, goal, heuristic_manhattan)
        elif algo == 'ASTAR_EUCLIDEAN':
            res = run_astar(env, start, goal, heuristic_euclidean)
        elif algo == 'GREEDY_MANHATTAN':
            res = run_greedy(env, start, goal, heuristic_manhattan)
        elif algo == 'IDA_STAR':
            res = run_ida_star(env, start, goal, heuristic_manhattan)
        else:
            raise HTTPException(status_code=400, detail="Invalid algorithm selector.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Algorithm failure: {str(e)}")

    if not res["success"]:
        return {
            "success": False,
            "logs": trace_logger.get_logs(),
            "expansions": res["expansions"],
            "runtime_ms": res["runtime_ms"],
            "estimated_memory_bytes": res["estimated_memory_bytes"]
        }

    # Format path for JSON serialization: list of {x, y, action}
    path_formatted = []
    for state, action in res["path"]:
        path_formatted.append({
            "x": state.x,
            "y": state.y,
            "action": action.name if action else None
        })

    return {
        "success": True,
        "path": path_formatted,
        "expansions": res["expansions"],
        "runtime_ms": res["runtime_ms"],
        "estimated_memory_bytes": res["estimated_memory_bytes"],
        "logs": list(trace_logger.get_logs())
    }

@app.post("/api/csp")
def api_csp(req: CSPRequest):
    trace_logger.clear()
    
    # Setup variables and domains
    start = State(req.start.x, req.start.y)
    goal = State(req.goal.x, req.goal.y)
    walls_set = {State(c.x, c.y) for c in req.walls}
    traps_set = {State(c.x, c.y) for c in req.traps}

    valid_cells = []
    for x in range(req.width):
        for y in range(req.height):
            cell = State(x, y)
            if cell != start and cell != goal and cell not in walls_set and cell not in traps_set:
                valid_cells.append(cell)

    variables = ["Checkpoint_1", "Checkpoint_2"]
    neighbors = {"Checkpoint_1": ["Checkpoint_2"], "Checkpoint_2": ["Checkpoint_1"]}

    csp_model = CSP(
        variables=variables,
        domains={v: list(valid_cells) for v in variables},
        neighbors=neighbors,
        start=start,
        goal=goal,
        min_dist=req.min_dist,
        end_dist=req.end_dist
    )

    if req.method == 'min_conflicts':
        solver = MinConflictsSolver(csp_model)
    else:
        solver = BacktrackingSolver(csp_model)

    solution = solver.solve()
    sat_text = sat_intuition_check(csp_model)

    if not solution:
        return {
            "success": False,
            "sat_intuition": sat_text,
            "logs": trace_logger.get_logs(),
            "failure_reasons": csp_model.failure_reasons
        }

    return {
        "success": True,
        "solution": [{"variable": k, "x": v.x, "y": v.y} for k, v in solution.items()],
        "sat_intuition": sat_text,
        "logs": list(trace_logger.get_logs())
    }

@app.post("/api/probabilistic/bayes")
def api_bayes(req: BayesRequest):
    trace_logger.clear()

    # Network: Zone -> Trap -> Sensor
    zone_node = BayesNetNode(name="Zone", parents=[], cpt={(): 0.25})
    trap_node = BayesNetNode(name="Trap", parents=["Zone"], cpt={(True,): 0.7, (False,): 0.08})
    sensor_node = BayesNetNode(name="Sensor", parents=["Trap"], cpt={(True,): 0.85, (False,): 0.12})
    network = {"Zone": zone_node, "Trap": trap_node, "Sensor": sensor_node}

    # Variable Elimination
    ve_res = variable_elimination(network, query="Trap", evidence={"Sensor": req.sensor_active})
    p_trap_exact = ve_res.values.get((True,), 0.0)

    # Sampling
    sample_res = likelihood_weighting(network, query="Trap", evidence={"Sensor": req.sensor_active}, num_samples=req.num_samples)
    p_trap_approx = sample_res[True]

    # Render a worked explanation of P(Trap=True | Sensor=Active)
    # Using Bayes Rule manually for representation
    # P(T|S) = P(S|T)P(T) / P(S)
    # P(T) = P(T|Z)P(Z) + P(T|~Z)P(~Z) = 0.7 * 0.25 + 0.08 * 0.75 = 0.175 + 0.06 = 0.235
    # P(S) = P(S|T)P(T) + P(S|~T)P(~T) = 0.85 * 0.235 + 0.12 * 0.765 = 0.19975 + 0.0918 = 0.29155
    # P(T|S) = (0.85 * 0.235) / 0.29155 = 0.19975 / 0.29155 = 0.6851 (for Sensor=True)
    explanation = (
        f"Worked Bayes Rule Example:\n"
        f"1. Prior P(Trap=True) = P(Trap|Zone)P(Zone) + P(Trap|~Zone)P(~Zone)\n"
        f"                      = (0.70 * 0.25) + (0.08 * 0.75) = 0.2350\n"
        f"2. Normalization P(Sensor=True) = P(Sensor|Trap)P(Trap) + P(Sensor|~Trap)P(~Trap)\n"
        f"                               = (0.85 * 0.235) + (0.12 * 0.765) = 0.2916\n"
        f"3. Posterior P(Trap=True | Sensor=True) = P(Sensor=True | Trap=True) * P(Trap=True) / P(Sensor=True)\n"
        f"                                        = (0.85 * 0.235) / 0.2916 = 68.51%\n"
    )

    return {
        "p_exact_true": p_trap_exact,
        "p_approx_true": p_trap_approx,
        "worked_explanation": explanation,
        "logs": list(trace_logger.get_logs())
    }

@app.post("/api/probabilistic/hmm")
def api_hmm(req: HMMRequest):
    trace_logger.clear()
    
    env = GridEnvironment(req.width, req.height)
    tracker = HMMTracker(env)
    
    # Load previous belief if present
    if req.previous_belief:
        tracker.belief = {State(item["x"], item["y"]): item["p"] for item in req.previous_belief if State(item["x"], item["y"]) in tracker.belief}

    tracker.predict()
    tracker.update(State(req.noisy_blip.x, req.noisy_blip.y))

    # Serialize belief distribution
    belief_list = [{"x": k.x, "y": k.y, "p": v} for k, v in tracker.belief.items()]
    return {
        "belief": belief_list,
        "logs": list(trace_logger.get_logs())
    }

@app.post("/api/hybrid/step")
def api_hybrid_step(req: HybridStepRequest):
    trace_logger.clear()

    # Rebuild complete hybrid engine state
    engine = HybridGameEngine(
        width=req.width,
        height=req.height,
        start=State(req.start.x, req.start.y),
        goal=State(req.goal.x, req.goal.y),
        walls={State(c.x, c.y) for c in req.walls},
        traps={State(c.x, c.y) for c in req.traps}
    )

    engine.current_pos = State(req.agent_pos.x, req.agent_pos.y)
    engine.adversary_actual_pos = State(req.adversary_pos.x, req.adversary_pos.y)
    engine.checkpoints = [State(cp.x, cp.y) for cp in req.checkpoints]

    # Convert sensor readings keys from "x,y" back to State(x, y)
    parsed_sensors = {}
    for key, val in req.sensor_readings.items():
        coords = list(map(int, key.split(",")))
        parsed_sensors[State(coords[0], coords[1])] = val

    # Execute single step
    next_pos, reason = engine.execute_next_step(parsed_sensors, State(req.noisy_blip.x, req.noisy_blip.y))

    # Calculate optimal path from current state for frontend visualization
    current_path = engine.compute_hybrid_path()
    path_serial = [{"x": s.x, "y": s.y} for s in current_path]

    # Collect trap probabilities
    trap_prob_serial = [{"x": k.x, "y": k.y, "p": v} for k, v in engine.trap_probabilities.items()]
    # Collect HMM belief
    hmm_belief_serial = [{"x": k.x, "y": k.y, "p": v} for k, v in engine.hmm_tracker.belief.items()]

    return {
        "next_pos": {"x": next_pos.x, "y": next_pos.y},
        "adversary_next_pos": {"x": engine.adversary_actual_pos.x, "y": engine.adversary_actual_pos.y},
        "path": path_serial,
        "trap_probabilities": trap_prob_serial,
        "adversary_belief": hmm_belief_serial,
        "reason": reason,
        "logs": list(trace_logger.get_logs())
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)

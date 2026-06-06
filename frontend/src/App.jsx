import React, { useState, useEffect, useRef } from 'react';

// API Base URL
const API_URL = 'http://127.0.0.1:8000';

export default function App() {
  // Grid Configurations
  const [width, setWidth] = useState(10);
  const [height, setHeight] = useState(10);
  const [start, setStart] = useState({ x: 0, y: 0 });
  const [goal, setGoal] = useState({ x: 9, y: 9 });
  const [walls, setWalls] = useState([
    { x: 1, y: 1 }, { x: 1, y: 2 }, { x: 1, y: 3 }, { x: 1, y: 4 },
    { x: 3, y: 5 }, { x: 3, y: 6 }, { x: 3, y: 7 }, { x: 3, y: 8 }, { x: 3, y: 9 },
    { x: 5, y: 0 }, { x: 5, y: 1 }, { x: 5, y: 2 }, { x: 5, y: 3 }, { x: 5, y: 4 },
    { x: 7, y: 5 }, { x: 7, y: 6 }, { x: 7, y: 7 }, { x: 7, y: 8 }
  ]);
  const [traps, setTraps] = useState([{ x: 4, y: 4 }, { x: 8, y: 8 }]);
  const [checkpoints, setCheckpoints] = useState([]);
  const [adversary, setAdversary] = useState({ x: 9, y: 8 });

  // Grid interaction mode
  // Modes: 'wall', 'trap', 'start', 'goal', 'checkpoint', 'adversary', 'erase'
  const [editMode, setEditMode] = useState('wall');
  const [isMouseDown, setIsMouseDown] = useState(false);

  // Pathfinding state
  const [algorithm, setAlgorithm] = useState('ASTAR_MANHATTAN');
  const [path, setPath] = useState([]);
  const [visitedNodes, setVisitedNodes] = useState([]); // Visual simulation
  const [profiling, setProfiling] = useState({
    success: false,
    expansions: 0,
    runtime_ms: 0,
    estimated_memory_bytes: 0,
    cost: 0
  });

  // CSP parameters
  const [cspMinDist, setCspMinDist] = useState(2);
  const [cspEndDist, setCspEndDist] = useState(1);
  const [cspMethod, setCspMethod] = useState('backtracking');
  const [satIntuition, setSatIntuition] = useState('');
  const [cspFailures, setCspFailures] = useState([]);

  // Bayes parameters
  const [sensorActive, setSensorActive] = useState(true);
  const [bayesResult, setBayesResult] = useState({
    p_exact_true: 0,
    p_approx_true: 0,
    worked_explanation: ''
  });
  const [activeBayesTab, setActiveBayesTab] = useState('ve'); // 've' or 'hmm'

  // Dynamic values
  const [sensorReadings, setSensorReadings] = useState({ '4,4': true, '8,8': false });
  const [trapProbMap, setTrapProbMap] = useState([]); // [{x, y, p}]
  const [adversaryBelief, setAdversaryBelief] = useState([]); // [{x, y, p}]
  const [noisyBlip, setNoisyBlip] = useState({ x: 9, y: 8 });
  const [runningHybrid, setRunningHybrid] = useState(false);

  // Trace logs
  const [logs, setLogs] = useState([
    "[System] Pathfinder visualizer loaded.",
    "[System] Ready to run searches."
  ]);
  
  const consoleEndRef = useRef(null);

  // Scroll to bottom of console logs
  useEffect(() => {
    consoleEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [logs]);

  // Initial trigger for Bayes Calculation
  useEffect(() => {
    runBayesInference();
  }, [sensorActive]);

  // Helper checking cell lists
  const isWall = (x, y) => walls.some(w => w.x === x && w.y === y);
  const isTrap = (x, y) => traps.some(t => t.x === x && t.y === y);
  const isCheckpoint = (x, y) => checkpoints.some(c => c.x === x && c.y === y);
  const isPath = (x, y) => path.some(p => p.x === x && p.y === y);
  
  const getCellLabel = (x, y) => {
    if (x === start.x && y === start.y) return 'S';
    if (x === goal.x && y === goal.y) return 'G';
    if (x === adversary.x && y === adversary.y) return '👹';
    const cpIndex = checkpoints.findIndex(c => c.x === x && c.y === y);
    if (cpIndex !== -1) return `C${cpIndex + 1}`;
    return null;
  };

  // Click handler for cells
  const handleCellAction = (x, y) => {
    // Avoid overriding start/goal/adversary unless specifically doing so
    if (editMode === 'start') {
      setStart({ x, y });
    } else if (editMode === 'goal') {
      setGoal({ x, y });
    } else if (editMode === 'adversary') {
      setAdversary({ x, y });
    } else if (editMode === 'wall') {
      if (!isWall(x, y) && !(x === start.x && y === start.y) && !(x === goal.x && y === goal.y)) {
        setWalls([...walls, { x, y }]);
      }
    } else if (editMode === 'trap') {
      if (!isTrap(x, y) && !(x === start.x && y === start.y) && !(x === goal.x && y === goal.y)) {
        setTraps([...traps, { x, y }]);
        // init sensor active mapping
        setSensorReadings({ ...sensorReadings, [`${x},${y}`]: Math.random() > 0.5 });
      }
    } else if (editMode === 'checkpoint') {
      if (!isCheckpoint(x, y)) {
        setCheckpoints([...checkpoints, { x, y }]);
      }
    } else if (editMode === 'erase') {
      setWalls(walls.filter(w => w.x !== x || w.y !== y));
      setTraps(traps.filter(t => t.x !== x || t.y !== y));
      setCheckpoints(checkpoints.filter(c => c.x !== x || c.y !== y));
    }
  };

  const handleMouseDown = (x, y) => {
    setIsMouseDown(true);
    handleCellAction(x, y);
  };

  const handleMouseEnter = (x, y) => {
    if (isMouseDown) {
      handleCellAction(x, y);
    }
  };

  const handleMouseUp = () => {
    setIsMouseDown(false);
  };

  // API triggers
  const runSearch = async () => {
    setLogs(prev => [...prev, `[Run] Triggering ${algorithm} search...`]);
    try {
      const response = await fetch(`${API_URL}/api/search`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ width, height, start, goal, walls, traps, algorithm })
      });
      const data = await response.json();
      
      if (data.success) {
        setPath(data.path);
        setLogs(prev => [...prev, ...data.logs]);
        setProfiling({
          success: true,
          expansions: data.expansions,
          runtime_ms: data.runtime_ms,
          estimated_memory_bytes: data.estimated_memory_bytes,
          cost: data.path.length - 1
        });
      } else {
        setLogs(prev => [...prev, `[Search Failed] No path found.`, ...data.logs]);
        setPath([]);
        setProfiling({
          success: false,
          expansions: data.expansions,
          runtime_ms: data.runtime_ms,
          estimated_memory_bytes: data.estimated_memory_bytes,
          cost: 0
        });
      }
    } catch (err) {
      setLogs(prev => [...prev, `[Error] Failed connecting to API: ${err.message}`]);
    }
  };

  const runCSP = async () => {
    setLogs(prev => [...prev, `[CSP] Placing checkpoints using ${cspMethod}...`]);
    try {
      const response = await fetch(`${API_URL}/api/csp`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          width, height, start, goal, walls, traps,
          min_dist: cspMinDist, end_dist: cspEndDist, method: cspMethod
        })
      });
      const data = await response.json();
      
      setLogs(prev => [...prev, ...data.logs]);
      setSatIntuition(data.sat_intuition);

      if (data.success) {
        // Sort solutions
        const cps = data.solution.map(item => ({ x: item.x, y: item.y }));
        setCheckpoints(cps);
        setCspFailures([]);
      } else {
        setCheckpoints([]);
        setCspFailures(data.failure_reasons || ["Constraint violation limits exceeded."]);
      }
    } catch (err) {
      setLogs(prev => [...prev, `[Error] CSP failed: ${err.message}`]);
    }
  };

  const runBayesInference = async () => {
    try {
      const response = await fetch(`${API_URL}/api/probabilistic/bayes`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sensor_active: sensorActive, num_samples: 1000 })
      });
      const data = await response.json();
      setBayesResult({
        p_exact_true: data.p_exact_true,
        p_approx_true: data.p_approx_true,
        worked_explanation: data.worked_explanation
      });
    } catch (err) {
      console.error("Bayes Net API failed", err);
    }
  };

  const stepHybridEngine = async () => {
    setLogs(prev => [...prev, `[Hybrid Step] Computing next step...`]);
    
    // Pick a noisy blip coordinates slightly offset from adversary to simulate noise
    const noiseX = Math.max(0, Math.min(width - 1, adversary.x + (Math.random() > 0.5 ? 1 : -1)));
    const noiseY = Math.max(0, Math.min(height - 1, adversary.y + (Math.random() > 0.5 ? 1 : -1)));
    const blip = { x: noiseX, y: noiseY };
    setNoisyBlip(blip);

    try {
      const response = await fetch(`${API_URL}/api/hybrid/step`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          width, height, start, goal, walls, traps,
          agent_pos: start,
          adversary_pos: adversary,
          checkpoints,
          sensor_readings: sensorReadings,
          noisy_blip: blip
        })
      });
      const data = await response.json();

      setLogs(prev => [...prev, ...data.logs]);
      
      // Update coordinates
      setStart(data.next_pos); // Agent moves to next position
      setAdversary(data.adversary_next_pos); // Adversary moves
      setPath(data.path);
      
      // Update probability heatmaps
      setTrapProbMap(data.trap_probabilities);
      setAdversaryBelief(data.adversary_belief);

      setLogs(prev => [...prev, `[Action Reason] ${data.reason}`]);
    } catch (err) {
      setLogs(prev => [...prev, `[Error] Hybrid step failed: ${err.message}`]);
    }
  };

  const clearGrid = () => {
    setWalls([]);
    setTraps([]);
    setCheckpoints([]);
    setPath([]);
    setLogs(prev => [...prev, "[Reset] All grid items cleared."]);
  };

  const resetPath = () => {
    setPath([]);
    setStart({ x: 0, y: 0 });
    setAdversary({ x: width - 1, y: height - 1 });
    setTrapProbMap([]);
    setAdversaryBelief([]);
    setLogs(prev => [...prev, "[Reset] Path and Agent coordinates reset."]);
  };

  // Get probability overlay for a cell
  const getCellProb = (x, y) => {
    if (activeBayesTab === 've') {
      const match = trapProbMap.find(item => item.x === x && item.y === y);
      return match ? match.p : null;
    } else {
      const match = adversaryBelief.find(item => item.x === x && item.y === y);
      return match ? match.p : null;
    }
  };

  return (
    <div className="min-h-screen p-6">
      {/* Header */}
      <header className="mb-8 max-w-7xl mx-auto flex items-center justify-between">
        <div>
          <h1 className="text-4xl font-extrabold text-transparent bg-clip-text bg-gradient-to-r from-blue-400 to-indigo-500">
            AI Game Pathfinding Engine
          </h1>
          <p className="text-gray-400 text-sm mt-1">
            Visualizer integrating Classical Search (CO2), CSP (CO3), Adversarial Lookahead (CO4), and Bayes/HMM Probabilities (CO5).
          </p>
        </div>
        <div className="flex items-center gap-2 bg-indigo-950/40 border border-indigo-500/20 px-4 py-2 rounded-full backdrop-blur-md">
          <span className="w-2.5 h-2.5 bg-emerald-500 rounded-full animate-pulse"></span>
          <span className="text-xs font-semibold text-emerald-400 font-mono">FastAPI API Active</span>
        </div>
      </header>

      {/* Main Body Grid */}
      <div className="max-w-7xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-6" onMouseUp={handleMouseUp}>
        
        {/* Left Side: Controller Sidebars (4 cols) */}
        <div className="lg:col-span-4 flex flex-col gap-6">
          
          {/* Grid setup and selectors */}
          <section className="glass-panel">
            <h2 className="text-xl font-bold mb-4 text-blue-400">Environment Controller</h2>
            <div className="grid grid-cols-2 gap-4 mb-4">
              <div>
                <label className="text-xs text-gray-400 block mb-1">Grid Width</label>
                <input 
                  type="number" 
                  value={width} 
                  onChange={(e) => setWidth(parseInt(e.target.value) || 5)} 
                  className="w-full bg-slate-900 border border-slate-700 p-2 rounded-lg text-sm"
                />
              </div>
              <div>
                <label className="text-xs text-gray-400 block mb-1">Grid Height</label>
                <input 
                  type="number" 
                  value={height} 
                  onChange={(e) => setHeight(parseInt(e.target.value) || 5)} 
                  className="w-full bg-slate-900 border border-slate-700 p-2 rounded-lg text-sm"
                />
              </div>
            </div>

            <div className="mb-4">
              <label className="text-xs text-gray-400 block mb-2">Paint / Placement Tool</label>
              <div className="grid grid-cols-3 gap-2">
                {[
                  { id: 'wall', label: '🧱 Wall' },
                  { id: 'trap', label: '⚡ Trap' },
                  { id: 'start', label: '🟢 Start' },
                  { id: 'goal', label: '🔴 Goal' },
                  { id: 'checkpoint', label: '🟣 Check' },
                  { id: 'adversary', label: '👹 Adversary' },
                  { id: 'erase', label: '🧹 Erase' }
                ].map(tool => (
                  <button
                    key={tool.id}
                    onClick={() => setEditMode(tool.id)}
                    className={`text-xs py-2 px-1 rounded-md border text-center transition-all ${
                      editMode === tool.id 
                        ? 'border-blue-500 bg-blue-500/20 text-blue-300 font-bold' 
                        : 'border-slate-800 bg-slate-950/40 text-gray-400'
                    }`}
                  >
                    {tool.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex gap-2">
              <button onClick={clearGrid} className="btn-secondary text-xs flex-1 py-2">Clear Map</button>
              <button onClick={resetPath} className="btn-secondary text-xs flex-1 py-2">Reset Coordinates</button>
            </div>
          </section>

          {/* Classical Pathfinding Algorithms */}
          <section className="glass-panel">
            <h2 className="text-xl font-bold mb-4 text-emerald-400">Classical Search (CO2)</h2>
            <div className="mb-4">
              <label className="text-xs text-gray-400 block mb-1">Select Path Algorithm</label>
              <select 
                value={algorithm}
                onChange={(e) => setAlgorithm(e.target.value)}
                className="w-full bg-slate-900 border border-slate-700 p-2 rounded-lg text-sm"
              >
                <option value="ASTAR_MANHATTAN">A* (Manhattan - Admissible)</option>
                <option value="ASTAR_EUCLIDEAN">A* (Euclidean)</option>
                <option value="BFS">BFS (Shortest Path - FIFO)</option>
                <option value="DFS">DFS (Uninformed Search - LIFO)</option>
                <option value="UCS">Uniform Cost Search (Dijkstra)</option>
                <option value="GREEDY_MANHATTAN">Greedy Best-First</option>
                <option value="IDA_STAR">IDA* (Memory-Bounded Concept)</option>
              </select>
            </div>
            <button onClick={runSearch} className="btn-primary w-full py-2.5">
              Solve Pathfinding
            </button>
          </section>

          {/* CSP Checkpoint Settings */}
          <section className="glass-panel">
            <h2 className="text-xl font-bold mb-4 text-purple-400">CSP Checker (CO3)</h2>
            <div className="grid grid-cols-2 gap-2 mb-4">
              <div>
                <label className="text-xs text-gray-400 block mb-1">Solver Method</label>
                <select 
                  value={cspMethod} 
                  onChange={(e) => setCspMethod(e.target.value)}
                  className="w-full bg-slate-900 border border-slate-700 p-1.5 rounded text-xs"
                >
                  <option value="backtracking">Backtracking + AC3</option>
                  <option value="min_conflicts">Min-Conflicts (Local)</option>
                </select>
              </div>
              <div>
                <label className="text-xs text-gray-400 block mb-1">Min Checkpoint Dist</label>
                <input 
                  type="number" 
                  value={cspMinDist} 
                  min="1" 
                  max="5"
                  onChange={(e) => setCspMinDist(parseInt(e.target.value) || 2)}
                  className="w-full bg-slate-900 border border-slate-700 p-1.5 rounded text-xs"
                />
              </div>
            </div>
            <button onClick={runCSP} className="btn-primary w-full py-2 bg-gradient-to-r from-purple-600 to-indigo-600 shadow-purple-500/20 mb-3">
              Generate Checkpoints (CSP)
            </button>

            {cspFailures.length > 0 && (
              <div className="bg-red-950/20 border border-red-500/20 p-2.5 rounded-lg text-xs text-red-400 mb-3">
                <span className="font-bold">CSP Inconsistent:</span>
                <p>{cspFailures[0]}</p>
              </div>
            )}

            {satIntuition && (
              <div className="bg-slate-950/80 p-3 rounded-lg border border-slate-800 font-mono text-[10px] text-gray-300 max-h-28 overflow-y-auto">
                <div className="text-purple-400 font-bold border-b border-slate-800 pb-1 mb-1">SAT Intuition Mapping</div>
                {satIntuition}
              </div>
            )}
          </section>

        </div>

        {/* Center Canvas Grid & Dashboard Stats (5 cols) */}
        <div className="lg:col-span-5 flex flex-col gap-6">
          
          {/* Canvas Wrapper */}
          <div className="glass-panel flex flex-col items-center">
            <div className="w-full flex justify-between items-center mb-4">
              <span className="text-sm font-semibold text-gray-400">Simulation Grid Arena</span>
              <div className="flex gap-2 text-xs">
                <span className="text-green-400 font-mono">Start: ({start.x},{start.y})</span>
                <span className="text-red-400 font-mono">Goal: ({goal.x},{goal.y})</span>
              </div>
            </div>

            {/* Grid Render */}
            <div 
              className="grid gap-0.5 bg-slate-950/80 p-2 rounded-xl border border-slate-800/80 overflow-auto max-w-full"
              style={{
                gridTemplateColumns: `repeat(${width}, minmax(36px, 1fr))`,
                minWidth: `${Math.min(width * 38, 480)}px`
              }}
            >
              {Array.from({ length: height }).map((_, y) => (
                Array.from({ length: width }).map((_, x) => {
                  const label = getCellLabel(x, x === start.x && y === start.y ? y : (x === goal.x && y === goal.y ? y : (x === adversary.x && y === adversary.y ? y : y)));
                  const isW = isWall(x, y);
                  const isT = isTrap(x, y);
                  const isC = isCheckpoint(x, y);
                  const isP = isPath(x, y);
                  const probability = getCellProb(x, y);

                  // Colors matching states
                  let cellBg = 'bg-slate-900/50';
                  let borderClr = 'border-slate-800/60';
                  
                  if (isW) { cellBg = 'bg-slate-700 border-slate-600 shadow-inner'; }
                  else if (x === start.x && y === start.y) { cellBg = 'bg-emerald-500 text-white font-bold shadow-md shadow-emerald-500/25'; }
                  else if (x === goal.x && y === goal.y) { cellBg = 'bg-red-500 text-white font-bold shadow-md shadow-red-500/25'; }
                  else if (x === adversary.x && y === adversary.y) { cellBg = 'bg-rose-700 animate-pulse border-rose-500 text-white shadow-lg shadow-rose-700/40'; }
                  else if (isC) { cellBg = 'bg-purple-600 text-white font-bold border-purple-400 shadow-md shadow-purple-600/20'; }
                  else if (isT) { cellBg = 'bg-amber-600/30 border-amber-600/50 text-amber-500 animate-pulse'; }
                  else if (isP) { cellBg = 'bg-amber-500/40 border-amber-500 text-white cell-anim-path'; }

                  return (
                    <div
                      key={`${x}-${y}`}
                      onMouseDown={() => handleMouseDown(x, y)}
                      onMouseEnter={() => handleMouseEnter(x, y)}
                      className={`h-9 border text-xs flex flex-col items-center justify-center cursor-pointer transition-all duration-150 relative ${cellBg} ${borderClr}`}
                    >
                      {label ? (
                        <span className="z-10 text-[11px] font-bold">{label}</span>
                      ) : (
                        isT && <span className="text-[10px]">💥</span>
                      )}

                      {/* Probability heatmap overlay */}
                      {probability !== null && !isW && !label && (
                        <div 
                          className="absolute inset-0 flex items-center justify-center text-[8px] font-mono text-cyan-400 font-bold bg-cyan-500/10"
                          style={{ backgroundColor: `rgba(6, 182, 212, ${probability * 0.4})` }}
                        >
                          {(probability * 100).toFixed(0)}%
                        </div>
                      )}
                    </div>
                  );
                })
              ))}
            </div>
            
            {/* Grid legend */}
            <div className="flex flex-wrap gap-4 mt-4 text-[10px] text-gray-400">
              <span className="flex items-center gap-1"><span className="w-3.5 h-3.5 bg-slate-700 rounded"></span> Wall</span>
              <span className="flex items-center gap-1"><span className="w-3.5 h-3.5 bg-amber-600/30 border border-amber-600/50 rounded"></span> Trap</span>
              <span className="flex items-center gap-1"><span className="w-3.5 h-3.5 bg-purple-600 rounded"></span> Checkpoint</span>
              <span className="flex items-center gap-1"><span className="w-3.5 h-3.5 bg-amber-500/40 border border-amber-500 rounded"></span> Path</span>
              <span className="flex items-center gap-1"><span className="w-3.5 h-3.5 bg-rose-700 rounded"></span> Adversary</span>
            </div>
          </div>

          {/* Performance Profiling Dashboard */}
          <section className="glass-panel">
            <h3 className="text-lg font-bold mb-4 text-cyan-400">Algorithm Performance Dashboard</h3>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              <div className="bg-slate-950/40 border border-slate-800/80 p-3 rounded-xl text-center">
                <span className="text-xs text-gray-400 block mb-1">Node Expansions</span>
                <span className="text-xl font-bold font-mono text-blue-400">{profiling.expansions}</span>
              </div>
              <div className="bg-slate-950/40 border border-slate-800/80 p-3 rounded-xl text-center">
                <span className="text-xs text-gray-400 block mb-1">Runtime</span>
                <span className="text-xl font-bold font-mono text-emerald-400">{profiling.runtime_ms.toFixed(2)} ms</span>
              </div>
              <div className="bg-slate-950/40 border border-slate-800/80 p-3 rounded-xl text-center">
                <span className="text-xs text-gray-400 block mb-1">Est. Peak Memory</span>
                <span className="text-xl font-bold font-mono text-purple-400">{(profiling.estimated_memory_bytes / 1024).toFixed(2)} KB</span>
              </div>
              <div className="bg-slate-950/40 border border-slate-800/80 p-3 rounded-xl text-center">
                <span className="text-xs text-gray-400 block mb-1">Path Cost</span>
                <span className="text-xl font-bold font-mono text-amber-500">{profiling.cost}</span>
              </div>
            </div>

            {/* Custom SVG gauge showing expansions safety bar */}
            <div className="mt-4 flex items-center justify-between border-t border-slate-800 pt-4">
              <span className="text-xs text-gray-400">Efficiency Index</span>
              <div className="w-48 bg-slate-900 rounded-full h-2.5 overflow-hidden">
                <div 
                  className="bg-cyan-500 h-2.5 rounded-full transition-all duration-500"
                  style={{ width: `${Math.min(100, Math.max(5, (100 - (profiling.expansions / 150) * 100)))}%` }}
                ></div>
              </div>
            </div>
          </section>

        </div>

        {/* Right Side: Probabilities Diagnostics & Trace Logs Console (3 cols) */}
        <div className="lg:col-span-3 flex flex-col gap-6">

          {/* Probabilistic Tabbed Sidebar */}
          <section className="glass-panel flex-1 flex flex-col min-h-[300px]">
            <div className="flex border-b border-slate-800 mb-4">
              <button 
                onClick={() => setActiveBayesTab('ve')} 
                className={`flex-1 py-2 text-xs font-bold text-center border-b-2 transition-all ${activeBayesTab === 've' ? 'border-cyan-500 text-cyan-400' : 'border-transparent text-gray-400'}`}
              >
                Bayes Net (CO5)
              </button>
              <button 
                onClick={() => setActiveBayesTab('hmm')} 
                className={`flex-1 py-2 text-xs font-bold text-center border-b-2 transition-all ${activeBayesTab === 'hmm' ? 'border-cyan-500 text-cyan-400' : 'border-transparent text-gray-400'}`}
              >
                HMM Radar (CO5)
              </button>
            </div>

            {activeBayesTab === 've' ? (
              <div className="flex-1 flex flex-col gap-4 text-xs">
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-gray-400">Spike Radar Signal</span>
                    <button 
                      onClick={() => setSensorActive(!sensorActive)} 
                      className={`px-3 py-1 rounded-full text-[10px] font-bold transition-all ${sensorActive ? 'bg-amber-500/20 text-amber-400 border border-amber-500/30' : 'bg-slate-800 text-gray-400 border border-slate-700'}`}
                    >
                      {sensorActive ? 'ACTIVE ⚡' : 'QUIET 💨'}
                    </button>
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-center bg-slate-950/40 p-2.5 rounded-lg border border-slate-800">
                    <div>
                      <span className="text-[10px] text-gray-400 block mb-1">Exact (VE)</span>
                      <span className="font-bold text-cyan-400 font-mono">{(bayesResult.p_exact_true * 100).toFixed(2)}%</span>
                    </div>
                    <div>
                      <span className="text-[10px] text-gray-400 block mb-1">Approx (Sampling)</span>
                      <span className="font-bold text-cyan-400 font-mono">{(bayesResult.p_approx_true * 100).toFixed(2)}%</span>
                    </div>
                  </div>
                </div>

                <div className="flex-1 flex flex-col bg-slate-950/80 p-3 rounded-lg border border-slate-800 font-mono text-[9px] text-gray-300 overflow-y-auto max-h-48">
                  <div className="text-cyan-400 font-bold border-b border-slate-800 pb-1 mb-1">Bayes Elimination Trace</div>
                  <pre className="whitespace-pre-wrap">{bayesResult.worked_explanation}</pre>
                </div>
              </div>
            ) : (
              <div className="flex-1 flex flex-col gap-3 text-xs">
                <span className="text-gray-400">Dynamic Adversary filter tracking. Cells highlight belief values over grid space (HMM Prediction/Update).</span>
                
                <div className="grid grid-cols-2 gap-2 bg-slate-950/40 p-3 rounded-lg border border-slate-800">
                  <div>
                    <span className="text-[10px] text-gray-400 block">Adversary actual</span>
                    <span className="font-bold text-rose-400 font-mono">({adversary.x},{adversary.y})</span>
                  </div>
                  <div>
                    <span className="text-[10px] text-gray-400 block">Noisy Radar blip</span>
                    <span className="font-bold text-amber-500 font-mono">({noisyBlip.x},{noisyBlip.y})</span>
                  </div>
                </div>

                <div className="bg-slate-950/60 p-3 border border-slate-800 rounded-lg text-[10px] text-gray-400 font-mono flex-1">
                  <span className="text-cyan-400 font-bold block mb-1">HMM Sensor Fusion Rule</span>
                  P(Loc_t | Sensor) ∝ P(Sensor | Loc_t) * Σ P(Loc_t | Loc_t-1)P(Loc_t-1)
                </div>
              </div>
            )}
          </section>

          {/* Engine loop controls */}
          <section className="glass-panel">
            <h3 className="text-sm font-bold text-cyan-400 mb-3">Hybrid Decision Engine (CO6)</h3>
            <p className="text-[11px] text-gray-400 mb-3">Combines A* search (CO2) with dynamic Expected Utility calculations based on HMM tracking and Bayes Net sensor models.</p>
            <button 
              onClick={stepHybridEngine}
              className="btn-primary w-full py-2.5 bg-gradient-to-r from-cyan-600 to-blue-600 shadow-cyan-500/20"
            >
              Step Hybrid Engine Loop
            </button>
          </section>

          {/* Logging Console Console */}
          <section className="glass-panel flex-1 flex flex-col min-h-[220px]">
            <h3 className="text-sm font-bold text-blue-400 mb-2 font-mono flex items-center gap-2">
              <span className="w-2 h-2 bg-blue-500 rounded-full animate-ping"></span>
              REASONING TRACE LOGS
            </h3>
            <div className="flex-1 bg-slate-950 border border-slate-800 rounded-lg p-3 font-mono text-[10px] overflow-y-auto max-h-48 text-gray-300">
              {logs.map((log, idx) => (
                <div key={idx} className="mb-1 border-b border-slate-900 pb-0.5 leading-4">
                  {log}
                </div>
              ))}
              <div ref={consoleEndRef} />
            </div>
          </section>

        </div>

      </div>

      {/* Footer / Ethics & Limitations panel */}
      <footer className="max-w-7xl mx-auto mt-8 grid grid-cols-1 md:grid-cols-3 gap-6 border-t border-slate-800 pt-6 text-xs text-gray-400">
        <div className="glass-panel p-4">
          <h4 className="font-bold text-gray-200 mb-2 flex items-center gap-1">🧠 Heuristic Bias (CO2)</h4>
          Our pathfinder assumes standard Manhattan movements. If grid configurations allow diagonal steps, the heuristic becomes inconsistent, causing search nodes to expand sub-optimally.
        </div>
        <div className="glass-panel p-4">
          <h4 className="font-bold text-gray-200 mb-2 flex items-center gap-1">🔬 Uncertainty Calibration (CO5)</h4>
          HMM tracking relies on standard normal distributions around radar blips. If sensor feedback is heavily miscalibrated, the agent risks walking directly into hazards.
        </div>
        <div className="glass-panel p-4">
          <h4 className="font-bold text-gray-200 mb-2 flex items-center gap-1">🛡️ Bounded Rationality (CO4)</h4>
          Iterative deepening limits calculation depth to 100ms. If processing bounds are exceeded, the agent triggers local sub-optimal actions to secure immediate survival.
        </div>
      </footer>
    </div>
  );
}

@echo off
title AI Pathfinding Engine Launcher
echo =======================================================
echo     AI Game Path Finding Engine Startup Utility
echo =======================================================
echo.

echo [1/2] Launching Python FastAPI Backend...
start cmd /k "title FastAPI Backend && cd backend && python app.py"

echo [2/2] Launching Vite React Frontend...
start cmd /k "title Vite React Frontend && cd frontend && npm run dev"

echo.
echo =======================================================
echo Startup complete!
echo - API Backend: http://127.0.0.1:8000
echo - React Web UI: http://localhost:5173
echo =======================================================
echo.
pause

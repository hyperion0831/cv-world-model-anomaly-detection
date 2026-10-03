@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo The environment is missing. Run SETUP_ENV.ps1 as described in docs/runtime.md.
  pause
  exit /b 1
)
if not exist "interactive_world_sim\outputs\pusht_cam1\checkpoints\best.ckpt" (
  echo Model assets are missing. Run .venv\Scripts\python.exe scripts\download_assets.py
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m local_runtime.launch %*

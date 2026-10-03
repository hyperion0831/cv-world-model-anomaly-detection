@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The environment is missing. See README.md or docs/runtime.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m shape_analysis.analyze --open %*
if errorlevel 1 pause

@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Install Python 3.11+ and follow docs before the first start.
  pause
  exit /b 1
)
if not defined AGM_IMPORT_ROOT set "AGM_IMPORT_ROOT=%CD%\imports"
if not defined AGM_DATA_ROOT set "AGM_DATA_ROOT=%CD%\state"
if not exist "%AGM_IMPORT_ROOT%" mkdir "%AGM_IMPORT_ROOT%"
echo Open http://127.0.0.1:8765/ in a browser. Press Ctrl+C here to stop.
".venv\Scripts\python.exe" -m uvicorn agm_tagger.main:app --host 127.0.0.1 --port 8765
if errorlevel 1 pause

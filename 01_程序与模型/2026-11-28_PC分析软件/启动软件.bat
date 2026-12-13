@echo off
cd /d "%~dp0"
python -m mp.gui
if errorlevel 1 (
  echo.
  echo [ERROR] failed to start. see message above.
  pause
)
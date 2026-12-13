@echo off
REM ============================================================
REM Flash firmware to STM32F103C8T6 through ST-Link (pyocd).
REM Prereq: ST-Link plugged into USB, board powered.
REM NOTE: ASCII only.
REM ============================================================
setlocal
cd /d "%~dp0"

echo --- probes ---
python -m pyocd list
echo --- flashing ---
python -m pyocd flash -t stm32f103c8 --erase sector Obj\Project.hex
if errorlevel 1 goto fail

echo.
echo FLASH OK - reset the board (unplug/replug 3.3V or press NRST)
exit /b 0

:fail
echo.
echo FLASH FAILED - check ST-Link wiring (SWDIO/SWCLK/GND/3V3) and target power
exit /b 1

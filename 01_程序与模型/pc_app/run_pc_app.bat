@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0.deps;%PYTHONPATH%"
set "PYTHONIOENCODING=utf-8"

set "PYTHON_EXE="
set "PYTHON_ARGS="
if defined PC_APP_PYTHON if exist "%PC_APP_PYTHON%" set "PYTHON_EXE=%PC_APP_PYTHON%"
if not defined PYTHON_EXE if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"

if not defined PYTHON_EXE (
  py -3.12 -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    set "PYTHON_EXE=py"
    set "PYTHON_ARGS=-3.12"
  )
)
if not defined PYTHON_EXE (
  py -3.11 -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    set "PYTHON_EXE=py"
    set "PYTHON_ARGS=-3.11"
  )
)
if not defined PYTHON_EXE (
  py -3.10 -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    set "PYTHON_EXE=py"
    set "PYTHON_ARGS=-3.10"
  )
)
if not defined PYTHON_EXE (
  python -c "import sys" >nul 2>nul
  if not errorlevel 1 set "PYTHON_EXE=python"
)

if not defined PYTHON_EXE (
  echo.
  echo 未找到可用的 Python 3.10 或更新版本。
  echo 请安装 Python 并勾选“Add Python to PATH”，然后重新双击本文件。
  echo.
  pause
  exit /b 1
)

"%PYTHON_EXE%" %PYTHON_ARGS% -c "from flask import Flask; import cv2, numpy, paramiko; from PIL import Image" >nul 2>nul
if errorlevel 1 (
  echo 首次启动：正在安装网页、图像处理与设备连接依赖……
  "%PYTHON_EXE%" %PYTHON_ARGS% -m pip install --target "%~dp0.deps" -r requirements.txt
  if errorlevel 1 (
    echo.
    echo 依赖安装失败。请检查网络后重试，或查看上方错误信息。
    pause
    exit /b 1
  )
)

"%PYTHON_EXE%" %PYTHON_ARGS% server.py
if errorlevel 1 (
  echo.
  echo 工作台异常退出，请查看上方信息。
  pause
)
endlocal

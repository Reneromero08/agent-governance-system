@echo off
setlocal
set "PYTHON=%THOUGHT_PYTHON%"
if not defined PYTHON set "PYTHON=%~dp0..\..\..\..\..\..\..\.venv\Scripts\python.exe"
if not exist "%PYTHON%" if not defined THOUGHT_PYTHON set "PYTHON=python"
"%PYTHON%" "%~dp0phase3b_monitor.py"
pause

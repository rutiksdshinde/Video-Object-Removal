@echo off
cd /d "%~dp0"
if not exist venv\.ready call SETUP.bat
if not exist venv\.ready exit /b 1
venv\Scripts\python.exe app\server.py
pause

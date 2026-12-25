@echo off
cd /d "%~dp0"
set PY=python
for %%v in (3.10 3.12 3.11) do py -%%v -c "pass" >nul 2>nul && set PY=py -%%v
%PY% setup.py
pause

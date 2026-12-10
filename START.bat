@echo off
setlocal
cd /d "%~dp0"
title EduPredict AI
if exist ".venv\Scripts\python.exe" goto install
where py >nul 2>nul
if errorlevel 1 goto fallback
py -m venv .venv
if errorlevel 1 goto fallback
goto install
:fallback
python -m venv .venv
if errorlevel 1 goto fail
:install
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto fail
exit /b 0
:fail
echo.
echo Startup failed. Check the error above. Python 3.10 or newer and internet access are required for installation.
pause
exit /b 1

@echo off
chcp 65001 >nul
title LexBanglaRAG - Interactive Demo Launcher
color 0b
cd /d "%~dp0"
echo =====================================================================
echo           LexBanglaRAG: Bengali Statutory Legal AI Demo
echo     Department of Software Engineering, Daffodil International University
echo =====================================================================
echo.
python --version
if %errorlevel% neq 0 (
    echo [ERROR] Python not found in PATH. Please install Python 3.10+
    pause
    exit /b
)
echo.
echo Installing dependencies (first time only needs internet)...
python -m pip install -r requirements.txt
echo.
echo Starting app at http://localhost:8501  (Ctrl+C to stop)
python -m streamlit run app.py
pause

@echo off
chcp 936 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=gbk
echo ============================================
echo   kotaemon Web UI (knowledge base page)
echo   http://127.0.0.1:7861
echo   Browser opens automatically on startup.
echo   Index loads 20-80s in background.
echo ============================================
if not exist ".venv\Scripts\python.exe" (
    echo .venv not found. Create it inside the kotaemon folder first.
    pause
    exit /b
)
".venv\Scripts\python.exe" app.py
echo.
echo Web UI exited.
pause

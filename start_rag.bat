@echo off
chcp 936 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=gbk
set "THEFLOW_TEMP_PATH=%~dp0ktem_app_data\theflow-temp"
set "QC_LOG_DIR=%~dp0..\..\这个文件夹里面尝试复刻e生涯，然后改成我们自己的东西\logs"
echo ============================================
echo   kotaemon 检索桥接服务
echo   知识库索引在后台加载，约 20-80 秒
echo   日志：..\..\这个文件夹里面尝试复刻e生涯，然后改成我们自己的东西\logs\rag-*.log
echo ============================================
if not exist ".venv\Scripts\python.exe" (
    echo 没有找到 .venv，请先在 kotaemon 目录创建虚拟环境并安装依赖。
    pause
    exit /b
)
".venv\Scripts\python.exe" rag_bridge.py
echo.
echo 桥接服务已退出。
pause

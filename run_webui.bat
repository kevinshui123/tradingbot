@echo off
echo ========================================
echo Starting Web UI with Virtual Environment
echo ========================================

REM 确保在正确的目录
cd /d C:\icoinex-trading-bot

REM 激活虚拟环境
echo Activating virtual environment...
call .venv\Scripts\activate.bat

REM 设置Python路径（确保使用虚拟环境的Python）
set PYTHONPATH=%cd%

REM 显示环境信息
echo.
echo Python path: 
where python
echo.
echo Checking Telegram library:
python -c "from telegram import Bot; print('Telegram library OK')"
echo.

REM 启动Web UI
echo Starting Web UI...
python web_ui.py

pause

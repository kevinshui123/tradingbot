@echo off
echo ========================================
echo Cursor Terminal - Web UI Startup Script  
echo ========================================

REM 确保在项目根目录
cd /d C:\icoinex-trading-bot

REM 激活虚拟环境（重要！）
echo Activating virtual environment...
call .venv\Scripts\activate

REM 确认使用虚拟环境的Python
echo.
echo Checking Python environment:
where python
echo.

REM 确认Telegram库
echo Checking Telegram library:
python -c "from telegram import Bot; print('[OK] Telegram library loaded'); from utils.telegram_notifier import TELEGRAM_AVAILABLE; print(f'[OK] TELEGRAM_AVAILABLE = {TELEGRAM_AVAILABLE}')"

REM 如果检查失败，安装库
if %errorlevel% neq 0 (
    echo.
    echo Installing Telegram library...
    pip install python-telegram-bot==22.5
)

echo.
echo ========================================
echo Starting Web UI with proper environment
echo ========================================
echo.

REM 启动Web UI
python web_ui.py

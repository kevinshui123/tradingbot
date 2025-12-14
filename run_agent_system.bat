@echo off
REM Multi-Agent Trading System - Windows Launcher
REM 多Agent交易系统 - Windows启动脚本

echo ================================================================================
echo           Multi-Agent Trading System
echo           多Agent交易系统
echo ================================================================================
echo.

REM 检查Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found! Please install Python 3.11 or higher.
    echo [错误] 未找到Python！请安装Python 3.11或更高版本。
    pause
    exit /b 1
)

echo [INFO] Checking dependencies...
echo [信息] 检查依赖...

REM 检查pyyaml
python -c "import yaml" >nul 2>&1
if %errorlevel% neq 0 (
    echo [WARN] PyYAML not found, installing...
    echo [警告] PyYAML未安装，正在安装...
    pip install pyyaml
)

echo.
echo [INFO] Starting Multi-Agent Trading System...
echo [信息] 启动多Agent交易系统...
echo.
echo ================================================================================
echo.

REM 启动系统
python agent_main.py

if %errorlevel% neq 0 (
    echo.
    echo ================================================================================
    echo [ERROR] System exited with error code: %errorlevel%
    echo [错误] 系统退出，错误代码: %errorlevel%
    echo ================================================================================
    pause
    exit /b %errorlevel%
)

echo.
echo ================================================================================
echo [INFO] System stopped successfully
echo [信息] 系统已正常停止
echo ================================================================================
pause


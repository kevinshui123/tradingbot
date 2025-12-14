@echo off
chcp 65001 >nul
echo ========================================
echo Git Auto Installer
echo ========================================
echo.

cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -NoProfile -File "install_git.ps1"

pause


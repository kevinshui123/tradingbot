@echo off
chcp 65001 >nul
echo ========================================
echo Running GitHub Upload Script...
echo ========================================
echo.

cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -NoProfile -File "upload_to_github_auto.ps1"

pause


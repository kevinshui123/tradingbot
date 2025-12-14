@echo off
chcp 65001 >nul
echo ========================================
echo GitHub 自动上传脚本（简化版）
echo ========================================
echo.

REM 检查 Git
where git >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] Git 未安装或不在 PATH 中
    echo 请从 https://git-scm.com/download/win 下载并安装 Git
    pause
    exit /b 1
)

echo [1/6] 检查 Git... ✓
echo.

REM 初始化仓库
if not exist .git (
    echo [2/6] 初始化 Git 仓库...
    git init
    echo ✓ 仓库初始化成功
) else (
    echo [2/6] Git 仓库已存在 ✓
)
echo.

REM 添加文件
echo [3/6] 添加文件到暂存区...
git add .
echo ✓ 文件已添加
echo.

REM 提交
echo [4/6] 提交更改...
git commit -m "Initial commit: Add trading bot project"
if %errorlevel% neq 0 (
    echo ⚠ 没有需要提交的更改或提交失败
)
echo.

REM 设置主分支
echo [5/6] 设置主分支...
git branch -M main
echo.

REM 提示用户
echo [6/6] 准备推送...
echo.
echo ========================================
echo 接下来需要您手动完成：
echo ========================================
echo.
echo 1. 在 GitHub 上创建仓库（如果还没有）：
echo    https://github.com/new
echo.
echo 2. 运行以下命令连接并推送：
echo    git remote add origin https://github.com/您的用户名/仓库名.git
echo    git push -u origin main
echo.
echo 或者使用 GitHub Desktop 图形界面工具
echo.
pause


# GitHub 自动上传脚本
# 使用方法：在脚本开头修改配置信息，然后运行此脚本

# ==================== 配置信息 ====================
# 请填写以下信息：

$GITHUB_USERNAME = ""  # 您的 GitHub 用户名
$REPO_NAME = ""        # 仓库名称（例如：icoinex-trading-bot）
$REPO_IS_PRIVATE = $true  # true = 私有仓库, false = 公开仓库
$GITHUB_TOKEN = ""     # GitHub Personal Access Token（可选，如果使用 HTTPS 需要）

# 提交信息
$COMMIT_MESSAGE = "Initial commit: Add trading bot project"

# ==================== 脚本开始 ====================

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "GitHub 自动上传脚本" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# 检查配置
if ([string]::IsNullOrWhiteSpace($GITHUB_USERNAME)) {
    Write-Host "错误: 请设置 GITHUB_USERNAME" -ForegroundColor Red
    exit 1
}

if ([string]::IsNullOrWhiteSpace($REPO_NAME)) {
    Write-Host "错误: 请设置 REPO_NAME" -ForegroundColor Red
    exit 1
}

# 检查 Git 是否安装
Write-Host "[1/7] 检查 Git 是否已安装..." -ForegroundColor Yellow
try {
    $gitVersion = git --version 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Git 未安装"
    }
    Write-Host "✓ Git 已安装: $gitVersion" -ForegroundColor Green
} catch {
    Write-Host "✗ 错误: Git 未安装或不在 PATH 中" -ForegroundColor Red
    Write-Host "请从 https://git-scm.com/download/win 下载并安装 Git" -ForegroundColor Yellow
    exit 1
}

# 检查 Git 配置
Write-Host "[2/7] 检查 Git 配置..." -ForegroundColor Yellow
$gitUser = git config --global user.name 2>&1
$gitEmail = git config --global user.email 2>&1

if ([string]::IsNullOrWhiteSpace($gitUser) -or [string]::IsNullOrWhiteSpace($gitEmail)) {
    Write-Host "⚠ 警告: Git 用户信息未配置" -ForegroundColor Yellow
    Write-Host "请运行以下命令配置 Git:" -ForegroundColor Yellow
    Write-Host "  git config --global user.name `"您的名字`"" -ForegroundColor Cyan
    Write-Host "  git config --global user.email `"您的邮箱`"" -ForegroundColor Cyan
    Write-Host ""
    $continue = Read-Host "是否继续？(y/n)"
    if ($continue -ne "y" -and $continue -ne "Y") {
        exit 1
    }
} else {
    Write-Host "✓ Git 用户: $gitUser <$gitEmail>" -ForegroundColor Green
}

# 初始化 Git 仓库
Write-Host "[3/7] 初始化 Git 仓库..." -ForegroundColor Yellow
if (Test-Path .git) {
    Write-Host "✓ Git 仓库已存在" -ForegroundColor Green
} else {
    git init
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✓ Git 仓库初始化成功" -ForegroundColor Green
    } else {
        Write-Host "✗ 错误: Git 仓库初始化失败" -ForegroundColor Red
        exit 1
    }
}

# 检查远程仓库
Write-Host "[4/7] 检查远程仓库配置..." -ForegroundColor Yellow
$remoteUrl = git remote get-url origin 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ 已存在远程仓库: $remoteUrl" -ForegroundColor Green
    $updateRemote = Read-Host "是否更新远程仓库地址？(y/n)"
    if ($updateRemote -eq "y" -or $updateRemote -eq "Y") {
        git remote remove origin
    } else {
        Write-Host "使用现有远程仓库..." -ForegroundColor Yellow
        $skipRemote = $true
    }
}

if (-not $skipRemote) {
    # 设置远程仓库 URL
    if ([string]::IsNullOrWhiteSpace($GITHUB_TOKEN)) {
        # 使用 HTTPS（需要手动输入凭据）
        $remoteUrl = "https://github.com/$GITHUB_USERNAME/$REPO_NAME.git"
        Write-Host "使用 HTTPS 方式（推送时需要输入 GitHub 用户名和 Personal Access Token）" -ForegroundColor Yellow
    } else {
        # 使用 Token
        $remoteUrl = "https://$GITHUB_TOKEN@github.com/$GITHUB_USERNAME/$REPO_NAME.git"
    }
    
    git remote add origin $remoteUrl 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) {
        # 如果添加失败，尝试更新
        git remote set-url origin $remoteUrl
    }
    Write-Host "✓ 远程仓库已设置: https://github.com/$GITHUB_USERNAME/$REPO_NAME.git" -ForegroundColor Green
}

# 添加文件
Write-Host "[5/7] 添加文件到暂存区..." -ForegroundColor Yellow
git add .
if ($LASTEXITCODE -eq 0) {
    $fileCount = (git status --short | Measure-Object -Line).Lines
    Write-Host "✓ 已添加 $fileCount 个文件" -ForegroundColor Green
} else {
    Write-Host "✗ 错误: 添加文件失败" -ForegroundColor Red
    exit 1
}

# 提交
Write-Host "[6/7] 提交更改..." -ForegroundColor Yellow
$hasChanges = git diff --cached --quiet
if (-not $hasChanges) {
    git commit -m $COMMIT_MESSAGE
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✓ 提交成功" -ForegroundColor Green
    } else {
        Write-Host "✗ 错误: 提交失败" -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "⚠ 没有需要提交的更改" -ForegroundColor Yellow
}

# 设置主分支
Write-Host "[7/7] 设置主分支并推送到 GitHub..." -ForegroundColor Yellow
git branch -M main 2>&1 | Out-Null

# 检查仓库是否存在
Write-Host "检查 GitHub 仓库是否存在..." -ForegroundColor Yellow
$repoUrl = "https://api.github.com/repos/$GITHUB_USERNAME/$REPO_NAME"
$headers = @{}

if (-not [string]::IsNullOrWhiteSpace($GITHUB_TOKEN)) {
    $headers = @{
        "Authorization" = "token $GITHUB_TOKEN"
    }
}

try {
    $response = Invoke-RestMethod -Uri $repoUrl -Headers $headers -Method Get -ErrorAction SilentlyContinue
    Write-Host "✓ 仓库已存在" -ForegroundColor Green
} catch {
    Write-Host "⚠ 仓库不存在，需要先在 GitHub 上创建" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "请按照以下步骤操作：" -ForegroundColor Cyan
    Write-Host "1. 访问 https://github.com/new" -ForegroundColor Cyan
    Write-Host "2. 仓库名称: $REPO_NAME" -ForegroundColor Cyan
    Write-Host "3. 选择: $(if ($REPO_IS_PRIVATE) { 'Private' } else { 'Public' })" -ForegroundColor Cyan
    Write-Host "4. 不要勾选 'Initialize this repository with a README'" -ForegroundColor Cyan
    Write-Host "5. 点击 'Create repository'" -ForegroundColor Cyan
    Write-Host ""
    $continue = Read-Host "创建完成后，按 Enter 继续..."
}

# 推送
Write-Host "正在推送到 GitHub..." -ForegroundColor Yellow
git push -u origin main 2>&1

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Green
    Write-Host "✓ 上传成功！" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "仓库地址: https://github.com/$GITHUB_USERNAME/$REPO_NAME" -ForegroundColor Cyan
    Write-Host ""
} else {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Red
    Write-Host "✗ 推送失败" -ForegroundColor Red
    Write-Host "========================================" -ForegroundColor Red
    Write-Host ""
    Write-Host "可能的原因：" -ForegroundColor Yellow
    Write-Host "1. 仓库尚未在 GitHub 上创建" -ForegroundColor Yellow
    Write-Host "2. 认证失败（需要 Personal Access Token）" -ForegroundColor Yellow
    Write-Host "3. 网络连接问题" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "如果使用 HTTPS 方式，请确保：" -ForegroundColor Cyan
    Write-Host "- 用户名: 输入您的 GitHub 用户名" -ForegroundColor Cyan
    Write-Host "- 密码: 输入 Personal Access Token（不是账户密码）" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "生成 Token: https://github.com/settings/tokens" -ForegroundColor Cyan
    exit 1
}


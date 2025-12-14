# GitHub Auto Upload Script
# Run this script and follow the prompts

# Set encoding
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "GitHub Auto Upload Script" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check Git
Write-Host "[1/7] Checking Git installation..." -ForegroundColor Yellow
try {
    $gitVersion = git --version 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Git not installed"
    }
    Write-Host "[OK] Git installed: $gitVersion" -ForegroundColor Green
} catch {
    Write-Host "[ERROR] Git not installed or not in PATH" -ForegroundColor Red
    Write-Host "Please download and install Git from: https://git-scm.com/download/win" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

# Check Git config
Write-Host "[2/7] Checking Git user configuration..." -ForegroundColor Yellow
$gitUser = git config --global user.name 2>&1
$gitEmail = git config --global user.email 2>&1

if ([string]::IsNullOrWhiteSpace($gitUser) -or [string]::IsNullOrWhiteSpace($gitEmail)) {
    Write-Host "[WARNING] Git user info not configured" -ForegroundColor Yellow
    Write-Host ""
    $name = Read-Host "Enter your name (for Git commits)"
    $email = Read-Host "Enter your email (for Git commits)"
    
    git config --global user.name $name
    git config --global user.email $email
    Write-Host "[OK] Git configuration completed" -ForegroundColor Green
} else {
    Write-Host "[OK] Git user: $gitUser ($gitEmail)" -ForegroundColor Green
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Enter GitHub Information" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Get user input
$GITHUB_USERNAME = Read-Host "GitHub Username"
$REPO_NAME = Read-Host "Repository Name (e.g., icoinex-trading-bot)"

Write-Host ""
Write-Host "Repository Type:" -ForegroundColor Yellow
Write-Host "1. Public - Anyone can see"
Write-Host "2. Private - Only you can access"
$repoType = Read-Host "Choose (1 or 2, default: 1)"
$REPO_IS_PRIVATE = ($repoType -eq "2")

Write-Host ""
Write-Host "Authentication Method:" -ForegroundColor Yellow
Write-Host "1. Use Personal Access Token (Recommended, can auto-create repo)"
Write-Host "2. Manual username/password (need to create repo first)"
$authType = Read-Host "Choose (1 or 2, default: 1)"

$GITHUB_TOKEN = ""
if ($authType -eq "1" -or [string]::IsNullOrWhiteSpace($authType)) {
    Write-Host ""
    Write-Host "Generate Personal Access Token:" -ForegroundColor Cyan
    Write-Host "1. Visit: https://github.com/settings/tokens" -ForegroundColor Cyan
    Write-Host "2. Click 'Generate new token' -> 'Generate new token (classic)'" -ForegroundColor Cyan
    Write-Host "3. Enter name, select expiration" -ForegroundColor Cyan
    Write-Host "4. Check 'repo' permission (full repository access)" -ForegroundColor Cyan
    Write-Host "5. Click 'Generate token' and copy the token" -ForegroundColor Cyan
    Write-Host ""
    $GITHUB_TOKEN = Read-Host "Enter your Personal Access Token" -AsSecureString
    $BSTR = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($GITHUB_TOKEN)
    $GITHUB_TOKEN = [System.Runtime.InteropServices.Marshal]::PtrToStringAuto($BSTR)
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Starting Upload..." -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Initialize Git repository
Write-Host "[3/7] Initializing Git repository..." -ForegroundColor Yellow
if (Test-Path .git) {
    Write-Host "[OK] Git repository already exists" -ForegroundColor Green
} else {
    git init | Out-Null
    Write-Host "[OK] Git repository initialized" -ForegroundColor Green
}

# Check and update remote repository
Write-Host "[4/7] Configuring remote repository..." -ForegroundColor Yellow
$existingRemote = git remote get-url origin 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "[WARNING] Remote repository exists: $existingRemote" -ForegroundColor Yellow
    $update = Read-Host "Update to new remote repository? (y/n, default: y)"
    if ($update -ne "n" -and $update -ne "N") {
        git remote remove origin
    } else {
        Write-Host "Using existing remote repository..." -ForegroundColor Yellow
        $skipRemote = $true
    }
}

if (-not $skipRemote) {
    if (-not [string]::IsNullOrWhiteSpace($GITHUB_TOKEN)) {
        $remoteUrl = "https://$GITHUB_TOKEN@github.com/$GITHUB_USERNAME/$REPO_NAME.git"
    } else {
        $remoteUrl = "https://github.com/$GITHUB_USERNAME/$REPO_NAME.git"
    }
    
    git remote add origin $remoteUrl 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) {
        git remote set-url origin $remoteUrl
    }
    Write-Host "[OK] Remote repository configured" -ForegroundColor Green
}

# Check if repository exists, create if not and token provided
if (-not [string]::IsNullOrWhiteSpace($GITHUB_TOKEN)) {
    Write-Host "[5/7] Checking GitHub repository..." -ForegroundColor Yellow
    $repoUrl = "https://api.github.com/repos/$GITHUB_USERNAME/$REPO_NAME"
    $headers = @{
        "Authorization" = "token $GITHUB_TOKEN"
        "Accept" = "application/vnd.github.v3+json"
    }
    
    try {
        $response = Invoke-RestMethod -Uri $repoUrl -Headers $headers -Method Get -ErrorAction Stop
        Write-Host "[OK] Repository exists" -ForegroundColor Green
    } catch {
        Write-Host "Repository does not exist, creating..." -ForegroundColor Yellow
        $createRepoUrl = "https://api.github.com/user/repos"
        $body = @{
            name = $REPO_NAME
            private = $REPO_IS_PRIVATE
        } | ConvertTo-Json
        
        try {
            $response = Invoke-RestMethod -Uri $createRepoUrl -Headers $headers -Method Post -Body $body -ContentType "application/json"
            Write-Host "[OK] Repository created successfully" -ForegroundColor Green
        } catch {
            Write-Host "[WARNING] Failed to auto-create repository, please create manually" -ForegroundColor Yellow
            Write-Host "Visit: https://github.com/new" -ForegroundColor Cyan
            Write-Host "Repository Name: $REPO_NAME" -ForegroundColor Cyan
            Write-Host "Type: $(if ($REPO_IS_PRIVATE) { 'Private' } else { 'Public' })" -ForegroundColor Cyan
            Read-Host "Press Enter after creating the repository"
        }
    }
} else {
    Write-Host "[5/7] Please ensure repository is created on GitHub..." -ForegroundColor Yellow
    Write-Host "Visit: https://github.com/new" -ForegroundColor Cyan
    Write-Host "Repository Name: $REPO_NAME" -ForegroundColor Cyan
    Write-Host "Type: $(if ($REPO_IS_PRIVATE) { 'Private' } else { 'Public' })" -ForegroundColor Cyan
    Read-Host "Press Enter after creating the repository"
}

# Add files
Write-Host "[6/7] Adding files to staging area..." -ForegroundColor Yellow
git add . 2>&1 | Out-Null
$fileCount = (git status --short 2>&1 | Measure-Object -Line).Lines
Write-Host "[OK] Added $fileCount files" -ForegroundColor Green

# Commit
Write-Host "[7/7] Committing changes..." -ForegroundColor Yellow
$hasChanges = git diff --cached --quiet 2>&1
if ($LASTEXITCODE -ne 0) {
    git commit -m "Initial commit: Add trading bot project" 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[OK] Commit successful" -ForegroundColor Green
    } else {
        Write-Host "[WARNING] Commit failed, but continuing with push" -ForegroundColor Yellow
    }
} else {
    Write-Host "[WARNING] No changes to commit" -ForegroundColor Yellow
}

# Set main branch and push
Write-Host "Pushing to GitHub..." -ForegroundColor Yellow
git branch -M main 2>&1 | Out-Null

$pushOutput = git push -u origin main 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Green
    Write-Host "[SUCCESS] Upload completed!" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "Repository URL: https://github.com/$GITHUB_USERNAME/$REPO_NAME" -ForegroundColor Cyan
    Write-Host ""
} else {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Red
    Write-Host "[FAILED] Push failed" -ForegroundColor Red
    Write-Host "========================================" -ForegroundColor Red
    Write-Host ""
    Write-Host "Error: $pushOutput" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Possible reasons:" -ForegroundColor Yellow
    Write-Host "1. Repository not created on GitHub" -ForegroundColor Yellow
    Write-Host "2. Authentication failed (invalid token or insufficient permissions)" -ForegroundColor Yellow
    Write-Host "3. Network connection issue" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "If using HTTPS, when prompted for credentials:" -ForegroundColor Cyan
    Write-Host "- Username: Enter your GitHub username" -ForegroundColor Cyan
    Write-Host "- Password: Enter Personal Access Token (not account password)" -ForegroundColor Cyan
    Write-Host ""
}

Read-Host "Press Enter to exit"

# Git Auto Installer Script
# This script will download and install Git for Windows

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Git Auto Installer" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if already installed
Write-Host "[1/4] Checking if Git is already installed..." -ForegroundColor Yellow
try {
    $gitVersion = git --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[OK] Git is already installed: $gitVersion" -ForegroundColor Green
        Write-Host ""
        $continue = Read-Host "Do you want to reinstall? (y/n, default: n)"
        if ($continue -ne "y" -and $continue -ne "Y") {
            Write-Host "Exiting..." -ForegroundColor Yellow
            exit 0
        }
    }
} catch {
    Write-Host "[INFO] Git not found, proceeding with installation..." -ForegroundColor Yellow
}

# Download URL for Git for Windows
$gitUrl = "https://github.com/git-for-windows/git/releases/download/v2.43.0.windows.1/Git-2.43.0-64-bit.exe"
$downloadPath = "$env:TEMP\GitInstaller.exe"

Write-Host "[2/4] Downloading Git installer..." -ForegroundColor Yellow
Write-Host "URL: $gitUrl" -ForegroundColor Cyan
Write-Host "Save to: $downloadPath" -ForegroundColor Cyan
Write-Host ""

try {
    # Download using Invoke-WebRequest
    $ProgressPreference = 'SilentlyContinue'
    Invoke-WebRequest -Uri $gitUrl -OutFile $downloadPath -UseBasicParsing
    Write-Host "[OK] Download completed" -ForegroundColor Green
} catch {
    Write-Host "[ERROR] Download failed: $_" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please download manually from:" -ForegroundColor Yellow
    Write-Host "https://git-scm.com/download/win" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Or try the direct download link:" -ForegroundColor Yellow
    Write-Host $gitUrl -ForegroundColor Cyan
    exit 1
}

Write-Host ""
Write-Host "[3/4] Starting Git installer..." -ForegroundColor Yellow
Write-Host "The installer window will open. Please follow these steps:" -ForegroundColor Cyan
Write-Host "1. Click 'Next' through the installation wizard" -ForegroundColor Cyan
Write-Host "2. Choose installation location (default is fine)" -ForegroundColor Cyan
Write-Host "3. Select components (default is fine)" -ForegroundColor Cyan
Write-Host "4. Choose default editor (default is fine)" -ForegroundColor Cyan
Write-Host "5. Adjust PATH environment (recommended: 'Git from the command line and also from 3rd-party software')" -ForegroundColor Cyan
Write-Host "6. Choose HTTPS transport backend (default is fine)" -ForegroundColor Cyan
Write-Host "7. Configure line ending conversions (default is fine)" -ForegroundColor Cyan
Write-Host "8. Configure terminal emulator (default is fine)" -ForegroundColor Cyan
Write-Host "9. Click 'Install' and wait for completion" -ForegroundColor Cyan
Write-Host "10. Click 'Finish' when done" -ForegroundColor Cyan
Write-Host ""
Read-Host "Press Enter to start the installer"

try {
    # Run the installer
    Start-Process -FilePath $downloadPath -Wait
    Write-Host "[OK] Installer completed" -ForegroundColor Green
} catch {
    Write-Host "[ERROR] Failed to run installer: $_" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please run the installer manually:" -ForegroundColor Yellow
    Write-Host $downloadPath -ForegroundColor Cyan
    exit 1
}

Write-Host ""
Write-Host "[4/4] Verifying installation..." -ForegroundColor Yellow

# Refresh environment variables
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

# Wait a bit for PATH to update
Start-Sleep -Seconds 2

# Check if Git is now available
try {
    $gitVersion = git --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[SUCCESS] Git installed successfully!" -ForegroundColor Green
        Write-Host "Version: $gitVersion" -ForegroundColor Green
        Write-Host ""
        Write-Host "Note: If Git is still not found, you may need to:" -ForegroundColor Yellow
        Write-Host "1. Close and reopen this PowerShell window" -ForegroundColor Yellow
        Write-Host "2. Or restart your computer" -ForegroundColor Yellow
    } else {
        Write-Host "[WARNING] Git may need a restart to be available" -ForegroundColor Yellow
        Write-Host "Please close and reopen PowerShell, or restart your computer" -ForegroundColor Yellow
    }
} catch {
    Write-Host "[WARNING] Git may need a restart to be available" -ForegroundColor Yellow
    Write-Host "Please close and reopen PowerShell, or restart your computer" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Cleaning up installer file..." -ForegroundColor Yellow
if (Test-Path $downloadPath) {
    Remove-Item $downloadPath -Force
    Write-Host "[OK] Cleanup completed" -ForegroundColor Green
}

Write-Host ""
Read-Host "Press Enter to exit"


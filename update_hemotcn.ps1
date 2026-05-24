# ============================================================
#  HemoTCN Update Script
#  Run from Miniforge Prompt with:
#    powershell -ExecutionPolicy Bypass -File update_hemotcn.ps1
# ============================================================

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "   HemoTCN Update Script" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# ── Locate the hemotcn folder (same folder as this script) ────────────────
$HemoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host "HemoTCN folder: $HemoDir" -ForegroundColor Gray
Write-Host ""

# ── Ask for zip path ──────────────────────────────────────────────────────
$ZipPath = Read-Host "Drag and drop the new hemotcn_app_vX.zip here (or paste path)"
$ZipPath = $ZipPath.Trim('"').Trim("'")

if (-not (Test-Path $ZipPath)) {
    Write-Host "ERROR: File not found: $ZipPath" -ForegroundColor Red
    exit 1
}

# ── Back up existing weights ──────────────────────────────────────────────
$WeightsDir    = Join-Path $HemoDir "weights"
$WeightsBackup = Join-Path $env:TEMP "hemotcn_weights_backup"

if (Test-Path $WeightsDir) {
    Write-Host "Backing up weight files..." -ForegroundColor Yellow
    if (Test-Path $WeightsBackup) { Remove-Item $WeightsBackup -Recurse -Force }
    New-Item -ItemType Directory -Path $WeightsBackup -Force | Out-Null
    Get-ChildItem "$WeightsDir\*.pt" -ErrorAction SilentlyContinue |
        Copy-Item -Destination $WeightsBackup -Force
    $backed = (Get-ChildItem "$WeightsBackup\*.pt" -ErrorAction SilentlyContinue).Count
    Write-Host "  Backed up $backed .pt file(s)." -ForegroundColor Gray
} else {
    Write-Host "No weights folder found — skipping backup." -ForegroundColor Gray
}
Write-Host ""

# ── Remove old source files (keep weights folder and this script) ─────────
Write-Host "Cleaning old source files..." -ForegroundColor Yellow
Get-ChildItem $HemoDir -Directory |
    Where-Object { $_.Name -ne "weights" } |
    Remove-Item -Recurse -Force

Get-ChildItem $HemoDir -File |
    Where-Object { $_.Name -ne "update_hemotcn.ps1" } |
    Remove-Item -Force

Write-Host "  Done." -ForegroundColor Gray
Write-Host ""

# ── Extract new zip ───────────────────────────────────────────────────────
Write-Host "Extracting $([System.IO.Path]::GetFileName($ZipPath))..." -ForegroundColor Yellow

Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)

foreach ($entry in $zip.Entries) {
    # Strip the leading "hemotcn/" prefix from zip paths
    $parts = $entry.FullName -split "/"
    if ($parts.Count -lt 2) { continue }          # skip top-level folder entry
    $rel    = ($parts[1..($parts.Count-1)]) -join [System.IO.Path]::DirectorySeparatorChar
    if ([string]::IsNullOrEmpty($rel)) { continue }

    $target = Join-Path $HemoDir $rel

    if ($entry.FullName.EndsWith("/")) {
        # Directory entry
        if (-not (Test-Path $target)) {
            New-Item -ItemType Directory -Path $target -Force | Out-Null
        }
    } else {
        # File entry
        $targetDir = Split-Path $target -Parent
        if (-not (Test-Path $targetDir)) {
            New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
        }
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target, $true)
    }
}

$zip.Dispose()
Write-Host "  Extraction complete." -ForegroundColor Gray
Write-Host ""

# ── Restore weights ───────────────────────────────────────────────────────
$backedFiles = Get-ChildItem "$WeightsBackup\*.pt" -ErrorAction SilentlyContinue
if ($backedFiles.Count -gt 0) {
    Write-Host "Restoring weight files..." -ForegroundColor Yellow
    if (-not (Test-Path $WeightsDir)) {
        New-Item -ItemType Directory -Path $WeightsDir -Force | Out-Null
    }
    $backedFiles | Copy-Item -Destination $WeightsDir -Force
    Write-Host "  Restored $($backedFiles.Count) .pt file(s)." -ForegroundColor Gray
} else {
    Write-Host "No weights to restore. Copy your .pt files to:" -ForegroundColor Yellow
    Write-Host "  $WeightsDir\HemoTCN-Base.pt"
    Write-Host "  $WeightsDir\HemoTCN-Spectral.pt"
}
Write-Host ""

# ── Reinstall package ─────────────────────────────────────────────────────
Write-Host "Reinstalling hemotcn package..." -ForegroundColor Yellow
Push-Location $HemoDir
try {
    pip install -e . -q
    Write-Host "  Done." -ForegroundColor Gray
} catch {
    Write-Host "  WARNING: pip install had issues. Check output above." -ForegroundColor Yellow
} finally {
    Pop-Location
}
Write-Host ""

# ── Done ──────────────────────────────────────────────────────────────────
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "   Update complete!" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

$launch = Read-Host "Launch the app now? (y/n)"
if ($launch -ieq "y") {
    Write-Host "Starting HemoTCN..." -ForegroundColor Cyan
    Set-Location $HemoDir
    streamlit run app.py
} else {
    Write-Host ""
    Write-Host "To launch manually:" -ForegroundColor Gray
    Write-Host "  cd `"$HemoDir`""
    Write-Host "  streamlit run app.py"
}

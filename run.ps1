<#
.SYNOPSIS
    One-command Windows launcher for the Credence Flask web application.
.DESCRIPTION
    Creates `.venv` if missing, installs exact pinned dependencies from `requirements.txt`,
    verifies startup initialization of synthetic reference/calibration state, and launches
    the local Flask server at http://127.0.0.1:5000.
.PARAMETER CheckOnly
    Verify environment setup and synthetic calibration startup without starting the blocking server.
#>
[CmdletBinding()]
param(
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$RequirementsFile = Join-Path $RepoRoot "requirements.txt"
$RunAppFile = Join-Path $RepoRoot "run_app.py"

if (-not (Test-Path $RequirementsFile)) {
    throw "requirements.txt not found at $RequirementsFile"
}
if (-not (Test-Path $RunAppFile)) {
    throw "run_app.py not found at $RunAppFile"
}

if (-not (Test-Path $VenvPython)) {
    $BasePython = Get-Command python -ErrorAction SilentlyContinue
    if ($null -eq $BasePython) {
        $PyLauncher = Get-Command py -ErrorAction SilentlyContinue
        if ($null -eq $PyLauncher) {
            throw "Python 3.12+ was not found on PATH. Install Python and retry."
        }
        Write-Host "[Credence] Creating virtual environment at .venv via py -3..."
        & $PyLauncher.Source -3 -m venv $VenvDir
    }
    else {
        Write-Host "[Credence] Creating virtual environment at .venv..."
        & $BasePython.Source -m venv $VenvDir
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create virtual environment (exit code $LASTEXITCODE)."
    }
}

Write-Host "[Credence] Ensuring pinned requirements are installed..."
& $VenvPython -m pip install --disable-pip-version-check -r $RequirementsFile
if ($LASTEXITCODE -ne 0) {
    throw "pip install failed (exit code $LASTEXITCODE)."
}

if ($CheckOnly) {
    Write-Host "[Credence] Verifying synthetic startup calibration and Flask app..."
    & $VenvPython -c "import run_app; s = run_app.app.config['CREDENCE_STATE']; print(f'Startup OK: calibrated={s.calibrator.is_calibrated}, ref={len(s.reference_pool)}, cal={s.calibrator.calibration_sample_size}, test={len(s.test_set)}')"
    if ($LASTEXITCODE -ne 0) {
        throw "Startup verification failed (exit code $LASTEXITCODE)."
    }
    exit 0
}

Write-Host "[Credence] Starting Flask application (auto-initializes synthetic data on startup)..."
Write-Host "[Credence] Open http://127.0.0.1:5000 in your browser (Ctrl+C to stop)."
& $VenvPython $RunAppFile
if ($LASTEXITCODE -ne 0) {
    throw "Credence application exited with code $LASTEXITCODE."
}

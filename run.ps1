# Script de inicio rápido para Windows (PowerShell)
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

if (-not (Test-Path ".\venv\Scripts\Activate.ps1")) {
    Write-Error "No se encontró el entorno virtual 'venv'. Ejecuta: python -m venv venv"
    exit 1
}

# Asegurar carpetas de trabajo
foreach ($dir in @("input", "output", "masks", "models")) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir | Out-Null
    }
}

# Aviso no bloqueante si ffmpeg no está en PATH (opcional para audio en videos)
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Warning "ffmpeg no se encontró en PATH. El procesamiento de fotos funcionará normal, pero los videos exportados no conservarán pista de audio."
}

Write-Host "Activando entorno virtual..." -ForegroundColor Cyan
. .\venv\Scripts\Activate.ps1

Write-Host "Iniciando LaMa Watermark Cleaner Studio en http://127.0.0.1:7860 ..." -ForegroundColor Green
python app.py

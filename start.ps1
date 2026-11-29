# Arranque en 1 paso — Laya Polymarket AI Trading App (Windows PowerShell)
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "[Setup] Archivo .env creado desde .env.example (modo Paper seguro)." -ForegroundColor Cyan
}

Write-Host "[Setup] Verificando dependencias Python..." -ForegroundColor Cyan
python -m pip install -q -r requirements.txt

Write-Host "[Start] Iniciando Laya Polymarket AI Financial Agent en http://127.0.0.1:8050 ..." -ForegroundColor Green
python server.py

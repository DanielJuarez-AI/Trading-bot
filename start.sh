#!/usr/bin/env bash
# Arranque en 1 paso — Laya Polymarket AI Trading App (Linux / macOS)
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "[Setup] Archivo .env creado desde .env.example (modo Paper seguro)."
fi

echo "[Setup] Verificando dependencias Python..."
python3 -m pip install -q -r requirements.txt

echo "[Start] Iniciando Laya Polymarket AI Financial Agent en http://127.0.0.1:8050 ..."
python3 server.py

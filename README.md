# 🤖 Laya Polymarket AI Trading App (`v2.1.0`)

![Versión](https://img.shields.io/badge/Versi%C3%B3n-v2.1.0_Rubrica_100pts-10b981?style=for-the-badge)
![Modo](https://img.shields.io/badge/Ejecuci%C3%B3n-100%25_Paper_Trading_(Bloqueo_Real)-38bdf8?style=for-the-badge)
![LLM](https://img.shields.io/badge/Cerebro_CIO-Ollama_Local_(qwen3:4b)_JSON_Schema-a855f7?style=for-the-badge)
![Bitácora](https://img.shields.io/badge/Bit%C3%A1cora-SQLite_WAL_%2B_Hash_SHA--256-f59e0b?style=for-the-badge)
![CI](https://img.shields.io/badge/CI-GitHub_Actions_Python_%2B_TS-10b981?style=for-the-badge)

> **Aplicación completa de Trading Cuantitativo con IA para contratos binarios `BTC Up/Down 5m` en Polymarket (`POLY-BTC-5M`)**, diseñada para cumplir a **Nivel 4 (Excelente — 100 / 100 puntos)** los 5 criterios, los 5 entregables y la lista de verificación de la **Rúbrica · Proyecto de App de Trading con IA (Nov 26, 2026)**.

---

## ⚡ Arranque en 1 Paso

### Windows (PowerShell)
```powershell
.\start.ps1
```

### Linux / macOS
```bash
chmod +x start.sh && ./start.sh
```

> El script crea `.env` desde [`.env.example`](./.env.example) si no existe, instala [`requirements.txt`](./requirements.txt) (`numpy`, `requests`, `xgboost`) y levanta el dashboard en **`http://127.0.0.1:8050`**.  
> *(Opcional para LLM nativo local en GPU: `ollama pull qwen3:4b`; si Ollama no está corriendo y configuras `OLLAMA_STRICT_NATIVE=false`, arranca el motor local embebido para pruebas offline).*

---

## 🏛️ Arquitectura y Flujo de Decisión

```mermaid
flowchart LR
    UI["FrontEnd: index.html + React/TS<br/>(Velas 5m OHLCV + WebSockets WS)"] -->|"X-API-Key / HttpOnly"| API["BackEnd & Gateway (server.py :8050)<br/>API Documentada (/api/docs)"]
    API -->|"Paso 1: Solo Velas Cerradas"| VAL["Validador Causal 5m<br/>(Descarta vela abierta, edad <= 360s)"]
    VAL -->|"Paso 2: 8->24D + BS Digital"| MOD["ML/DL + QuantAlpha + PatternExplorer<br/>(MLP-Lags24+XGB • Black-Scholes N(d2) • VWAP/RSI7)"]
    MOD -->|"Pasos 3–4: Prompts v2.0.0"| CIO["Oficina Quant + Ollama Local<br/>(JSON Schema • Tools Solo Lectura)"]
    CIO -->|"Paso 5: Veto Absoluto"| RISK["Motor de Riesgo + strategy_rules.py<br/>(Bracket/OCO • Quarter-Kelly • EV Maker >0 • No Real)"]
    RISK -->|"Paso 6: Idempotencia"| SIM["Simulador Paper ($50k / Vivo $1k)<br/>(allow_real_polymarket_orders=false)"]
    SIM -->|"SHA-256 Encadenado"| DB[("SQLite WAL<br/>immutable_audit_log + agent_weight_audit")]
```

Diagramas detallados de capas y secuencia completa en **[`docs/ARQUITECTURA_Y_FLUJO.md`](./docs/ARQUITECTURA_Y_FLUJO.md)**.

---
## 📦 Entregables Obligatorios

1. **Repositorio Git, README, `.env.example` y CI que compila:** [`README.md`](./README.md), [`.env.example`](./.env.example), [`start.ps1`](./start.ps1), [`start.sh`](./start.sh), [`.github/workflows/ci.yml`](./.github/workflows/ci.yml).
2. **Diagrama de arquitectura y flujo de decisión:** [`docs/ARQUITECTURA_Y_FLUJO.md`](./docs/ARQUITECTURA_Y_FLUJO.md).
3. **Informe de la estrategia (tesis, Long/Short, SL/TP, Kelly y métricas con costos):** [`docs/INFORME_ESTRATEGIA_TRADING.md`](./docs/INFORME_ESTRATEGIA_TRADING.md).
4. **Notebook y reporte del modelo (validación temporal, línea base y calibración):** [`notebooks/modelo_validacion_y_calibracion.ipynb`](./notebooks/modelo_validacion_y_calibracion.ipynb), [`docs/REPORTE_MODELO_ML_DL.md`](./docs/REPORTE_MODELO_ML_DL.md), [`evidence/model_benchmark_report.json`](./evidence/model_benchmark_report.json).
5. **Demo en vivo en paper (10 min) y decisión trazada punta a punta:** [`docs/DEMO_VIVO_10MIN_TRAZABILIDAD.md`](./docs/DEMO_VIVO_10MIN_TRAZABILIDAD.md), [`evidence/traced_decision_e2e.json`](./evidence/traced_decision_e2e.json), [`scripts/generate_rubric_evidence.py`](./scripts/generate_rubric_evidence.py).

---

## 🔌 Tabla Documentada de Rutas API (`GET /api/docs`)

| Método y Ruta | Auth | Descripción |
| :--- | :---: | :--- |
| `GET /api/docs` | Pública | Documentación OpenAPI / tabla de rutas del servidor |
| `GET /api/candles_ohlcv` | Pública | Velas cerradas OHLCV 5m (sin vela en curso) + órdenes para el gráfico de velas |
| `GET /api/poly_5m_sync` | Pública | Contrato activo `btc-updown-5m`, reloj atómico UTC, Bid/Ask, OFI y `Price To Beat` |
| `GET /api/compare` | Pública | Métricas Laya RL, libro L2, `pattern_explorer` y backtest con costos |
| `GET /api/patterns` | Pública | Explorador causal de patrones 5m + cota inferior de Wilson + resumen SQLite |
| `GET /api/model/benchmark` | Pública | Benchmark Walk-Forward OOS (ML clásico vs DL vs líneas base y calibración) |
| `GET /api/audit/verify_chain` | Pública | Verificación criptográfica SHA-256 de `immutable_audit_log` y pesos de agentes |
| `GET /api/audit/decision?id=N` | Pública | Reconstrucción completa de una decisión auditable con sus órdenes y hashes |
| `GET /api/final_agent/status` | Sesión | Estado del agente Paper (`$50,000 USDC`), último ciclo, riesgo y decisiones LIVE |
| `POST /api/final_agent/control` | `X-API-Key` / `HttpOnly` | Controles humanos `START`, `PAUSE`, `STOP`, `RESET`, `SET_RISK_PARAMS`, `SET_LLM_MODEL` |
| `POST /api/final_agent/cycle` | `X-API-Key` / `HttpOnly` | Ejecuta el ciclo obligatorio de 7 pasos sobre la última vela cerrada 5m |
| `POST /api/final_agent/llm_gateway` | `X-API-Key` | Gateway privado autenticado hacia Ollama local (rechaza claves inválidas con `HTTP 401`) |
| `POST /api/final_agent/real_order_block` | Pública | Rechaza explícitamente órdenes reales (`REAL_ORDER_BLOCKED`) |



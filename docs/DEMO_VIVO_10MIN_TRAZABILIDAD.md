# 🎬 Entregable 5: Guion de Demo en Vivo (10 Minutos) y Decisión Trazada Punta a Punta

---

## 1. Guion Cronometrado de Demo en Vivo en Paper (10 Minutos)

| Minuto | Sección | Qué mostrar en vivo | Endpoint / Archivo verificable |
| :---: | :--- | :--- | :--- |
| **0:00–1:30** | **Arranque en 1 paso y Seguridad** | Ejecutar `./start.ps1` (o `./start.sh`), abrir `http://127.0.0.1:8050`, verificar `.env.example` sin secretos y demostrar rechazo `HTTP 401` sin `X-API-Key` + rechazo de órdenes reales (`REAL_ORDER_BLOCKED`). | `start.ps1`, `/api/docs`, `/api/final_agent/real_order_block` |
| **1:30–3:30** | **FrontEnd Tiempo Real & Velas OHLCV** | Mostrar WebSocket vivo (Polymarket RTDS Chainlink + CLOB WS), gráfico de **Velas Cerradas 5m OHLCV + EMA9**, libro L2 (Bid/Ask/Spread/Microprice/OFI) y reloj atómico UTC con bloqueo `<60s`. | `/api/candles_ohlcv`, `/api/poly_5m_sync` |
| **3:30–5:30** | **Modelo ML/DL, Quant Alpha y Calibración** | Revisar el HUD `Quant Alpha` (`BS Fair vs Ask • Edge Maker`), el Explorador de Patrones (7 patrones + Wilson), las 4 barras de confianza (`P1`, `P2`, `MLP >= 85%`, `Conjunta`) y el benchmark Walk-Forward OOS. | `/api/patterns`, `/api/model/benchmark`, `notebooks/modelo_validacion_y_calibracion.ipynb` |
| **5:30–7:30** | **Ejecución de Ciclo CIO + Riesgo Determinista** | Pulsar **Ejecutar Ciclo**, inspeccionar la tarjeta **Dictamen del Cerebro CIO (Qwen)** (JSON estructurado, latencia local, justificación, `prompt_version v2.0.0`) y los controles **Pausar / Detener** (sin liquidación forzada). | `POST /api/final_agent/cycle`, `POST /api/final_agent/control` |
| **7:30–9:30** | **Trazabilidad Punta a Punta y Bitácora SHA-256** | Consultar `GET /api/audit/verify_chain` y `GET /api/audit/decision`, verificando en vivo la cadena de hashes SHA-256 (`valid: true`), el plan Bracket/OCO sellado antes de entrar y la reconstrucción completa de la decisión. | `/api/audit/verify_chain`, `/api/audit/decision`, `evidence/traced_decision_e2e.json` |
| **9:30–10:00** | **Tests Automatizados y CI** | Ejecutar `python -m unittest discover -s tests -p "test_*.py" -v` mostrando los **22 tests en `OK`** (`test_01` a `test_23`) y mostrar `.github/workflows/ci.yml`. | `tests/test_rubric_verification.py`, `.github/workflows/ci.yml` |

---

## 2. Decisión Real Trazada de Punta a Punta (`evidence/traced_decision_e2e.json`)

Generada de forma reproducible ejecutando `python scripts/generate_rubric_evidence.py`:

### Fase A — Entrada Planificada (Decisión `#1`, Vela `2026-11-03T09:50:00Z`)
1. **Validación de Vela Cerrada (Paso 1):** vela 5m validada (`data_age_sec = 15.0s <= 360s`, orden cronológico verificado, cero uso de datos futuros).
2. **Señal, Quant Alpha y Explorador de Patrones (Paso 2):**
   - `Laya-1`: `UP (TRENDING, 94.3% conf)` | `Laya-2`: `OPTIMAL (dir_edge +19.07%, spread 1.00%, imb +0.42)`.
   - `Quant Alpha`: `DISLOCATION_BS_ARB (UP) | BS=81.3% vs CLOB=52.0% | MakerEdge=+14.85% | VWAP=+2.41ATR | RSI7=91.2 | NORMAL_REGIME`.
   - Patrón detectado: `Continuación de Impulso + Flujo (UP, LOW_VOL) • n=17 (SQLite=0) • WR 47.1% (Wilson 29.0%) • Juicio: NEUTRAL`.
3. **Propuesta del Cerebro CIO (Pasos 3–4):**
   - `prompt_version`: **`2.0.0`** (`laya-cio-json-strict-v2`), `action: "BUY"`, JSON validado por esquema estricto.
   - Justificación: *"Laya-1: UP (TRENDING, 94.3% conf) | Laya-2: OPTIMAL (dir_edge +19.07%, spread 1.00%, imb +0.42)"*.
4. **Riesgo Determinista y Plan Bracket/OCO sellado ANTES de ejecutar (Paso 5):**
   - `risk_status`: **`APPROVED_BUY`** | `order_type`: **`BRACKET_OCO`** | `exposure_mode`: **`LONG_UP`**
   - Tamaño: **`$2,500.00 USDC`** (`5.0%` del patrimonio `$50,000.00 USDC`, `4,807.69 shares` planificadas)
   - Entrada: **`0.5200`** | **SL:** `0.4576` (`-12.0%`) | **TP:** `0.5824` (`+12.0%`) | **Tiempo máximo:** `900s`
   - Invalidación pre-escrita: *"Invalidar si el pronóstico de Laya revierte contra UP por >0.5% o si el tiempo abierto supera 900s sin alcanzar TP."*
5. **Ejecución Paper (Paso 6):** compra ejecutada con `0.0%` fee Paper y deslizamiento L2 dinámico, sellada en `immutable_audit_log`.

### Fase B — Salida Automática por Take-Profit y Auditoría de Pesos (Decisión `#2`, Vela `2026-11-03T09:55:00Z`)
- Al subir el contrato a `0.6100`, `evaluate_bracket_exit` dispara **`TAKE_PROFIT_TRIGGERED` (`+16.19% >= +12.0%`)**, vendiendo `4,761.90 shares [UP]` y registrando la auditoría de pesos de agentes (`laya_1: 0.45`, `laya_2: 0.35`, `pattern_explorer: 0.20`) en `agent_weight_audit` y `immutable_audit_log`.

### Fase C — Verificación Criptográfica de la Bitácora Inmutable SHA-256
- **Entradas selladas en cadena:** `6` (`DECISION #1` → `TRADE_PLAN #1` → `PAPER_ORDER #1 BUY` → `DECISION #2` → `PAPER_ORDER #2 SELL` → `AGENT_WEIGHT_AUDIT #1`).
- **Integridad verificada:** `valid = true`, `broken_seq = null`, `reason = "OK"`.
- **Head Hash SHA-256:** `c7948586cb3c04a42c80a0a087f1e40905bba6ecaedbe8ee2c7faf8a48022b1a`.

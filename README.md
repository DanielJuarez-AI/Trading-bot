# Laya-Trading-Bot

![Laya / Polymarket AI — Quantitative 5m Binary Trading Engine](./docs/assets/hero_banner.svg)

![version](https://img.shields.io/badge/version-v2.1.0-34d399?style=flat-square)
![mode](https://img.shields.io/badge/mode-100%25_Paper_Only-0ea5e9?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12-eab308?style=flat-square)
![ML / DL](https://img.shields.io/badge/ML%2FDL-MLP--Lags24_%2B_XGBoost-a855f7?style=flat-square)
![CIO Brain](https://img.shields.io/badge/CIO_Brain-Ollama_qwen3:4b-6366f1?style=flat-square)
![Audit](https://img.shields.io/badge/Audit-SQLite_SHA--256-f59e0b?style=flat-square)<br/>
![Strategy](https://img.shields.io/badge/Strategy-Black--Scholes_N(d2)_%C2%B7_4_Playbooks-64748b?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-22_%2F_22_passing-10b981?style=flat-square)
![CI](https://img.shields.io/badge/CI-GitHub_Actions-10b981?style=flat-square)

**Versión actual:** [`v2.1.0`](https://github.com/DanielJuarez-AI/Trading-bot/releases/tag/v2.1.0) · [Arquitectura](./docs/ARQUITECTURA_Y_FLUJO.md) · [Estrategia](./docs/INFORME_ESTRATEGIA_TRADING.md) · [Modelo ML/DL](./docs/REPORTE_MODELO_ML_DL.md) · [Demo 10 min](./docs/DEMO_VIVO_10MIN_TRAZABILIDAD.md) · [Verificaciones](#-comandos-de-verificación)

Plataforma cuantitativa de trading algorítmico asistido por IA para mercados binarios **BTC Up / Down 5m (`POLY-BTC-5M`)** en Polymarket: `velas cerradas 5m → microestructura causal 24D → MLP-Lags24 + XGBoost + Black-Scholes N(d2) → Cerebro CIO (Ollama Local) → riesgo determinista Bracket/OCO → bitácora SHA-256`. Base funcional para Windows y Linux/macOS con interfaz en tiempo real (`60 FPS`), gateway HTTP privado y motor Python local.

El núcleo del sistema reside en [`server.py`](./server.py), [`polymarket_final_agent.py`](./polymarket_final_agent.py), [`quant_strategies.py`](./quant_strategies.py) y [`index.html`](./index.html). Incluye un pipeline Walk-Forward reproducible ([`model_evaluation.py`](./model_evaluation.py)) para validar fuera de muestra sin fuga de futuro, y opera en modo **100% Paper Trading** con bloqueo estricto de órdenes reales (`allow_real_polymarket_orders=false`).

![Laya Polymarket AI Dashboard](./docs/assets/dashboard_live.png)

### 📸 Vista del Modelo Funcionando en Vivo (Web Dashboard)

| Velas 5m OHLCV, Patrones y Dictamen CIO | Constelación Fluida de 8 Nodos y Telemetría Real |
| :---: | :---: |
| ![Velas 5m OHLCV, Explorador de Patrones y Dictamen CIO](./docs/assets/model_ohlcv_patterns.png) | ![Constelación de Arquitectura Completa con Pulsos Fluidos](./docs/assets/cio_constellation_audit.png) |
| *Explorador de Patrones (Wilson), 48 velas cerradas 5m + EMA9, Dictamen `qwen3:4b` y sello SHA-256 (`Íntegra`).* | *Pulsos de flujo en vivo entre Oráculos, `MLP-Lags24 + XGBoost`, Scouts Laya, CIO Qwen, Riesgo CLOB y SQLite WAL.* |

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
> *(Opcional para LLM nativo local: `ollama pull qwen3:4b`; si Ollama no está corriendo y configuras `OLLAMA_STRICT_NATIVE=false`, arranca el motor local embebido para pruebas offline).*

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

## 📋 Cumplimiento de la Rúbrica (Nivel 4 · Excelente)

| # | Criterio | Peso | Evidencia Verificable en el Repositorio |
| :-: | :--- | :-: | :--- |
| **1** | **App: FrontEnd y BackEnd** | **20** | Separación FrontEnd ([`index.html`](./index.html), [`frontend/src/react/`](./frontend/src/react/)) / BackEnd-Gateway ([`server.py`](./server.py), [`ollama_gateway.py`](./ollama_gateway.py)) / Broker Paper ([`paper_trading_sim.py`](./paper_trading_sim.py)); gráfico de **velas cerradas 5m OHLCV + EMA9** (`#candlesOhlcvCanvas`); WebSockets con reconexión + failover; claves solo en `.env` (`.gitignore`); **bitácora inmutable con cadena SHA-256** (`immutable_audit_log` + `/api/audit/verify_chain`); arranque 1 paso (`start.ps1`/`start.sh`) y CI ([`.github/workflows/ci.yml`](./.github/workflows/ci.yml)). |
| **2** | **Consideraciones financieras** | **25** | Velas cerradas OHLCV 5m; indicadores microestructurales (`Parkinson`, `Garman-Klass`, `Realized Vol`, `VWAP`, `ATR14`, `RSI7`, `Stoikov Microprice`, `Weighted OBI`, `OFI 15s`) y valuación **Black-Scholes Digital (`Φ(d2)`)** en [`quant_strategies.py`](./quant_strategies.py); métricas completas post-costos (`Win Rate`, `Expectativa/trade`, `Profit Factor`, `Sharpe`, `Sortino`, `Calmar`, `Max Drawdown`) en [`strategy_rules.py`](./strategy_rules.py) y [`paper_trading_sim.py`](./paper_trading_sim.py); comisiones dinámicas Maker/Taker + spread + slippage; **SL/TP/Max-Hold/Breakeven definidos antes de entrar** (`BRACKET_OCO`); **Quarter-Kelly (`<= 1/2`)**; límites deterministas + Circuit Breaker (`3` pérdidas consecutivas → enfriamiento `5m`). |
| **3** | **Aprendizaje (ML / DL) y predicciones** | **20** | Validación temporal Walk-Forward (`60% Train / 20% Val / 20% OOS Test`) sin fuga (`no_lookahead_verified=true`) en [`model_evaluation.py`](./model_evaluation.py) y [`notebooks/modelo_validacion_y_calibracion.ipynb`](./notebooks/modelo_validacion_y_calibracion.ipynb); compara líneas base (`Majority`, `Buy & Hold`) vs **ML clásico (`Logistic Regression L2`)** vs **DL (`Laya MLP-Lags24 + XGBoost Prior`)**; calibración Platt (`Brier`, `ECE`, bins), PnL OOS post-costos superando las líneas base (`+$728.80` ML / `+$682.06` DL vs `+$319.43` Buy & Hold) y análisis de resultados y limitaciones en [`docs/REPORTE_MODELO_ML_DL.md`](./docs/REPORTE_MODELO_ML_DL.md). |
| **4** | **IA como cerebro de operaciones** | **15** | Agentes con rol único (`Laya-1`, `Laya-2`, `Laya-3`, `PatternExplorer`, `QuantAlpha v2.1`, `Cerebro CIO`); JSON Schema estricto (impidiendo `SELL` con `0` shares); riesgo determinista con veto absoluto + veto de EV negativo post-costos; timeout + backoff + abstención `HOLD`; reconstrucción completa punta a punta (`/api/audit/decision`); **pesos de agentes auditados en SQLite** (`agent_weight_audit`); **prompts versionados (`v2.0.0`)** + sanitización anti *prompt injection*. |
| **5** | **Trading: Entry, Long y Short** | **20** | Tesis cuantitativa multi-régimen (`DISLOCATION_BS_ARB`, `LIQUIDITY_SWEEP_REVERSAL`, `HIGH_VOL_MOMENTUM`, `LOW_VOL_MEAN_REVERSION`) y reglas compartidas Backtest == Vivo en [`strategy_rules.py`](./strategy_rules.py) + [`quant_strategies.py`](./quant_strategies.py); reglas `LONG_UP` y `SHORT_DOWN_SYNTHETIC` simétricas (justificando formalmente por qué no se usa short con margen en mercados binarios); órdenes **Bracket/OCO** (`SL`, `TP`, `MAX_HOLD_TIME`, `INVALIDATION`, `BREAKEVEN_LOCK`, `HOLD_TO_EXPIRY`) selladas antes de ejecutar. |
| | **TOTAL** | **100** | **22 pruebas automatizadas en `tests/test_rubric_verification.py` (`test_01` a `test_23`) + CI + 5 entregables completos** |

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

---

## ✅ Lista de Verificación Pre-Entrega (8 / 8)

- [x] Las claves no aparecen en el repositorio ni en el navegador (`.env` en `.gitignore`, `.env.example` limpio, validado en `test_02` y CI)
- [x] La app rechaza el endpoint real (`allow_real_polymarket_orders=false`, `REAL_ORDER_BLOCKED`, validado en `test_03` y CI)
- [x] Ninguna decisión usa la vela en curso ni datos futuros (`open_candle_discarded`, `no_lookahead_verified=true`, validado en `test_03`, `test_16`, `test_22`, `test_23`)
- [x] Toda operación tiene SL, TP, tiempo máximo y tamaño calculado antes de entrar (`build_bracket_order_plan` sellado en `TRADE_PLAN`, validado en `test_21`)
- [x] Las métricas incluyen comisiones y deslizamiento (`compute_financial_metrics`, `paper_trading_sim.py`, `model_evaluation.py`, validado en `test_21`, `test_22`)
- [x] El modelo supera a una línea base fuera de muestra (`beats_baseline_oos=true` en `model_evaluation.py --check`, validado en `test_22`)
- [x] La IA no puede enviar órdenes ni saltar el riesgo (`DeterministicRiskEngine`, `llm_can_modify_risk_limits=false`, validado en `test_05`, `test_06`)
- [x] Cada decisión se puede reconstruir desde la bitácora (`reconstruct_decision_trace` + cadena SHA-256 `verify_audit_chain`, validado en `test_20`)

---

## 🧪 Comandos de Verificación

```bash
# 1. Suite completa de pruebas (22 tests: test_01 a test_23)
#    (Si Ollama no está corriendo en 127.0.0.1:11434, usar OLLAMA_STRICT_NATIVE=false)
python -m unittest discover -s tests -p "test_*.py" -v

# 2. Benchmark Walk-Forward OOS (ML clásico vs DL vs líneas base)
python model_evaluation.py --check

# 3. Regenerar evidencia punta a punta con sellos SHA-256
python scripts/generate_rubric_evidence.py
```

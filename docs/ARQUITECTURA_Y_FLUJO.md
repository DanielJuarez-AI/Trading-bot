# 🏛️ Entregable 2: Diagrama de Arquitectura y Flujo de Decisión

Este documento detalla la separación de capas (**FrontEnd**, **BackEnd / Gateway Privado**, **Broker / Simulador Paper** y **Persistencia Inmutable SHA-256**) y el flujo determinista de decisión punta a punta para `POLY-BTC-5M`.

---

## 1. Arquitectura General por Capas (FrontEnd / BackEnd / Broker Paper)

```mermaid
flowchart TB
    subgraph FE["Capa 1 · FrontEnd (Navegador — 0 Secretos)"]
        UI["index.html (v2.1.0, Dark Mode) + React 18 / TypeScript<br/>(frontend/src/react/PolymarketAgentDashboard.tsx)"]
        OHLCV["Gráfico Velas 5m OHLCV + EMA9 + HUD Quant Alpha<br/>(#candlesOhlcvCanvas + Constelación Pulsos Fluidos)"]
        WS["WebSockets Tiempo Real con Reconexión<br/>(Polymarket RTDS Chainlink + CLOB WS + Coinbase Lead-Lag)"]
        CTRL["Controles Unificados + Circuit Breaker<br/>(Iniciar / Pausar / Detener • Ventana 25–120s • EV Maker >0 • Racha 3)"]
    end

    subgraph BE["Capa 2 · BackEnd y Gateway Privado (server.py :8050)"]
        API["API HTTP Documentada (/api/docs)<br/>Auth: X-API-Key + Cookie HttpOnly SameSite=Strict"]
        VAL["Paso 1: Validador Velas Cerradas 5m<br/>(Descarta vela abierta, valida orden y edad <= 360s)"]
        FEAT["Paso 2: 8->24D Causales + Escalador v1.0.0<br/>+ LayaRLAgent (MLP+XGB) + QuantStrategies v2.1 (BS Digital/VWAP/RSI7) + PatternExplorer"]
        GW["Paso 3–4: PrivateOllamaGateway (ollama_gateway.py)<br/>Prompts Versionados v2.0.0 + Anti-Prompt-Injection + JSON Schema"]
        LLM["Ollama Local 127.0.0.1:11434 (qwen3:4b)<br/>Solo Lectura • 0% Nube • Timeout + Backoff + Abstención HOLD"]
        RISK["Paso 5: DeterministicRiskEngine + strategy_rules.py<br/>Veto Absoluto • Bracket/OCO + Breakeven/Hold-to-Expiry • Bloqueo <60s"]
    end

    subgraph BR["Capa 3 · Broker Simulado Paper & Persistencia Inmutable"]
        SIM["Simulador Paper Polymarket ($50,000 USDC / Vivo $1,000)<br/>allow_real_polymarket_orders = false"]
        DB[("SQLite WAL (data/polymarket_agent.db)<br/>agent_decisions • paper_orders • processed_candles<br/>pattern_outcomes • agent_weight_audit • immutable_audit_log (SHA-256)")]
    end

    WS --> UI
    UI --> OHLCV
    CTRL -->|"POST /api/final_agent/control"| API
    UI -->|"GET /api/final_agent/status, /api/candles_ohlcv, /api/audit/verify_chain"| API
    API --> VAL --> FEAT --> GW --> LLM
    LLM -->|"JSON Estricto (BUY|HOLD|SELL)"| GW --> RISK
    RISK -->|"Solo si Aprobado (Bracket/OCO)"| SIM --> DB
    RISK -->|"Si Vetado -> HOLD + Registro"| DB
```

---

## 2. Flujo de Decisión Punta a Punta (7 Pasos + Veto Determinista)

```mermaid
sequenceDiagram
    autonumber
    participant MKT as Polymarket Gamma/CLOB (5m)
    participant VAL as Validador Causal (Paso 1)
    participant MOD as MLP-Lags24 + PatternExplorer (Paso 2)
    participant CIO as Oficina Quant: Laya-1/2 + Qwen CIO (Pasos 3–4)
    participant RSK as Motor de Riesgo + Bracket/OCO (Paso 5)
    participant SIM as Simulador Paper (Paso 6)
    participant AUD as Bitácora Inmutable SHA-256 (SQLite)

    MKT->>VAL: Velas 5m + Libro L2 (Bid/Ask, Microprice, OFI, OBI)
    VAL->>VAL: Descarta vela abierta en curso; valida orden y antigüedad <= 360s
    VAL->>MOD: Velas cerradas verificadas (0 look-ahead)
    MOD->>CIO: Pronóstico calibrado + Patrón causal (Wilson) + Estado Portafolio
    Note over CIO: Prompt v2.0.0 sanitizado; tools solo lectura; enum sin SELL si position_shares=0
    CIO-->>RSK: Propuesta JSON estricta {action, symbol, candle_date, justification}
    Note over RSK: La IA NUNCA envía órdenes ni modifica límites
    RSK->>RSK: Verifica: Estado RUNNING, <60s, Exposición <=20%, Pérdida Diaria <=5%, Cuotas 15¢–75¢, No Short/Margen
    alt Propuesta APROBADA (BUY UP o BUY DOWN)
        RSK->>AUD: Sella TRADE_PLAN (Bracket/OCO: SL, TP, Max-Hold, Invalidación) con SHA-256
        RSK->>SIM: Ejecuta orden Paper (idempotente por candle_timestamp)
        SIM->>AUD: Sella PAPER_ORDER + DECISION con hash encadenado prev_hash -> entry_hash
    else Propuesta VETADA o HOLD
        RSK->>AUD: Sella DECISION (final_action=HOLD, risk_status=VETO_*) con SHA-256
    end
```

---

## 3. Garantías de Seguridad e Integridad
1. **Aislamiento de secretos:** `.env` existe solo en el servidor y está excluido en `.gitignore`; ninguna variable privada se inyecta en `index.html` ni en `frontend/`.
2. **Rechazo de órdenes reales:** `config/risk_config.json` fija `allow_real_polymarket_orders: false`, y `POST /api/final_agent/real_order_block` bloquea cualquier intento con `REAL_ORDER_BLOCKED`.
3. **Integridad verificable:** Toda decisión (`DECISION`), plan previo (`TRADE_PLAN`), orden (`PAPER_ORDER`) y actualización de pesos (`AGENT_WEIGHT_AUDIT`) se sella en `immutable_audit_log` con cadena SHA-256 verificable mediante `GET /api/audit/verify_chain`.

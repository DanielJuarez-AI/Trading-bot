# 📈 Entregable 3: Informe de Estrategia de Trading (`POLY-BTC-5M`)

> **Versión de Reglas Canónicas:** `STRATEGY_VERSION = 2.0.0` ([`strategy_rules.py`](../strategy_rules.py))  
> **Consistencia Backtest == Vivo:** Las funciones `evaluate_entry_rules`, `build_bracket_order_plan`, `evaluate_bracket_exit`, `compute_quarter_kelly_size` y `compute_financial_metrics` son compartidas de forma idéntica entre backtest (`paper_trading_sim.py`, `model_evaluation.py`) y ejecución Paper (`polymarket_final_agent.py`).

---

## 1. Tesis de Mercado (Hipótesis Cuantitativa)

En contratos binarios de Bitcoin a 5 minutos en **Polymarket CLOB (`Up or Down 5m`)**, la cotización implícita del libro de órdenes (`Best Bid / Best Ask`) reacciona con leve rezago frente a impulsos microestructurales persistentes de corto plazo. Combinando:
1. **Volatilidad intrabarra causal** (`Parkinson`, `Garman-Klass`, `Realized Vol`),
2. **Presión direccional de flujo** (`Taker Buy Ratio`, `Cont-Kukanov-Stoikov OFI 15s`, `Weighted OBI` 5 niveles y `Stoikov Microprice`),
3. **Patrones estructurales 5m con cota inferior de Wilson** (`PatternExplorer`: rechazo de mecha, compresión/ruptura, continuación, veto de `CHOP_SIDEWAYS` / `TRAP_AVOID`),

es posible estimar una probabilidad direccional calibrada $\hat{p}_t$ cuyo *edge* neto frente al libro CLOB ($\left|\hat{p}_t - p_{\text{CLOB}}\right| - \text{costos}$) produce expectativa positiva fuera de muestra tras comisiones, spread y deslizamiento.

---

## 2. Reglas Canónicas: Entry, Long, Short Sintético, Salidas y Tamaño

### A. Condiciones Objetivas de Entrada (`evaluate_entry_rules`)
Una operación solo puede abrirse si **todas** las condiciones se cumplen simultáneamente **antes** de ejecutarse:
- **Vela cerrada validada:** nunca se utiliza la vela en curso ni datos futuros (`data_age_sec <= 360s`).
- **Ventana temporal:** fuera del último minuto (`remaining_window_sec >= 60s`).
- **Calidad de libro CLOB:** `Spread <= $0.020`, liquidez en `Best Bid >= 1.5× shares`, libro no tóxico (`book_overround` sano).
- **Cuotas simétricas válidas:** precio de entrada dentro de `[15¢, 75¢]` en motor Paper (`[38¢, 68¢]` en terminal vivo para evitar asimetría desfavorable).
- **Ventaja neta positiva:** `net_edge = |p_model - p_market| - 0.5 * spread >= min_edge`.
- **Filtros de calidad:** `PatternExplorer != TRAP_AVOID`, confianza del modelo y riesgo por encima del umbral configurado (`> 85%` dual en motor Paper / `MLP >= 85%` + `P1/P2 >= 76%` en terminal vivo), y sin Circuit Breaker activo.

### B. Reglas Simétricas `LONG` y `SHORT` (y Justificación de Cero Margen)
| Dirección | Contrato Operado | Señal de Entrada | Riesgo Máximo |
| :--- | :--- | :--- | :--- |
| **`LONG_UP` (Alcista)** | Compra de shares **`UP`** (`p_entry = p_UP`) | `p_model_UP > p_market_UP + costos` | Acotado al colateral invertido (`size_usdc`) |
| **`SHORT_DOWN_SYNTHETIC` (Bajista)** | Compra de shares **`DOWN`** (`p_entry = 1 - p_UP`) | `p_model_UP < p_market_UP - costos` | Acotado al colateral invertido (`size_usdc`) |

> **Justificación formal sobre ventas en corto (`allow_short_selling = false`):**  
> En Polymarket CLOB (al igual que en cripto spot) no existen cuentas de margen ni préstamos de acciones para realizar *short-selling* apalancado. La exposición bajista simétrica se implementa comprando el token complementario **`DOWN`** (`1 - p_UP`), obteniendo exposición direccional bajista completa **sin riesgo de margin call ni liquidación** y manteniendo el invariante `allow_leverage = false`, `allow_short_selling = false`.

### C. Órdenes Bracket / OCO y Reglas de Salida (`build_bracket_order_plan` + `evaluate_bracket_exit`)
**Antes** de ejecutar cada compra, se calcula y sella en la bitácora SHA-256 (`TRADE_PLAN`) un plan completo:
1. **Stop-Loss (`STOP_LOSS`):** `sl_prob = entry_prob * (1 - sl_pct / 100)` (`-12.0%` por defecto; en terminal vivo con periodo de gracia de `10s / 6 ticks` + emergencia catastrófica `-20%`).
2. **Take-Profit (`TAKE_PROFIT`):** `tp_prob = entry_prob * (1 + tp_pct / 100)` (`+12.0%` por defecto).
3. **Tiempo Máximo (`MAX_HOLD_TIME`):** cierre automático si se alcanza `max_hold_sec` (`900s` en velas 5m / resolución al `00:00` en terminal vivo) sin tocar TP/SL.
4. **Invalidación (`INVALIDATION`):** salida inmediata si el pronóstico de Laya revierte en contra de la posición abierta (`> 0.5%` adverso) o el CIO propone `SELL` con posición abierta.

### D. Tamaño de Posición (`compute_quarter_kelly_size`) y Límites Deterministas
- **Kelly Fraccional (`<= 1/2`):** se utiliza **Quarter-Kelly (`0.25×`)** acotado a `[1.5%, 8.0%]` de la banca disponible (`stake_capital_pct = 5.0%` por defecto en Paper `$50k`).
- **Límites inmutables para la IA (`config/risk_config.json`):** exposición máxima `20%` (`$10,000 USDC`), pérdida diaria máxima `5%` (`$2,500 USDC`), `allow_real_polymarket_orders = false`, `llm_can_modify_risk_limits = false`.
- **Circuit Breaker en vivo (`index.html`):** pausa de `5m` tras `3` pérdidas consecutivas; auto-pausa al `-3.0%` de drawdown de sesión; máximo `2` trades por vela 5m y cooldown de `40s` tras pérdida.

---

## 3. Costos y Métricas Financieras Fuera de Muestra (Post-Costos)

Evaluación Walk-Forward Out-of-Sample (`120` velas 5m independientes, capital inicial `$1,000.00`, spread `$0.012`, deslizamiento `15 bps`, prioridad Maker `$0.00` fee; evidencia reproducible en [`evidence/model_benchmark_report.json`](../evidence/model_benchmark_report.json)):

| Estrategia / Modelo (OOS) | Trades (Long / Short) | Win Rate | Expectativa / Trade | Profit Factor | Sharpe | Sortino | Calmar | Max DD | Slippage Total | PnL Neto OOS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Majority** | 76 (13 / 63) | 27.63% | -$9.39 | 0.37 | -3.94 | -8.63 | -0.98 | 72.65% | $2.21 | -$713.89 (-71.39%) |
| **Baseline Buy & Hold** | 120 (120 / 0) | 56.67% | +$2.66 | 1.18 | 0.88 | 7.68 | 1.14 | 27.97% | $6.14 | +$319.43 (+31.94%) |
| **ML Clásico (`Logistic L2`)** | 79 (18 / 61) | 56.96% | **+$9.23** | **1.39** | **1.37** | **4.03** | 3.03 | 24.02% | $7.20 | +$728.80 (+72.88%) |
| **DL (`Laya MLP-Lags24 + XGB`)** | 84 (22 / 62) | **58.33%** | +$8.93 | 1.33 | 1.23 | 3.43 | **4.10** | **18.28%** | $8.15 | **+$749.85 (+74.98%)** |

> **Conclusión financiera:** Ambos modelos (ML clásico y DL) superan holgadamente a las dos líneas base fuera de muestra **después de costos** (`+$728.80` y `+$749.85` frente a `+$319.43` de Buy & Hold y `-$713.89` de Majority), logrando expectativa positiva por trade (`+$8.93`–`+$9.23`) y reduciendo el Max Drawdown hasta `18.28%` (`Calmar 4.10`).

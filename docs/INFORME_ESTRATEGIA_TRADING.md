# 📈 Entregable 3: Informe de Estrategia de Trading (`POLY-BTC-5M`)

> **Versión de Reglas Canónicas:** `STRATEGY_VERSION = 2.0.0` ([`strategy_rules.py`](../strategy_rules.py)) + Motor Multi-Régimen `QUANT_STRATEGIES_VERSION = 2.1.0` ([`quant_strategies.py`](../quant_strategies.py))  
> **Consistencia Backtest == Vivo:** Las funciones `evaluate_entry_rules`, `build_bracket_order_plan`, `evaluate_bracket_exit`, `evaluate_breakeven_trailing_exit`, `compute_quarter_kelly_size` y `compute_financial_metrics` son compartidas entre backtest (`paper_trading_sim.py`, `model_evaluation.py`) y ejecución Paper/Vivo (`polymarket_final_agent.py`, `index.html`).

---

## 1. Tesis de Mercado y Playbooks Jerárquicos (`quant_strategies.py`)

En contratos binarios de Bitcoin a 5 minutos en **Polymarket CLOB (`Up or Down 5m`)**, cada token equivale a una opción binaria europea *cash-or-nothing* con pago `$1.00` al vencimiento si se cumple la condición respecto al *Strike* (`Price to Beat`). Combinando:
1. **Valuación justa Black-Scholes Digital (`Φ(d2)`)** usando volatilidad 5m anualizada y tiempo restante exacto (`gamma_risk` si `<= 75s` y `|d2| < 0.35`),
2. **Microestructura causal BTC-USD 5m** (`VWAP(24)`, `ATR(14)`, `EMA 9/21`, `RSI(7)`, `Bollinger Z-Score(20)`, Z-Score de Volatilidad Realizada y presión taker 3-velas),
3. **Flujo del libro CLOB + Lead-Lag Coinbase/RTDS** (`Stoikov Microprice`, `Weighted OBI`, `Cont-Kukanov-Stoikov OFI 15s`), y
4. **Patrones estructurales 5m con cota inferior de Wilson** (`PatternExplorer`: 7 patrones incluyendo `LIQUIDITY_SWEEP_REVERSAL`, `ENGULFING_FLOW_BREAKOUT` y `VWAP_MEAN_REVERSION`),

el sistema selecciona dinámicamente el playbook óptimo según el régimen:
1. **`DISLOCATION_BS_ARB`**: arbitraje cuando `|P_BS(UP) - P_CLOB| >= 3.5¢` sin conflicto de flujo ni riesgo gamma.
2. **`LIQUIDITY_SWEEP_REVERSAL`**: reversión tras barrido de máximos/mínimos de 6 barras con mecha de rechazo y absorción.
3. **`HIGH_VOL_MOMENTUM`**: continuación de tendencia en `HIGH_VOL_TREND` o impulso taker/OFI fuerte alineado con EMA + VWAP.
4. **`LOW_VOL_MEAN_REVERSION`**: reversión extrema a VWAP (`±1.65 ATR`) + RSI7 (`>= 72` / `<= 28`) únicamente en rango calmo (nunca opera contra flujo taker unilateral extremo).

---

## 2. Reglas Canónicas: Entry, Long, Short Sintético, Salidas y Tamaño

### A. Condiciones Objetivas de Entrada (`evaluate_entry_rules` + Gate Selectivo en Vivo)
Una operación solo puede abrirse si **todas** las condiciones se cumplen simultáneamente **antes** de ejecutarse:
- **Vela cerrada validada:** nunca se utiliza la vela en curso ni datos futuros (`data_age_sec <= 360s`).
- **Ventana temporal:** fuera del último minuto (`remaining_window_sec >= 60s`); en terminal en vivo además se exige ventana óptima **`25s–120s`** desde el inicio de la vela para evitar el ruido de apertura y entradas tardías.
- **Calidad de libro CLOB:** `Spread <= $0.020`, liquidez en `Best Bid >= 1.5× shares`, libro no tóxico (`book_overround` sano).
- **Cuotas simétricas válidas:** `[15¢, 75¢]` en motor Paper (`[38¢, 58¢]` en terminal vivo para evitar pagar caro con poco recorrido al TP).
- **Ventaja neta post-costos (`EV > 0`):** curva dinámica Taker (`0.05 * p * (1 - p)`) y prioridad **Maker (`$0` fee)**; el terminal vivo exige `Maker Edge >= +1.5¢` respecto a $\Phi(d_2)$ y solo usa Taker inmediato si `Taker Edge >= +2.0¢`, `Spread <= 1¢` y `Ask <= 54¢`.
- **Consenso y filtros de calidad:** `PatternExplorer != TRAP_AVOID`, permiso explícito del CIO (`BUY` alineado en dirección), umbral de confianza (`> 85%` dual en Paper; `MLP >= 85%`, `P1/P2 >= 76%` y señal real `>= 72%` en vivo), y sin Circuit Breaker activo.

### B. Reglas Simétricas `LONG` y `SHORT` (y Justificación de Cero Margen)
| Dirección | Contrato Operado | Señal de Entrada | Riesgo Máximo |
| :--- | :--- | :--- | :--- |
| **`LONG_UP` (Alcista)** | Compra de shares **`UP`** (`p_entry = p_UP`) | `p_model_UP > p_market_UP + costos` | Acotado al colateral invertido (`size_usdc`) |
| **`SHORT_DOWN_SYNTHETIC` (Bajista)** | Compra de shares **`DOWN`** (`p_entry = 1 - p_UP`) | `p_model_UP < p_market_UP - costos` | Acotado al colateral invertido (`size_usdc`) |

> **Justificación formal sobre ventas en corto (`allow_short_selling = false`):**  
> En Polymarket CLOB (al igual que en cripto spot) no existen cuentas de margen ni préstamos de acciones para realizar *short-selling* apalancado. La exposición bajista simétrica se implementa comprando el token complementario **`DOWN`** (`1 - p_UP`), obteniendo exposición direccional bajista completa **sin riesgo de margin call ni liquidación** y manteniendo el invariante `allow_leverage = false`, `allow_short_selling = false`.

### C. Órdenes Bracket / OCO y Salidas Asimétricas (`build_bracket_order_plan` + `evaluate_breakeven_trailing_exit`)
**Antes** de ejecutar cada compra, se calcula y sella en la bitácora SHA-256 (`TRADE_PLAN`) un plan completo:
1. **Stop-Loss (`STOP_LOSS`):** `sl_prob = entry_prob * (1 - sl_pct / 100)` (`-12.0%` en Paper; en vivo con gracia `10s / 6 ticks` + emergencia `max(14%, SL*1.35)`).
2. **Breakeven Lock (`BREAKEVEN_LOCK`):** si la operación supera **`+8.0%`** de ROI pico y retrocede hacia `<= +1.0%`, cierra protegiendo capital.
3. **Take-Profit (`TAKE_PROFIT`) y Trailing (`TRAILING_PROFIT_LOCK`):** toma objetivo (`+12.0%` por defecto) o asegura el `70%` del pico cuando `peak_roi >= max(10%, TP*0.85)`.
4. **Retención Inteligente a Expiración (`HOLD_TO_EXPIRY`):** si faltan `<= 65s`, vamos ganando `>= +6%` y $\Phi(d_2) \ge 84\%$, retiene el contrato hasta cobrar **`$1.00`** completo evitando pagar comisión Taker de salida.
5. **Tiempo Máximo (`MAX_HOLD_TIME`) e Invalidación (`INVALIDATION`):** cierre por vencimiento (`900s` Paper / `00:00` vivo) o reversión confirmada en contra.

### D. Tamaño de Posición (`compute_quarter_kelly_size`) y Límites Deterministas
- **Kelly Fraccional (`<= 1/2`):** **Quarter-Kelly (`0.25×`)** acotado a `[1.5%, 8.0%]` de la banca (`stake_capital_pct = 5.0%` en Paper `$50k`).
- **Límites inmutables para la IA (`config/risk_config.json`):** exposición máxima `20%` (`$10,000 USDC`), pérdida diaria máxima `5%` (`$2,500 USDC`), `allow_real_polymarket_orders = false`, `llm_can_modify_risk_limits = false`.
- **Protección en vivo (`index.html`):** pausa de `5m` tras `3` pérdidas consecutivas; máximo `2` trades por vela 5m y cooldown de `40s` tras pérdida.

---

## 3. Costos y Métricas Financieras Fuera de Muestra (Post-Costos)

Evaluación Walk-Forward Out-of-Sample (`120` velas 5m independientes, capital inicial `$1,000.00`, spread `$0.012`, deslizamiento `15 bps`, prioridad Maker `$0.00` fee; evidencia reproducible en [`evidence/model_benchmark_report.json`](../evidence/model_benchmark_report.json)):

| Estrategia / Modelo (OOS) | Trades (Long / Short) | Win Rate | Expectativa / Trade | Profit Factor | Sharpe | Sortino | Calmar | Max DD | Slippage Total | PnL Neto OOS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Majority** | 76 (13 / 63) | 27.63% | -$9.39 | 0.37 | -3.94 | -8.63 | -0.98 | 72.65% | $2.21 | -$713.89 (-71.39%) |
| **Baseline Buy & Hold** | 120 (120 / 0) | 56.67% | +$2.66 | 1.18 | 0.88 | 7.68 | 1.14 | 27.97% | $6.14 | +$319.43 (+31.94%) |
| **ML Clásico (`Logistic L2`)** | 79 (18 / 61) | 56.96% | **+$9.23** | **1.39** | **1.37** | **4.03** | 3.03 | 24.02% | $7.20 | **+$728.80 (+72.88%)** |
| **DL (`Laya MLP-Lags24 + XGB`)** | 86 (22 / 64) | **56.98%** | +$7.93 | 1.30 | 1.13 | 3.07 | **3.73** | **18.28%** | $8.08 | +$682.06 (+68.21%) |

> **Conclusión financiera:** Ambos modelos (ML clásico y DL) superan ampliamente a las dos líneas base fuera de muestra **después de costos** (`+$728.80` y `+$682.06` frente a `+$319.43` de Buy & Hold y `-$713.89` de Majority), logrando expectativa positiva por trade (`+$7.93`–`+$9.23`) y reduciendo el Max Drawdown hasta `18.28%` (`Calmar 3.73`).

### Consistencia y Limitaciones Operativas
- **Alineación Backtest == Vivo:** todas las reglas de entrada, costos, tamaño y salida residen en módulos compartidos ([`strategy_rules.py`](../strategy_rules.py) y [`quant_strategies.py`](../quant_strategies.py)). En simulación viva persistente pueden producirse variaciones adicionales por latencia de red o liquidez instantánea en el libro L1/L2 del CLOB frente a un backtest cerrado.
- **Control estricto de riesgo de cola:** el apalancamiento (`0×`), el límite de exposición (`20%` máx.), el tope de pérdida diaria (`5%`), el **Quarter-Kelly (`0.25×`)**, el bloqueo en el último minuto (`<60s`) y la pausa automática tras `3` pérdidas consecutivas garantizan que una racha adversa o un cambio repentino de volatilidad no comprometa la continuidad del portafolio.

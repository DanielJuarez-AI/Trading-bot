# 🧠 Entregable 4: Reporte de Modelo (ML / DL), Validación Temporal y Calibración

> **Notebook reproducible:** [`notebooks/modelo_validacion_y_calibracion.ipynb`](../notebooks/modelo_validacion_y_calibracion.ipynb)  
> **Script ejecutable:** `python model_evaluation.py --check` ([`model_evaluation.py`](../model_evaluation.py))  
> **Evidencia JSON generada:** [`evidence/model_benchmark_report.json`](../evidence/model_benchmark_report.json)  
> **Endpoint API en vivo:** `GET /api/model/benchmark`

---

## 1. Definición del Problema y Causalidad (0 Look-Ahead)

- **Objetivo:** estimar la probabilidad calibrada $P(y_t = 1 \mid \mathcal{F}_t)$ de que la **siguiente vela cerrada** de 5 minutos (`t+1`) cierre alcista (`close[t+1] >= open[t+1]`).
- **Features causales (`8D` base $\rightarrow$ `24D` temporales en `LayaRLAgent`):**
  1. `parkinson_vol_5m`, `garman_klass_vol_5m`, `realized_vol_5m`
  2. `log_return_5m`, `volume_zscore_5m` (ventana móvil estrictamente pasada `[t-20..t]`)
  3. `taker_buy_ratio_5m`, `polymarket_clob_mid`, `polymarket_momentum_5m`
  4. En `LayaRLAgent`: codificación causal `[X_t, ΔX_t, X_t - EMA(X_t)]` (`24` dimensiones).
- **Verificación automatizada de no fuga (`no_lookahead_verified = true`):** `model_evaluation.py`, `test_16`, `test_22` y `test_23` (para las features adicionales de microestructura `VWAP`, `ATR(14)`, `RSI(7)`, `RV Z-Score` en [`quant_strategies.py`](../quant_strategies.py)) perturban precios futuros después del punto de corte y comprueban causalidad bit a bit.

---

## 2. Esquema de Validación Temporal (Walk-Forward Cronológico)

| Bloque | Muestras | Porcentaje | Uso Estricto |
| :--- | :---: | :---: | :--- |
| **Train** | `359` velas 5m | `60%` | Ajuste exclusivo del escalador (`mean/std`), pesos de `Logistic Regression L2` y pesos de `LayaRLAgent (MLP-Lags24 + XGBoost)` desde inicialización limpia |
| **Validation** | `120` velas 5m | `20%` | Ajuste exclusivo de calibración de probabilidad de Platt `(a, b)` sin tocar `Test` |
| **Test (Out-of-Sample)** | `120` velas 5m | `20%` | Evaluación final fuera de muestra (Accuracy, Brier, Log-Loss, ECE y trading simulado post-costos) |

---

## 3. Comparación Out-of-Sample: Líneas Base vs ML Clásico vs DL

| Modelo | Accuracy OOS | Brier Score OOS | Log-Loss OOS | ECE OOS | PnL Neto Post-Costos | Expectativa / Trade | Supera Línea Base |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline Majority (`Train Prior`)** | `43.33%` | `0.25585` | `0.70488` | `0.10149` | `-$713.89` | `-$9.39` | Referencia |
| **2. Baseline Buy & Hold (`Always UP`)** | `56.67%` | `0.24583` | `0.68479` | `0.01667` | `+$319.43` | `+$2.66` | Referencia |
| **3. ML Clásico (`Logistic Regression L2`)** | `56.67%` | **`0.22491`** | **`0.64023`** | `0.12962` | **`+$728.80`** | **`+$9.23`** | **Sí (`Brier` y `PnL`)** |
| **4. DL (`Laya MLP-Lags24 + XGBoost Prior`)** | **`59.17%`** | **`0.23176`** | `0.65528` | `0.10636` | `+$682.06` | `+$7.93` | **Sí (`Brier` y `PnL`)** |

---

## 4. Calibración de Probabilidades (`Reliability Bins` — Modelo DL OOS)

| Intervalo de Probabilidad Predicha | Muestras (`n`) | Probabilidad Media Predicha | Frecuencia Empírica Real (`UP`) | Brecha (`|pred - real|`) |
| :--- | :---: | :---: | :---: | :---: |
| `0.25 – 0.38` | `27` | `0.3158` | `0.3704` | `0.0545` |
| `0.38 – 0.50` | `58` | `0.4467` | `0.5345` | `0.0877` |
| `0.50 – 0.62` | `25` | `0.5678` | `0.7200` | `0.1522` |
| `0.62 – 0.75` | `10` | `0.6604` | `0.9000` | `0.2396` |

- La frecuencia empírica crece **monótonamente** con la probabilidad predicha (`37.0% → 53.5% → 72.0% → 90.0%`), lo cual valida que las probabilidades calibradas son útiles para dimensionar posiciones mediante **Quarter-Kelly** y exigir confianza elevada antes de entrar.
- Adicionalmente, en [`checkpoints/training_evidence_t4.json`](../checkpoints/training_evidence_t4.json) se conserva la evidencia histórica de entrenamiento en GPU NVIDIA Tesla T4 (`22,176` velas 5m, `Brier 0.2184 → 0.0887`).

---

## 5. Interpretación de Resultados y Limitaciones

1. **Interpretación comparativa ML vs DL vs Líneas Base:**
   - **`ML Clásico (Logistic L2)`** obtiene el mejor **Brier Score (`0.22491`)**, menor **Log-Loss (`0.64023`)** y mayor **Profit Factor (`1.39`)**, mostrando que un modelo lineal regularizado captura de manera estable el sesgo direccional principal cuando el número de muestras es acotado (`359` Train).
   - **`DL (Laya MLP-Lags24 + XGBoost Prior)`** alcanza la mayor **Accuracy OOS (`59.17%`)**, la menor caída máxima (**Max Drawdown `18.28%`** vs `24.02%` ML y `27.97%` Buy & Hold) y el mejor **Calmar (`3.73`)**, gracias a la combinación de retardos causales `24D` y la penalización Brier en el Actor-Crítico.
   - **Superación consistente:** ambas arquitecturas superan holgadamente después de costos tanto a `Majority` (`-$713.89`) como a `Buy & Hold` (`+$319.43`).
2. **Ruido intrabarra y no estacionariedad a 5 minutos:**
   - A temporalidad de `5m`, la relación señal/ruido de BTC-USD es intrínsecamente baja y las distribuciones cambian bruscamente ante eventos macro o liquidaciones en cascada. Por ello el sistema clasifica el régimen de volatilidad (`HIGH_VOL_TREND` vs `LOW_VOL_RANGE` en [`quant_strategies.py`](../quant_strategies.py)) y se abstiene (`HOLD` / `NO_TRADE_CHOP`) en rangos sin ventaja neta.
3. **Fricción de microestructura y curva de comisiones Taker:**
   - Cerca de la zona de paridad (`50¢`), la comisión dinámica Taker de Polymarket (`0.05 * p * (1 - p)`) y el *spread* `Bid/Ask` absorben cualquier *edge* inferior a `~2¢`. Por esta limitación estructural se priorizan entradas **Maker (`$0` fee)** y se veta cualquier entrada cuyo *Maker Edge* respecto a $\Phi(d_2)$ no cubra los costos de salida.
4. **Alcance muestral y varianza en colas de probabilidad:**
   - El benchmark Walk-Forward reproducible evalúa `120` velas OOS (`600` totales) bajo spread y deslizamiento modelados (`$0.012`, `15 bps`). En los intervalos extremos (`0.62–0.75`, `n=10`) la varianza estadística es mayor; esto se acota operando con **Quarter-Kelly (`0.25×`)** y aplicando la **cota inferior de Wilson** en `PatternExplorer` para evitar sobreconfiar en muestras pequeñas.

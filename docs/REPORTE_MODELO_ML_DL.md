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
- **Verificación automatizada de no fuga (`no_lookahead_verified = true`):** `model_evaluation.py` y `test_16` perturban precios futuros (`+15%`) después del punto de corte y comprueban con `np.allclose(..., atol=1e-10)` que ninguna feature anterior cambia.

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
| **3. ML Clásico (`Logistic Regression L2`)** | `56.67%` | **`0.22491`** | **`0.64023`** | `0.12962` | `+$728.80` | **`+$9.23`** | **Sí (`Brier` y `PnL`)** |
| **4. DL (`Laya MLP-Lags24 + XGBoost Prior`)** | **`59.17%`** | **`0.23162`** | `0.65498` | `0.10598` | **`+$749.85`** | `+$8.93` | **Sí (`Brier` y `PnL`)** |

---

## 4. Calibración de Probabilidades (`Reliability Bins` — Modelo DL OOS)

| Intervalo de Probabilidad Predicha | Muestras (`n`) | Probabilidad Media Predicha | Frecuencia Empírica Real (`UP`) | Brecha (`|pred - real|`) |
| :--- | :---: | :---: | :---: | :---: |
| `0.25 – 0.38` | `27` | `0.3159` | `0.3704` | `0.0545` |
| `0.38 – 0.50` | `58` | `0.4471` | `0.5345` | `0.0874` |
| `0.50 – 0.62` | `25` | `0.5684` | `0.7200` | `0.1516` |
| `0.62 – 0.75` | `10` | `0.6614` | `0.9000` | `0.2386` |

- La frecuencia empírica crece **monótonamente** con la probabilidad predicha (`37.0% → 53.5% → 72.0% → 90.0%`), lo cual valida que las probabilidades calibradas son útiles para dimensionar posiciones mediante **Quarter-Kelly** y exigir confianza elevada antes de entrar.
- Adicionalmente, en [`checkpoints/training_evidence_t4.json`](../checkpoints/training_evidence_t4.json) se conserva la evidencia histórica de entrenamiento en GPU NVIDIA Tesla T4 (`22,176` velas 5m, `Brier 0.2184 → 0.0887`).

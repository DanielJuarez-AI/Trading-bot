import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


PATTERN_LABELS: Dict[str, str] = {
    "WICK_REJECTION_REVERSAL": "Rechazo de Mecha (Trampa / Reversión)",
    "VOLATILITY_SQUEEZE_BREAKOUT": "Compresión y Ruptura de Volatilidad",
    "MOMENTUM_CONTINUATION": "Continuación de Impulso + Flujo",
    "CHOP_SIDEWAYS": "Rango Lateral / Ruido (Chop)",
    "LIQUIDITY_SWEEP_REVERSAL": "Barrido de Liquidez (Stop-Hunt + Absorción)",
    "ENGULFING_FLOW_BREAKOUT": "Envolvente con Flujo Institucional",
    "VWAP_MEAN_REVERSION": "Reversión a VWAP (Agotamiento Extremo)",
    "NORMAL_TREND": "Tendencia Estructural Estándar",
}


def wilson_lower_bound(wins: int, n: int, z: float = 1.645) -> float:
    """
    Calcula la cota inferior del intervalo de Wilson para una proporción binomial.
    Evita confiar en muestras pequeñas (ej. 2 de 2 = 100% queda fuertemente penalizado).
    z=1.645 corresponde a ~95% de confianza unilateral (90% bilateral).
    """
    if n <= 0:
        return 0.0
    w = max(0, min(int(wins), int(n)))
    p_hat = float(w) / float(n)
    z2 = z * z
    denom = 1.0 + (z2 / float(n))
    center = p_hat + (z2 / (2.0 * float(n)))
    margin = z * math.sqrt((p_hat * (1.0 - p_hat) / float(n)) + (z2 / (4.0 * float(n) * float(n))))
    lower = (center - margin) / denom
    return max(0.0, min(1.0, lower))


def _extract_ohlcv(candle: Any) -> Tuple[float, float, float, float, float, float]:
    """
    Extrae (open, high, low, close, volume, taker_buy_base) soportando formato lista Binance y dict.
    """
    if isinstance(candle, dict):
        o = float(candle.get("open", candle.get("o", 0.0)))
        h = float(candle.get("high", candle.get("h", o)))
        l = float(candle.get("low", candle.get("l", o)))
        c = float(candle.get("close", candle.get("c", o)))
        v = float(candle.get("volume", candle.get("v", 1.0)))
        tb = float(candle.get("taker_buy_base", candle.get("taker_buy", v * 0.5)))
        return o, h, l, c, v, tb

    o = float(candle[1])
    h = float(candle[2])
    l = float(candle[3])
    c = float(candle[4])
    v = float(candle[5]) if len(candle) > 5 else 1.0
    tb = float(candle[9]) if len(candle) > 9 else v * 0.5
    return o, h, l, c, v, tb


def classify_candle_pattern(
    klines_window: List[Any],
    clob_l2: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Clasificador causal de patrón sobre velas cerradas hasta la barra más reciente (`klines_window[-1]`).
    Nunca inspecciona datos futuros ni realiza backprop neuronal por segundo.
    """
    if not klines_window or len(klines_window) < 6:
        return {
            "pattern_code": "CHOP_SIDEWAYS",
            "pattern_label": PATTERN_LABELS["CHOP_SIDEWAYS"],
            "direction_bias": "NEUTRAL",
            "vol_regime": "NORMAL_VOL",
            "taker_ratio": 0.5,
            "wick_ratio": 0.0,
            "body_ratio": 0.0,
            "vol_ratio": 1.0,
            "vwap_dev_atr": 0.0,
            "rsi_7": 50.0,
        }

    from quant_strategies import compute_btc_microstructure_indicators

    micro = compute_btc_microstructure_indicators(klines_window[-30:])
    vwap_dev_atr = float(micro.get("vwap_dev_atr", 0.0))
    rsi_7 = float(micro.get("rsi_7", 50.0))

    parsed = [_extract_ohlcv(k) for k in klines_window[-30:]]
    o, h, l, c, v, tb = parsed[-1]
    rng = max(h - l, 1e-9)
    rng_rel = rng / max(c, 1.0)
    body = abs(c - o)
    body_ratio = body / rng
    upper_wick = max(0.0, h - max(o, c))
    lower_wick = max(0.0, min(o, c) - l)
    upper_wick_ratio = upper_wick / rng
    lower_wick_ratio = lower_wick / rng
    dominant_wick_ratio = max(upper_wick_ratio, lower_wick_ratio)
    taker_ratio = (tb / v) if v > 1e-9 else 0.5
    taker_ratio = max(0.0, min(1.0, taker_ratio))

    ofi_val = 0.0
    if isinstance(clob_l2, dict) and clob_l2:
        raw_ofi = clob_l2.get("clob_ofi_15s", clob_l2.get("ofi_norm", clob_l2.get("imbalance", 0.0)))
        try:
            ofi_val = float(raw_ofi or 0.0)
        except (TypeError, ValueError):
            ofi_val = 0.0

    rel_ranges = [max(k_h - k_l, 1e-9) / max(k_c, 1.0) for (_, k_h, k_l, k_c, _, _) in parsed]
    if len(rel_ranges) >= 10:
        baseline_slice = rel_ranges[-25:-5] if len(rel_ranges) > 10 else rel_ranges[:-1]
        prior4_slice = rel_ranges[-5:-1]
    else:
        baseline_slice = rel_ranges[:-1]
        prior4_slice = rel_ranges[-min(4, len(rel_ranges) - 1) - 1 : -1]

    median_range = float(np.median(baseline_slice)) if baseline_slice else rng_rel
    median_range = max(median_range, 1e-6)
    prior4_mean = float(np.mean(prior4_slice)) if prior4_slice else median_range
    recent5_mean = float(np.mean(rel_ranges[-5:]))
    vol_ratio = recent5_mean / median_range

    if vol_ratio <= 0.85:
        vol_regime = "LOW_VOL"
    elif vol_ratio >= 1.35:
        vol_regime = "HIGH_VOL"
    else:
        vol_regime = "NORMAL_VOL"

    pattern_code = "NORMAL_TREND"
    direction_bias = "UP" if c >= o else "DOWN"

    # 1. Rechazo fuerte de mecha (posible trampa / falsa ruptura)
    if rng_rel >= 0.0004 and (upper_wick_ratio >= 0.55 or lower_wick_ratio >= 0.55):
        pattern_code = "WICK_REJECTION_REVERSAL"
        direction_bias = "DOWN" if upper_wick_ratio >= lower_wick_ratio else "UP"
    # 2. Compresión previa + ruptura de rango con cuerpo sólido
    elif prior4_mean <= (0.85 * median_range) and rng_rel >= (1.25 * median_range) and body_ratio >= 0.50:
        pattern_code = "VOLATILITY_SQUEEZE_BREAKOUT"
        direction_bias = "UP" if c > o else "DOWN"
    # 3. Continuación de impulso: 3 velas consecutivas + taker/OFI alineado
    else:
        last3 = parsed[-3:]
        all_up = all(k[3] > k[0] for k in last3)
        all_down = all(k[3] < k[0] for k in last3)
        if all_up and (taker_ratio >= 0.56 or ofi_val >= 0.15):
            pattern_code = "MOMENTUM_CONTINUATION"
            direction_bias = "UP"
        elif all_down and (taker_ratio <= 0.44 or ofi_val <= -0.15):
            pattern_code = "MOMENTUM_CONTINUATION"
            direction_bias = "DOWN"
        # 4. Chop / Rango lateral estrecho sin presión neta
        elif rng_rel <= (0.75 * median_range) and (0.45 <= taker_ratio <= 0.55) and body_ratio < 0.45:
            pattern_code = "CHOP_SIDEWAYS"
            direction_bias = "NEUTRAL"
        else:
            # 5. Barrido de Liquidez (Stop-Hunt sobre últimos 6 máximos/mínimos)
            prev6_high = max(k[1] for k in parsed[-7:-1]) if len(parsed) >= 7 else h
            prev6_low = min(k[2] for k in parsed[-7:-1]) if len(parsed) >= 7 else l
            if len(parsed) >= 7 and h > prev6_high and c < prev6_high and upper_wick_ratio >= 0.38:
                pattern_code = "LIQUIDITY_SWEEP_REVERSAL"
                direction_bias = "DOWN"
            elif len(parsed) >= 7 and l < prev6_low and c > prev6_low and lower_wick_ratio >= 0.38:
                pattern_code = "LIQUIDITY_SWEEP_REVERSAL"
                direction_bias = "UP"
            else:
                # 6. Envolvente con Flujo Institucional
                po, _, _, pc, _, _ = parsed[-2]
                prior_body = abs(pc - po)
                if body_ratio >= 0.55 and prior_body > 1e-8 and body >= 1.3 * prior_body:
                    if c > o and pc < po and (taker_ratio >= 0.55 or ofi_val >= 0.12):
                        pattern_code = "ENGULFING_FLOW_BREAKOUT"
                        direction_bias = "UP"
                    elif c < o and pc > po and (taker_ratio <= 0.45 or ofi_val <= -0.12):
                        pattern_code = "ENGULFING_FLOW_BREAKOUT"
                        direction_bias = "DOWN"
                # 7. Reversión a VWAP en agotamiento extremo sin flujo unilateral
                if pattern_code == "NORMAL_TREND" and 0.36 <= taker_ratio <= 0.64:
                    if vwap_dev_atr >= 1.7 and rsi_7 >= 74.0:
                        pattern_code = "VWAP_MEAN_REVERSION"
                        direction_bias = "DOWN"
                    elif vwap_dev_atr <= -1.7 and rsi_7 <= 26.0:
                        pattern_code = "VWAP_MEAN_REVERSION"
                        direction_bias = "UP"

    return {
        "pattern_code": pattern_code,
        "pattern_label": PATTERN_LABELS.get(pattern_code, pattern_code),
        "direction_bias": direction_bias,
        "vol_regime": vol_regime,
        "taker_ratio": round(taker_ratio, 4),
        "wick_ratio": round(dominant_wick_ratio, 4),
        "body_ratio": round(body_ratio, 4),
        "vol_ratio": round(vol_ratio, 3),
        "vwap_dev_atr": round(vwap_dev_atr, 3),
        "rsi_7": round(rsi_7, 2),
    }


def evaluate_pattern_judgment(
    pattern_code: str,
    wins: int,
    n_samples: int,
) -> Tuple[str, float, float]:
    """
    Calcula win rate %, cota inferior de Wilson % y juicio empírico (`FAVORABLE`, `NEUTRAL`, `TRAP_AVOID`).
    """
    if n_samples <= 0:
        return "NEUTRAL", 50.0, 0.0
    win_rate_pct = round((float(wins) / float(n_samples)) * 100.0, 1)
    wilson_lower_pct = round(wilson_lower_bound(wins, n_samples, z=1.645) * 100.0, 1)

    if pattern_code == "CHOP_SIDEWAYS" and n_samples >= 5 and win_rate_pct < 50.0:
        judgment = "TRAP_AVOID"
    elif n_samples >= 8 and wilson_lower_pct >= 54.0:
        judgment = "FAVORABLE"
    elif n_samples >= 8 and win_rate_pct < 44.0:
        judgment = "TRAP_AVOID"
    else:
        judgment = "NEUTRAL"
    return judgment, win_rate_pct, wilson_lower_pct


class PatternExplorer:
    """
    Explorador empírico de patrones 5m:
    - Detecta el patrón estructural de la última vela cerrada sin look-ahead.
    - Ejecuta minado causal sobre las velas cerradas recientes y combina con los resultados
      reales guardados en SQLite (`pattern_outcomes`) usando cota inferior de Wilson.
    """

    def analyze(
        self,
        closed_klines: List[Any],
        clob_l2: Optional[Dict[str, Any]] = None,
        db_stats: Optional[Dict[str, Dict[str, Any]]] = None,
        max_hist_bars: int = 90,
    ) -> Dict[str, Any]:
        active = classify_candle_pattern(closed_klines or [], clob_l2=clob_l2)
        hist_counts: Dict[str, List[int]] = {}  # pattern_code -> [n, wins]

        n_klines = len(closed_klines or [])
        if n_klines >= 10:
            start_idx = max(8, n_klines - int(max_hist_bars))
            for idx in range(start_idx, n_klines - 1):
                pat_i = classify_candle_pattern(closed_klines[: idx + 1], clob_l2=None)
                code_i = pat_i["pattern_code"]
                bias_i = pat_i["direction_bias"]
                next_o, _, _, next_c, _, _ = _extract_ohlcv(closed_klines[idx + 1])

                if bias_i == "UP":
                    won_i = 1 if next_c > next_o else 0
                elif bias_i == "DOWN":
                    won_i = 1 if next_c < next_o else 0
                else:
                    won_i = 1 if abs(next_c - next_o) / max(next_o, 1.0) < 0.0005 else 0

                bucket = hist_counts.setdefault(code_i, [0, 0])
                bucket[0] += 1
                bucket[1] += won_i

        db_map = db_stats if isinstance(db_stats, dict) else {}
        all_codes = set(hist_counts.keys()) | set(db_map.keys()) | {active["pattern_code"]}

        catalog_rows: List[Dict[str, Any]] = []
        active_stats: Optional[Dict[str, Any]] = None

        for code in sorted(all_codes):
            h_n, h_w = hist_counts.get(code, [0, 0])
            db_entry = db_map.get(code, {}) if isinstance(db_map.get(code), dict) else {}
            db_n = int(db_entry.get("n", 0) or 0)
            db_w = int(db_entry.get("wins", 0) or 0)

            tot_n = h_n + db_n
            tot_w = h_w + db_w
            losses = max(0, tot_n - tot_w)
            judgment, wr_pct, wilson_pct = evaluate_pattern_judgment(code, tot_w, tot_n)

            row = {
                "pattern_code": code,
                "label": PATTERN_LABELS.get(code, code),
                "n_samples": tot_n,
                "hist_samples": h_n,
                "sqlite_samples": db_n,
                "wins": tot_w,
                "losses": losses,
                "win_rate_pct": wr_pct,
                "wilson_lower_pct": wilson_pct,
                "judgment": judgment,
                "sqlite_pnl_usdc": round(float(db_entry.get("total_pnl_usdc", 0.0) or 0.0), 2),
            }
            if tot_n > 0:
                catalog_rows.append(row)
            if code == active["pattern_code"]:
                active_stats = row

        if active_stats is None:
            active_stats = {
                "pattern_code": active["pattern_code"],
                "label": active["pattern_label"],
                "n_samples": 0,
                "hist_samples": 0,
                "sqlite_samples": 0,
                "wins": 0,
                "losses": 0,
                "win_rate_pct": 50.0,
                "wilson_lower_pct": 0.0,
                "judgment": "NEUTRAL",
                "sqlite_pnl_usdc": 0.0,
            }

        top_patterns = sorted(
            catalog_rows,
            key=lambda r: (r["wilson_lower_pct"], r["win_rate_pct"], r["n_samples"]),
            reverse=True,
        )[:5]

        judgment_now = active_stats["judgment"]
        short_label = active["pattern_label"].split("(")[0].strip()
        summary_note = (
            f"{short_label} ({active['direction_bias']}, {active['vol_regime']}) • "
            f"n={active_stats['n_samples']} (SQLite={active_stats['sqlite_samples']}) • "
            f"WR {active_stats['win_rate_pct']:.1f}% (Wilson {active_stats['wilson_lower_pct']:.1f}%) • "
            f"Juicio: {judgment_now}"
        )

        return {
            "active_pattern": active["pattern_code"],
            "pattern_label": active["pattern_label"],
            "direction_bias": active["direction_bias"],
            "vol_regime": active["vol_regime"],
            "taker_ratio": active["taker_ratio"],
            "wick_ratio": active["wick_ratio"],
            "body_ratio": active["body_ratio"],
            "vol_ratio": active["vol_ratio"],
            "n_samples": active_stats["n_samples"],
            "hist_samples": active_stats["hist_samples"],
            "sqlite_samples": active_stats["sqlite_samples"],
            "wins": active_stats["wins"],
            "losses": active_stats["losses"],
            "win_rate_pct": active_stats["win_rate_pct"],
            "wilson_lower_pct": active_stats["wilson_lower_pct"],
            "judgment": judgment_now,
            "summary_note": summary_note,
            "top_patterns": top_patterns,
        }

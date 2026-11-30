import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

QUANT_STRATEGIES_VERSION = "2.1.0"


def norm_cdf(x: float) -> float:
    """Función de distribución acumulada normal estándar Φ(x)."""
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def calc_dynamic_taker_fee_per_share(price_prob: float) -> float:
    """
    Curva dinámica de comisión Taker en mercados crypto de corta duración de Polymarket:
    alcanza su máximo cerca de 50¢ (`p * (1 - p)`). Maker = $0.00.
    """
    p = float(np.clip(float(price_prob), 0.01, 0.99))
    return round(0.05 * p * (1.0 - p), 5)


def black_scholes_binary_prob(
    spot_price: float,
    strike_price: float,
    remaining_sec: float,
    sigma_5m: float,
) -> Dict[str, Any]:
    """
    Modela el contrato binario Polymarket BTC 5m UP/DOWN como una opción digital
    europea cash-or-nothing (r = 0): P_BS(UP) = N(d2).
    """
    spot = max(1e-6, float(spot_price))
    strike = max(1e-6, float(strike_price))
    rem = float(remaining_sec)
    # Anualiza la volatilidad realizada por vela de 5 minutos (365 * 24 * 12 = 105,120 barras/año)
    sigma_ann = float(np.clip(max(1e-5, float(sigma_5m)) * math.sqrt(105120.0), 0.20, 1.80))

    if rem <= 0.0:
        p_up = 0.99 if spot >= strike else 0.01
        d2 = 4.0 if spot >= strike else -4.0
        return {
            "bs_prob_up": round(p_up, 4),
            "bs_prob_down": round(1.0 - p_up, 4),
            "d2": round(d2, 4),
            "sigma_annualized": round(sigma_ann, 4),
            "gamma_risk": False,
        }

    t_years = max(1.0, rem) / 31536000.0
    denom = sigma_ann * math.sqrt(t_years)
    d2 = (math.log(spot / strike) - 0.5 * (sigma_ann ** 2) * t_years) / max(denom, 1e-8)
    p_up = float(np.clip(norm_cdf(d2), 0.01, 0.99))
    gamma_risk = bool(rem <= 75.0 and abs(d2) < 0.35)
    return {
        "bs_prob_up": round(p_up, 4),
        "bs_prob_down": round(1.0 - p_up, 4),
        "d2": round(d2, 4),
        "sigma_annualized": round(sigma_ann, 4),
        "gamma_risk": gamma_risk,
    }


def _extract_ohlcv(candle: Any) -> Tuple[float, float, float, float, float, float]:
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


def _ema_last(series: np.ndarray, period: int) -> float:
    if len(series) == 0:
        return 0.0
    alpha = 2.0 / (float(period) + 1.0)
    ema = float(series[0])
    for val in series[1:]:
        ema = alpha * float(val) + (1.0 - alpha) * ema
    return ema


def compute_btc_microstructure_indicators(closed_klines: List[Any]) -> Dict[str, Any]:
    """
    Calcula indicadores causales de microestructura BTC-USD 5m (sin look-ahead):
    VWAP(24), ATR(14), desviación respecto a VWAP normalizada por ATR, EMA(9/21),
    RSI(7), Bollinger Z-Score(20), Z-Score de Volatilidad Realizada (régimen),
    flujo taker acumulado de 3 velas y barrido de liquidez (Stop-Hunt).
    """
    if not closed_klines:
        return {
            "vwap": 0.0,
            "atr_14": 1.0,
            "vwap_dev_atr": 0.0,
            "ema_9": 0.0,
            "ema_21": 0.0,
            "ema_spread_bps": 0.0,
            "ema_trend": "FLAT",
            "rsi_7": 50.0,
            "bb_zscore": 0.0,
            "rv_zscore": 0.0,
            "vol_regime": "NORMAL_REGIME",
            "taker_ratio": 0.5,
            "taker_flow_3bar": 0.0,
            "liquidity_sweep": "NONE",
            "sigma_5m": 0.0012,
        }

    parsed = [_extract_ohlcv(k) for k in closed_klines[-80:]]
    opens = np.array([x[0] for x in parsed], dtype=np.float64)
    highs = np.array([x[1] for x in parsed], dtype=np.float64)
    lows = np.array([x[2] for x in parsed], dtype=np.float64)
    closes = np.array([x[3] for x in parsed], dtype=np.float64)
    vols = np.maximum(np.array([x[4] for x in parsed], dtype=np.float64), 1e-6)
    taker_buy = np.array([x[5] for x in parsed], dtype=np.float64)
    n = len(closes)

    # VWAP causal de 24 barras (2h en velas de 5m)
    typical = (highs + lows + closes) / 3.0
    vwap_win = slice(max(0, n - 24), n)
    vwap = float(np.sum(typical[vwap_win] * vols[vwap_win]) / max(np.sum(vols[vwap_win]), 1e-8))

    # ATR(14) causal
    tr = np.empty(n, dtype=np.float64)
    tr[0] = max(highs[0] - lows[0], 1e-6)
    for i in range(1, n):
        tr[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
            1e-6,
        )
    atr_14 = float(np.mean(tr[-min(14, n) :]))
    vwap_dev_atr = float((closes[-1] - vwap) / max(atr_14, 1e-6))

    # EMA 9 vs EMA 21
    ema_9 = _ema_last(closes, 9)
    ema_21 = _ema_last(closes, 21)
    ema_spread_bps = float(((ema_9 - ema_21) / max(closes[-1], 1e-6)) * 10000.0)
    if ema_spread_bps >= 1.5:
        ema_trend = "UP"
    elif ema_spread_bps <= -1.5:
        ema_trend = "DOWN"
    else:
        ema_trend = "FLAT"

    # RSI(7) causal
    if n >= 2:
        diffs = np.diff(closes[-min(15, n) :])
        recent_d = diffs[-min(7, len(diffs)) :]
        gains = np.where(recent_d > 0.0, recent_d, 0.0)
        losses = np.where(recent_d < 0.0, -recent_d, 0.0)
        avg_g = float(np.mean(gains)) if len(gains) else 0.0
        avg_l = float(np.mean(losses)) if len(losses) else 0.0
        if avg_l <= 1e-12:
            rsi_7 = 100.0 if avg_g > 0.0 else 50.0
        else:
            rs = avg_g / avg_l
            rsi_7 = 100.0 - (100.0 / (1.0 + rs))
    else:
        rsi_7 = 50.0

    # Bollinger Z-Score(20)
    bb_slice = closes[-min(20, n) :]
    bb_mean = float(np.mean(bb_slice))
    bb_std = max(float(np.std(bb_slice)), atr_14 * 0.25, 1e-6)
    bb_zscore = float((closes[-1] - bb_mean) / bb_std)

    # Realized Volatility & Z-Score de régimen
    log_ret = np.zeros(n, dtype=np.float64)
    if n > 1:
        log_ret[1:] = np.log(np.maximum(closes[1:], 1e-8) / np.maximum(closes[:-1], 1e-8))
    rv_series = np.empty(n, dtype=np.float64)
    for i in range(n):
        win = log_ret[max(0, i - 5) : i + 1]
        raw_rv = float(np.std(win)) if i > 0 else abs(highs[0] - lows[0]) / max(closes[0], 1.0)
        rv_series[i] = max(0.0005, raw_rv)
    sigma_5m = float(rv_series[-1])
    base_rv = rv_series[max(0, n - 48) : max(1, n - 1)]
    rv_mean = float(np.mean(base_rv))
    rv_std = max(float(np.std(base_rv)), rv_mean * 0.15, 1e-5)
    rv_zscore = float((sigma_5m - rv_mean) / rv_std)

    if rv_zscore > 0.8:
        vol_regime = "HIGH_VOL_TREND"
    elif rv_zscore < -0.5:
        vol_regime = "LOW_VOL_RANGE"
    else:
        vol_regime = "NORMAL_REGIME"

    # Flujo agresivo de taker acumulado
    taker_ratios = np.clip(taker_buy / vols, 0.0, 1.0)
    taker_ratio = float(taker_ratios[-1])
    taker_flow_3bar = float(np.mean(taker_ratios[-min(3, n) :]) - 0.50)

    # Detector de barrido de liquidez (stop-hunt + mecha de rechazo)
    liquidity_sweep = "NONE"
    if n >= 7:
        prev_high = float(np.max(highs[-7:-1]))
        prev_low = float(np.min(lows[-7:-1]))
        last_rng = max(highs[-1] - lows[-1], 1e-8)
        up_wick = max(0.0, highs[-1] - max(opens[-1], closes[-1])) / last_rng
        lo_wick = max(0.0, min(opens[-1], closes[-1]) - lows[-1]) / last_rng
        if highs[-1] > prev_high and closes[-1] < prev_high and up_wick >= 0.40:
            liquidity_sweep = "BEAR_SWEEP"
        elif lows[-1] < prev_low and closes[-1] > prev_low and lo_wick >= 0.40:
            liquidity_sweep = "BULL_SWEEP"

    return {
        "vwap": round(vwap, 2),
        "atr_14": round(atr_14, 2),
        "vwap_dev_atr": round(vwap_dev_atr, 3),
        "ema_9": round(ema_9, 2),
        "ema_21": round(ema_21, 2),
        "ema_spread_bps": round(ema_spread_bps, 2),
        "ema_trend": ema_trend,
        "rsi_7": round(rsi_7, 2),
        "bb_zscore": round(bb_zscore, 3),
        "rv_zscore": round(rv_zscore, 3),
        "vol_regime": vol_regime,
        "taker_ratio": round(taker_ratio, 4),
        "taker_flow_3bar": round(taker_flow_3bar, 4),
        "liquidity_sweep": liquidity_sweep,
        "sigma_5m": round(sigma_5m, 6),
    }


def evaluate_multi_strategy_alpha(
    closed_klines: List[Any],
    poly_clob_prob: float,
    clob_spread: float = 0.015,
    remaining_window_sec: int = 180,
    strike_price: Optional[float] = None,
    microprice: Optional[float] = None,
    clob_ofi_15s: float = 0.0,
    weighted_obi: float = 0.0,
    rl_vol_prob: float = 0.55,
    pattern_ctx: Optional[Dict[str, Any]] = None,
    slippage_bps: float = 15.0,
) -> Dict[str, Any]:
    """
    Selector jerárquico de estrategias cuantitativas Polymarket 5m + Microestructura BTC:
    1) DISLOCATION_BS_ARB (Black-Scholes digital vs precio CLOB)
    2) LIQUIDITY_SWEEP_REVERSAL (Stop-hunt + absorción)
    3) HIGH_VOL_MOMENTUM (Continuación de tendencia con flujo alineado)
    4) LOW_VOL_MEAN_REVERSION (Reversión a VWAP/Bollinger en rango calmo; nunca contra flujo extremo)
    5) NO_TRADE_CHOP (Abstención disciplinada sin edge neto post-costos)
    """
    micro = compute_btc_microstructure_indicators(closed_klines)
    parsed = [_extract_ohlcv(k) for k in closed_klines] if closed_klines else []
    spot = float(parsed[-1][3]) if parsed else 90000.0
    explicit_strike = strike_price is not None and float(strike_price) > 0.0
    if explicit_strike:
        eff_strike = float(strike_price)
    elif len(parsed) >= 2:
        eff_strike = float(parsed[-1][0])
    else:
        eff_strike = spot

    p_mkt_up = float(np.clip(float(poly_clob_prob), 0.02, 0.98))
    bs = black_scholes_binary_prob(spot, eff_strike, float(remaining_window_sec), micro["sigma_5m"])

    ofi_val = float(np.clip(float(clob_ofi_15s or 0.0), -1.0, 1.0))
    w_obi_val = float(np.clip(float(weighted_obi or 0.0), -1.0, 1.0))
    micro_drift = float(microprice - p_mkt_up) if microprice is not None else 0.0

    taker_r = micro["taker_ratio"]
    flow3 = micro["taker_flow_3bar"]
    vwap_dev = micro["vwap_dev_atr"]
    rsi_7 = micro["rsi_7"]
    ema_trend = micro["ema_trend"]
    vol_regime = micro["vol_regime"]
    sweep = micro["liquidity_sweep"]
    pat_code = str((pattern_ctx or {}).get("active_pattern", "")).upper()

    bs_diff = bs["bs_prob_up"] - p_mkt_up
    active_strategy = "NO_TRADE_CHOP"
    signal_direction = "NEUTRAL"
    conviction_score = 0.0

    # 1. Arbitraje de dislocación Black-Scholes Digital
    if abs(bs_diff) >= 0.035 and not bs["gamma_risk"]:
        bs_dir = "UP" if bs_diff > 0.0 else "DOWN"
        flow_conflict = (bs_dir == "UP" and flow3 <= -0.10 and ofi_val <= -0.25) or (
            bs_dir == "DOWN" and flow3 >= 0.10 and ofi_val >= 0.25
        )
        if not flow_conflict:
            active_strategy = "DISLOCATION_BS_ARB"
            signal_direction = bs_dir
            conviction_score = min(1.0, abs(bs_diff) / 0.12)

    # 2. Barrido de Liquidez (Stop-Hunt + Absorción)
    if active_strategy == "NO_TRADE_CHOP":
        if sweep == "BULL_SWEEP" and taker_r >= 0.44:
            active_strategy = "LIQUIDITY_SWEEP_REVERSAL"
            signal_direction = "UP"
            conviction_score = 0.72
        elif sweep == "BEAR_SWEEP" and taker_r <= 0.56:
            active_strategy = "LIQUIDITY_SWEEP_REVERSAL"
            signal_direction = "DOWN"
            conviction_score = 0.72

    # 3. Momentum en Alta Volatilidad / Flujo Direccional Fuerte
    if active_strategy == "NO_TRADE_CHOP":
        is_mom_regime = (
            vol_regime == "HIGH_VOL_TREND"
            or abs(flow3) >= 0.08
            or pat_code in ("VOLATILITY_SQUEEZE_BREAKOUT", "MOMENTUM_CONTINUATION")
        )
        if is_mom_regime:
            up_aligned = (ema_trend == "UP" or vwap_dev > 0.15) and (flow3 >= 0.03 or taker_r >= 0.54 or ofi_val >= 0.15)
            down_aligned = (ema_trend == "DOWN" or vwap_dev < -0.15) and (flow3 <= -0.03 or taker_r <= 0.46 or ofi_val <= -0.15)
            if up_aligned and not down_aligned:
                active_strategy = "HIGH_VOL_MOMENTUM"
                signal_direction = "UP"
                conviction_score = min(1.0, 0.50 + abs(flow3) * 2.2 + max(0.0, float(rl_vol_prob) - 0.50))
            elif down_aligned and not up_aligned:
                active_strategy = "HIGH_VOL_MOMENTUM"
                signal_direction = "DOWN"
                conviction_score = min(1.0, 0.50 + abs(flow3) * 2.2 + max(0.0, float(rl_vol_prob) - 0.50))

    # 4. Reversión a la Media VWAP en Rango (NUNCA contra flujo taker extremo)
    if active_strategy == "NO_TRADE_CHOP" and abs(flow3) < 0.12 and (0.35 < taker_r < 0.65):
        if vol_regime in ("LOW_VOL_RANGE", "NORMAL_REGIME"):
            if vwap_dev >= 1.65 and rsi_7 >= 72.0:
                active_strategy = "LOW_VOL_MEAN_REVERSION"
                signal_direction = "DOWN"
                conviction_score = min(0.95, 0.45 + (vwap_dev - 1.5) * 0.25)
            elif vwap_dev <= -1.65 and rsi_7 <= 28.0:
                active_strategy = "LOW_VOL_MEAN_REVERSION"
                signal_direction = "UP"
                conviction_score = min(0.95, 0.45 + (abs(vwap_dev) - 1.5) * 0.25)

    # Estimación combinada de probabilidad justa UP
    bs_weight = 0.45 if explicit_strike else 0.25
    dir_sign = 1.0 if signal_direction == "UP" else (-1.0 if signal_direction == "DOWN" else 0.0)
    micro_shift = (
        dir_sign * max(0.02, conviction_score * 0.085)
        + micro_drift * 0.55
        + ofi_val * 0.014
        + w_obi_val * 0.010
    )
    micro_fair_up = float(np.clip(p_mkt_up + micro_shift, 0.03, 0.97))
    blended_prob_up = float(np.clip(bs_weight * bs["bs_prob_up"] + (1.0 - bs_weight) * micro_fair_up, 0.03, 0.97))

    # Evaluación de Edge neto post-costos (Maker vs Taker)
    entry_prob = p_mkt_up if signal_direction != "DOWN" else (1.0 - p_mkt_up)
    slip_prob = float(slippage_bps) / 10000.0
    raw_edge = abs(blended_prob_up - p_mkt_up)
    maker_edge = raw_edge - slip_prob
    taker_fee_ps = calc_dynamic_taker_fee_per_share(entry_prob)
    taker_edge = maker_edge - (max(0.0, float(clob_spread)) * 0.5) - taker_fee_ps

    if signal_direction == "NEUTRAL" or maker_edge < 0.012:
        recommended_exec_mode = "NO_TRADE"
    elif taker_edge >= 0.025 and float(clob_spread) <= 0.015:
        recommended_exec_mode = "TAKER_DISLOCATION"
    else:
        recommended_exec_mode = "MAKER_LIMIT"

    summary_note = (
        f"{active_strategy} ({signal_direction}) | BS={bs['bs_prob_up']*100:.1f}% vs CLOB={p_mkt_up*100:.1f}% | "
        f"MakerEdge={maker_edge*100:+.2f}% | VWAP={vwap_dev:+.2f}ATR | RSI7={rsi_7:.1f} | {vol_regime}"
    )

    return {
        "quant_strategy_version": QUANT_STRATEGIES_VERSION,
        "active_strategy": active_strategy,
        "signal_direction": signal_direction,
        "bs_fair_prob_up": bs["bs_prob_up"],
        "bs_prob_up": bs["bs_prob_up"],
        "bs_d2": bs["d2"],
        "gamma_risk": bs["gamma_risk"],
        "blended_prob_up": round(blended_prob_up, 4),
        "maker_edge_pct": round(maker_edge * 100.0, 2),
        "taker_edge_pct": round(taker_edge * 100.0, 2),
        "fee_adjusted_edge_pct": round((taker_edge if recommended_exec_mode == "TAKER_DISLOCATION" else maker_edge) * 100.0, 2),
        "recommended_exec_mode": recommended_exec_mode,
        "vol_regime": vol_regime,
        "rv_zscore": micro["rv_zscore"],
        "vwap": micro["vwap"],
        "vwap_dev_atr": vwap_dev,
        "atr_14": micro["atr_14"],
        "rsi_7": rsi_7,
        "bb_zscore": micro["bb_zscore"],
        "ema_trend": ema_trend,
        "liquidity_sweep": sweep,
        "conviction_score": round(conviction_score, 3),
        "summary_note": summary_note,
    }

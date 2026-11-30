import math
from typing import Any, Dict, List, Optional
import numpy as np

STRATEGY_VERSION = "2.0.0"

SHORT_POLICY_JUSTIFICATION = (
    "En Polymarket CLOB (contratos binarios UP/DOWN a 5 minutos) no existen ventas en corto con margen "
    "(allow_short_selling=false, allow_leverage=false). La exposición bajista simétrica (SHORT sintético) "
    "se ejecuta comprando shares del contrato complementario DOWN (precio = 1 - p_UP), lo cual produce "
    "un perfil de retorno bajista idéntico con pérdida estrictamente acotada al colateral invertido y "
    "cero riesgo de liquidación por margen."
)


def calc_polymarket_fee_usd(
    shares: float,
    price_prob: float,
    is_maker: bool = False,
    fee_rate_override: Optional[float] = None,
) -> float:
    """
    Calcula la comisión en USD para Polymarket CLOB:
    - Maker (orden límite pasiva): $0.00.
    - Taker (cruce inmediato): shares * 0.05 * p * (1 - p) (o tasa fija si fee_rate_override >= 0).
    """
    sh = max(0.0, float(shares))
    p = float(np.clip(float(price_prob), 0.001, 0.999))
    if fee_rate_override is not None:
        return round(sh * p * max(0.0, float(fee_rate_override)), 4)
    if is_maker:
        return 0.0
    return round(sh * 0.05 * p * (1.0 - p), 4)


def compute_quarter_kelly_size(
    bankroll_usd: float,
    win_prob: float,
    entry_prob: float,
    max_frac: float = 0.08,
    min_frac: float = 0.015,
    kelly_mult: float = 0.25,
) -> Dict[str, float]:
    """
    Calcula el tamaño de posición mediante Kelly Fraccional (estrictamente <= 0.50; por defecto 1/4 Kelly)
    sobre la banca disponible, acotado al riesgo máximo permitido.
    """
    bankroll = max(0.0, float(bankroll_usd))
    p_win = float(np.clip(float(win_prob), 0.01, 0.99))
    p_entry = float(np.clip(float(entry_prob), 0.05, 0.95))
    safe_mult = float(np.clip(float(kelly_mult), 0.05, 0.50))

    b_odds = max(0.25, (1.0 - p_entry) / p_entry)
    q_lose = 1.0 - p_win
    kelly_full = max(0.0, (p_win * b_odds - q_lose) / b_odds)
    if kelly_full <= 0.0:
        return {
            "kelly_full_frac": 0.0,
            "kelly_fractional": 0.0,
            "kelly_multiplier": safe_mult,
            "stake_usd": 0.0,
            "b_odds": round(b_odds, 4),
        }

    frac = float(np.clip(kelly_full * safe_mult, min_frac, max_frac))
    stake_usd = round(bankroll * frac, 2)
    return {
        "kelly_full_frac": round(kelly_full, 4),
        "kelly_fractional": round(frac, 4),
        "kelly_multiplier": safe_mult,
        "stake_usd": stake_usd,
        "b_odds": round(b_odds, 4),
    }


def calc_polymarket_dynamic_fee_per_share(price_prob: float, is_maker: bool = False) -> float:
    """Comisión dinámica por share en Polymarket 5m (Maker = $0.00; Taker p*(1-p))."""
    if is_maker:
        return 0.0
    p = float(np.clip(float(price_prob), 0.01, 0.99))
    return round(0.05 * p * (1.0 - p), 5)


def evaluate_entry_rules(
    model_prob_up: float,
    market_prob_up: float,
    clob_spread: float,
    remaining_window_sec: int,
    min_edge: float = 0.012,
    max_spread: float = 0.020,
    min_entry_prob: float = 0.15,
    max_entry_prob: float = 0.75,
    last_minute_lockout_sec: int = 60,
    pattern_judgment: str = "NEUTRAL",
    is_maker: bool = True,
) -> Dict[str, Any]:
    """
    Reglas objetivas de entrada compartidas entre backtest y ejecución en vivo.
    Soporta dirección LONG (BUY UP) y SHORT sintético sin margen (BUY DOWN).
    """
    p_mod = float(np.clip(model_prob_up, 0.02, 0.98))
    p_mkt = float(np.clip(market_prob_up, 0.02, 0.98))
    spread = max(0.0, float(clob_spread))

    signed_edge = p_mod - p_mkt
    direction = "UP" if signed_edge >= 0.0 else "DOWN"
    exposure_mode = "LONG_UP" if direction == "UP" else "SHORT_DOWN_SYNTHETIC"
    entry_prob = p_mkt if direction == "UP" else (1.0 - p_mkt)
    net_edge = abs(signed_edge) - (spread * 0.5)
    fee_per_share = calc_polymarket_dynamic_fee_per_share(entry_prob, is_maker=is_maker)
    taker_fee_ps = calc_polymarket_dynamic_fee_per_share(entry_prob, is_maker=False)
    fee_adjusted_edge = abs(signed_edge) - (0.0 if is_maker else (spread * 0.5 + fee_per_share))

    reasons: List[str] = []
    if int(remaining_window_sec) < int(last_minute_lockout_sec):
        reasons.append("LAST_MINUTE_LOCKOUT")
    if spread > max_spread:
        reasons.append("SPREAD_TOO_WIDE")
    if entry_prob < min_entry_prob or entry_prob > max_entry_prob:
        reasons.append("ODDS_OUT_OF_BOUNDS")
    if net_edge < min_edge:
        reasons.append("INSUFFICIENT_NET_EDGE")
    if str(pattern_judgment).upper() == "TRAP_AVOID":
        reasons.append("PATTERN_TRAP_AVOID")

    if len(reasons) > 0:
        rec_mode = "NO_TRADE"
    elif (abs(signed_edge) - spread * 0.5 - taker_fee_ps) >= 0.025 and spread <= 0.015:
        rec_mode = "TAKER_IMMEDIATE"
    else:
        rec_mode = "MAKER_LIMIT"

    return {
        "allow_entry": len(reasons) == 0,
        "direction": direction,
        "exposure_mode": exposure_mode,
        "entry_prob": round(entry_prob, 4),
        "signed_edge": round(signed_edge, 4),
        "net_edge": round(net_edge, 4),
        "fee_per_share": round(fee_per_share, 5),
        "fee_adjusted_edge": round(fee_adjusted_edge, 4),
        "recommended_order_mode": rec_mode,
        "veto_reasons": reasons,
        "strategy_version": STRATEGY_VERSION,
    }


def build_bracket_order_plan(
    direction: str,
    entry_prob: float,
    stake_usd: float,
    stop_loss_pct: float = 12.0,
    take_profit_pct: float = 12.0,
    max_hold_sec: int = 240,
    is_maker: bool = False,
    slippage_bps: float = 15.0,
    fee_rate_override: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Construye un plan de orden Bracket / OCO ANTES de la ejecución:
    fija explícitamente entrada, dirección (LONG UP / SHORT sintético DOWN), tamaño,
    Stop-Loss, Take-Profit, tiempo máximo y condición de invalidación.
    """
    clean_dir = "DOWN" if str(direction or "UP").strip().upper() == "DOWN" else "UP"
    exposure_mode = "LONG_UP" if clean_dir == "UP" else "SHORT_DOWN_SYNTHETIC"
    p_entry = round(float(np.clip(float(entry_prob), 0.02, 0.98)), 4)
    size_usd = round(max(0.0, float(stake_usd)), 2)
    sl_pct = abs(float(stop_loss_pct))
    tp_pct = abs(float(take_profit_pct))

    sl_prob = round(max(0.01, p_entry * (1.0 - sl_pct / 100.0)), 4)
    tp_prob = round(min(0.99, p_entry * (1.0 + tp_pct / 100.0)), 4)

    est_shares = round(size_usd / max(0.01, p_entry), 2) if size_usd > 0 else 0.0
    est_entry_fee = calc_polymarket_fee_usd(
        est_shares, p_entry, is_maker=is_maker, fee_rate_override=fee_rate_override
    )
    est_slippage_usd = round(size_usd * (float(slippage_bps) / 10000.0), 4)

    risk_usd = round(size_usd * (sl_pct / 100.0) + est_entry_fee + est_slippage_usd, 2)
    reward_usd = round(max(0.0, size_usd * (tp_pct / 100.0) - est_entry_fee - est_slippage_usd), 2)
    rr_ratio = round(reward_usd / max(0.01, risk_usd), 2)

    invalidation_rule = (
        f"Invalidar si el pronóstico de Laya revierte contra {clean_dir} por >0.5% "
        f"o si el tiempo abierto supera {int(max_hold_sec)}s sin alcanzar TP."
    )

    return {
        "strategy_version": STRATEGY_VERSION,
        "order_type": "BRACKET_OCO",
        "direction": clean_dir,
        "exposure_mode": exposure_mode,
        "entry_prob": p_entry,
        "size_usdc": size_usd,
        "planned_shares": est_shares,
        "sl_pct": round(sl_pct, 2),
        "tp_pct": round(tp_pct, 2),
        "sl_prob": sl_prob,
        "tp_prob": tp_prob,
        "max_hold_sec": int(max_hold_sec),
        "est_entry_fee_usd": est_entry_fee,
        "est_slippage_usd": est_slippage_usd,
        "risk_usd": risk_usd,
        "reward_usd": reward_usd,
        "rr_ratio": rr_ratio,
        "invalidation_rule": invalidation_rule,
        "short_policy_note": SHORT_POLICY_JUSTIFICATION if clean_dir == "DOWN" else "Exposición direccional LONG UP (sin apalancamiento).",
    }


def evaluate_bracket_exit(
    entry_prob: float,
    current_mark_prob: float,
    elapsed_sec: float,
    model_adverse: bool = False,
    stop_loss_pct: float = 12.0,
    take_profit_pct: float = 12.0,
    max_hold_sec: int = 240,
) -> Dict[str, Any]:
    """
    Evalúa de forma unificada (Backtest == Vivo) las 4 reglas de salida de la orden Bracket/OCO:
    1. STOP_LOSS
    2. TAKE_PROFIT
    3. MAX_HOLD_TIME (tiempo máximo)
    4. INVALIDATION (reversión de señal del modelo)
    """
    p_in = max(0.01, float(entry_prob))
    p_now = float(np.clip(float(current_mark_prob), 0.01, 0.99))
    roi_pct = round(((p_now - p_in) / p_in) * 100.0, 2)

    if roi_pct <= -abs(float(stop_loss_pct)):
        return {"should_exit": True, "exit_reason": "STOP_LOSS", "roi_pct": roi_pct}
    if roi_pct >= abs(float(take_profit_pct)):
        return {"should_exit": True, "exit_reason": "TAKE_PROFIT", "roi_pct": roi_pct}
    if max_hold_sec > 0 and float(elapsed_sec) >= float(max_hold_sec):
        return {"should_exit": True, "exit_reason": "MAX_HOLD_TIME", "roi_pct": roi_pct}
    if bool(model_adverse):
        return {"should_exit": True, "exit_reason": "INVALIDATION", "roi_pct": roi_pct}
    return {"should_exit": False, "exit_reason": "HOLD", "roi_pct": roi_pct}


def evaluate_breakeven_trailing_exit(
    entry_prob: float,
    current_mark_prob: float,
    peak_roi_pct: float,
    elapsed_sec: float,
    remaining_window_sec: int = 180,
    bs_fair_prob: float = 0.50,
    stop_loss_pct: float = 10.0,
    take_profit_pct: float = 12.0,
    max_hold_sec: int = 240,
    breakeven_trigger_pct: float = 8.0,
    breakeven_floor_pct: float = 1.0,
    trailing_trigger_pct: float = 14.0,
    trailing_keep_ratio: float = 0.70,
) -> Dict[str, Any]:
    """
    Evalúa salida asimétrica avanzada para opciones binarias 5m:
    1) STOP_LOSS determinista
    2) HOLD_TO_EXPIRY inteligente si falta <=65s y BS >= 84% (evita comisión Taker al cobrar $1.00)
    3) TRAILING_PROFIT_LOCK si el pico superó `trailing_trigger_pct`
    4) BREAKEVEN_LOCK si llegó a +8% y retrocede hacia <= +1%
    5) TAKE_PROFIT / MAX_HOLD_TIME
    """
    p_in = max(0.01, float(entry_prob))
    p_now = float(np.clip(float(current_mark_prob), 0.01, 0.99))
    roi_pct = round(((p_now - p_in) / p_in) * 100.0, 2)
    peak_roi = max(float(peak_roi_pct), roi_pct)

    if roi_pct <= -abs(float(stop_loss_pct)):
        return {"should_exit": True, "exit_reason": "STOP_LOSS", "roi_pct": roi_pct}

    # Si falta <= 65s, la probabilidad justa Black-Scholes es >= 84% y vamos ganando >= +6%, retener a expiración ($1.00 sin fee)
    if int(remaining_window_sec) <= 65 and float(bs_fair_prob) >= 0.84 and roi_pct >= 6.0:
        return {"should_exit": False, "exit_reason": "HOLD_TO_EXPIRY", "roi_pct": roi_pct}

    if peak_roi >= float(trailing_trigger_pct) and roi_pct <= (peak_roi * float(trailing_keep_ratio)):
        return {"should_exit": True, "exit_reason": "TRAILING_PROFIT_LOCK", "roi_pct": roi_pct}

    if peak_roi >= float(breakeven_trigger_pct) and roi_pct <= float(breakeven_floor_pct):
        return {"should_exit": True, "exit_reason": "BREAKEVEN_LOCK", "roi_pct": roi_pct}

    if roi_pct >= abs(float(take_profit_pct)):
        return {"should_exit": True, "exit_reason": "TAKE_PROFIT", "roi_pct": roi_pct}

    if max_hold_sec > 0 and float(elapsed_sec) >= float(max_hold_sec):
        return {"should_exit": True, "exit_reason": "MAX_HOLD_TIME", "roi_pct": roi_pct}

    return {"should_exit": False, "exit_reason": "HOLD", "roi_pct": roi_pct}


def compute_financial_metrics(
    trades_pnl: List[float],
    equity_curve: List[float],
    initial_capital: float,
    total_fees_usd: float = 0.0,
    total_slippage_usd: float = 0.0,
) -> Dict[str, Any]:
    """
    Calcula el conjunto completo de métricas financieras después de costos:
    Win Rate, Expectativa por trade (USD), Profit Factor, Payoff Ratio, Sharpe, Sortino, Calmar y Max Drawdown.
    """
    pnls = [float(x) for x in (trades_pnl or [])]
    n_trades = len(pnls)
    wins_list = [p for p in pnls if p > 0.0]
    losses_list = [p for p in pnls if p <= 0.0]

    wins = len(wins_list)
    losses = len(losses_list)
    win_rate_pct = round((wins / n_trades) * 100.0, 2) if n_trades > 0 else 0.0
    gross_profit = float(sum(wins_list))
    gross_loss = float(abs(sum(losses_list)))
    net_pnl = round(float(sum(pnls)), 2)
    net_roi_pct = round((net_pnl / max(1.0, float(initial_capital))) * 100.0, 2)

    avg_win = round(gross_profit / wins, 2) if wins > 0 else 0.0
    avg_loss = round(gross_loss / losses, 2) if losses > 0 else 0.0
    payoff_ratio = round(avg_win / max(0.01, avg_loss), 2) if avg_loss > 0 else round(avg_win, 2)
    expectancy_usd = round(net_pnl / n_trades, 3) if n_trades > 0 else 0.0
    profit_factor = (
        round(gross_profit / max(0.01, gross_loss), 2)
        if gross_loss > 0
        else (round(gross_profit, 2) if gross_profit > 0 else 0.0)
    )

    eq = [float(x) for x in (equity_curve or [initial_capital])]
    peak = float(initial_capital)
    max_dd_pct = 0.0
    for val in eq:
        if val > peak:
            peak = val
        dd = ((peak - val) / max(1.0, peak)) * 100.0
        if dd > max_dd_pct:
            max_dd_pct = dd

    if n_trades >= 2:
        rets = np.array([p / max(1.0, float(initial_capital)) for p in pnls], dtype=np.float64)
        mean_r = float(np.mean(rets))
        std_r = float(np.std(rets))
        sharpe = float((mean_r / (std_r + 1e-8)) * math.sqrt(n_trades))
        downside = rets[rets < 0.0]
        down_std = float(np.std(downside)) if len(downside) > 0 else 0.0
        sortino = float((mean_r / (down_std + 1e-8)) * math.sqrt(n_trades)) if down_std > 0 else sharpe
    else:
        sharpe = 0.0
        sortino = 0.0

    calmar = round(net_roi_pct / max(0.1, max_dd_pct), 2) if max_dd_pct > 0 else round(net_roi_pct, 2)

    return {
        "total_trades": n_trades,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": win_rate_pct,
        "expectancy_usd": expectancy_usd,
        "avg_win_usd": avg_win,
        "avg_loss_usd": avg_loss,
        "payoff_ratio": payoff_ratio,
        "profit_factor": profit_factor,
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "calmar_ratio": calmar,
        "max_drawdown_pct": round(max_dd_pct, 2),
        "total_fees_usd": round(float(total_fees_usd), 4),
        "total_slippage_usd": round(float(total_slippage_usd), 4),
        "net_pnl_usd": net_pnl,
        "net_roi_pct": net_roi_pct,
    }

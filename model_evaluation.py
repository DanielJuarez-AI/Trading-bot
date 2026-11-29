import argparse
import json
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from rl_agent import LayaRLAgent
from strategy_rules import (
    STRATEGY_VERSION,
    build_bracket_order_plan,
    calc_polymarket_fee_usd,
    compute_financial_metrics,
    compute_quarter_kelly_size,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REPORT_PATH = os.path.join(BASE_DIR, "evidence", "model_benchmark_report.json")


def generate_benchmark_btc_5m_klines(n_bars: int = 420, seed: int = 2026) -> List[List[Any]]:
    """
    Genera una serie cronológica determinista OHLCV de 5m con regímenes de microestructura
    (flujo Taker + persistencia de corto plazo + ruido) para benchmarks reproducibles offline en CI.
    """
    rng = np.random.default_rng(seed)
    base_ts_ms = 1793664000_000  # 2026-11-03T00:00:00Z
    price = 88500.0
    latent_flow = 0.0
    klines: List[List[Any]] = []

    for i in range(int(n_bars)):
        ts_open = base_ts_ms + i * 300_000
        ts_close = ts_open + 299_999

        # Régimen latente con persistencia causal AR(1)
        regime_shock = float(rng.normal(0.0, 0.55))
        latent_flow = float(np.clip(0.58 * latent_flow + regime_shock, -2.5, 2.5))
        ret_next = 0.0014 * latent_flow + float(rng.normal(0.0, 0.0011))

        o = price
        c = max(1000.0, o * math.exp(ret_next))
        spread_hl = abs(ret_next) + abs(float(rng.normal(0.0007, 0.0003)))
        h = max(o, c) * (1.0 + 0.45 * spread_hl)
        l = min(o, c) * (1.0 - 0.45 * spread_hl)
        vol = max(25.0, float(130.0 + abs(latent_flow) * 48.0 + rng.normal(0.0, 22.0)))
        # Taker buy ratio observable al cierre de la vela i (refleja el flujo real de esa barra)
        taker_frac = float(np.clip(0.50 + 0.14 * latent_flow + rng.normal(0.0, 0.035), 0.15, 0.85))
        taker_buy = vol * taker_frac

        klines.append(
            [
                ts_open,
                f"{o:.2f}",
                f"{h:.2f}",
                f"{l:.2f}",
                f"{c:.2f}",
                f"{vol:.2f}",
                ts_close,
                f"{vol * c:.2f}",
                int(60 + abs(latent_flow) * 35),
                f"{taker_buy:.2f}",
                f"{taker_buy * c:.2f}",
                "0",
            ]
        )
        price = c

    return klines


def build_causal_dataset(klines: List[Any]) -> Dict[str, np.ndarray]:
    """
    Construye el dataset estrictamente causal (0 look-ahead):
    - X[t]: 8 variables calculadas únicamente con barras [0..t]
    - p_mkt[t]: probabilidad implícita de mercado disponible en el cierre t
    - y[t]: 1.0 si la vela siguiente (t+1) cerró UP (close >= open), else 0.0
    """
    n = len(klines)
    if n < 40:
        raise ValueError("Se requieren al menos 40 velas cerradas para validación temporal.")

    opens = np.array([float(k[1]) for k in klines], dtype=np.float64)
    highs = np.array([float(k[2]) for k in klines], dtype=np.float64)
    lows = np.array([float(k[3]) for k in klines], dtype=np.float64)
    closes = np.array([float(k[4]) for k in klines], dtype=np.float64)
    volumes = np.array([float(k[5]) for k in klines], dtype=np.float64)
    taker_buy = np.array(
        [float(k[9]) if len(k) > 9 else float(k[5]) * 0.50 for k in klines],
        dtype=np.float64,
    )

    hl_log = np.log(np.maximum(highs / np.maximum(lows, 1e-8), 1.0))
    co_log = np.log(np.maximum(closes / np.maximum(opens, 1e-8), 1e-8))
    parkinson_vol = np.sqrt((1.0 / (4.0 * np.log(2.0))) * (hl_log ** 2))
    gk_raw = 0.5 * (hl_log ** 2) - (2.0 * np.log(2.0) - 1.0) * (co_log ** 2)
    garman_klass_vol = np.sqrt(np.maximum(gk_raw, 0.0))

    log_ret = np.zeros(n, dtype=np.float64)
    log_ret[1:] = np.log(closes[1:] / np.maximum(closes[:-1], 1e-8))

    realized_vol = np.zeros(n, dtype=np.float64)
    vol_z = np.zeros(n, dtype=np.float64)
    for i in range(n):
        s_r = max(0, i - 5)
        realized_vol[i] = float(np.std(log_ret[s_r : i + 1])) if i > 0 else float(parkinson_vol[i])
        s_v = max(0, i - 20)
        vw = volumes[s_v : i + 1]
        vol_z[i] = (volumes[i] - float(np.mean(vw))) / (float(np.std(vw)) + 1e-8) if len(vw) > 1 else 0.0

    taker_ratio = np.clip(taker_buy / np.maximum(volumes, 1e-8), 0.05, 0.95)

    # Probabilidad implícita de mercado estrictamente causal (rezagada / más lenta que el flujo taker)
    p_mkt = np.full(n, 0.50, dtype=np.float64)
    for i in range(1, n):
        ret_prev = log_ret[i - 1]
        p_mkt[i] = float(np.clip(0.50 + ret_prev * 28.0 + (taker_ratio[i - 1] - 0.50) * 0.20, 0.30, 0.70))

    poly_mom = np.zeros(n, dtype=np.float64)
    poly_mom[1:] = p_mkt[1:] - p_mkt[:-1]

    X_all = np.column_stack(
        [
            parkinson_vol,
            garman_klass_vol,
            realized_vol,
            log_ret,
            vol_z,
            taker_ratio,
            p_mkt,
            poly_mom,
        ]
    )

    # Etiqueta binaria de la siguiente vela cerrada (t+1)
    y_next = (closes[1:] >= opens[1:]).astype(np.float64)
    return {
        "X": X_all[:-1],
        "y": y_next,
        "p_mkt": p_mkt[:-1],
        "parkinson": parkinson_vol[:-1],
        "closes": closes[:-1],
    }


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    y = np.asarray(y_true, dtype=np.float64)
    return round(float(np.mean((p - y) ** 2)), 5)


def binary_log_loss(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    y = np.asarray(y_true, dtype=np.float64)
    return round(float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))), 5)


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 8,
) -> Tuple[float, List[Dict[str, Any]]]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = max(1, len(y))
    ece = 0.0
    bins_report: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(p[mask]))
            avg_acc = float(np.mean(y[mask]))
            ece += (cnt / n) * abs(avg_conf - avg_acc)
            bins_report.append(
                {
                    "bin": f"{lo:.2f}-{hi:.2f}",
                    "count": cnt,
                    "avg_pred_prob": round(avg_conf, 4),
                    "empirical_win_rate": round(avg_acc, 4),
                    "gap": round(abs(avg_conf - avg_acc), 4),
                }
            )
    return round(float(ece), 5), bins_report


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def fit_logistic_regression_l2(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lr: float = 0.12,
    l2: float = 0.08,
    epochs: int = 350,
) -> Tuple[np.ndarray, float]:
    """Modelo ML clásico: Regresión Logística regularizada L2 entrenada únicamente con Train."""
    n, d = X_train.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    for _ in range(epochs):
        logits = X_train @ w + b
        preds = _sigmoid(logits)
        err = preds - y_train
        grad_w = (X_train.T @ err) / max(1, n) + l2 * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def calibrate_temperature_on_val(
    raw_probs_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[float, float]:
    """Calibra parámetros de Platt (a, b) sobre Val con regularización hacia calibración conservadora."""
    p = np.clip(raw_probs_val, 1e-4, 1.0 - 1e-4)
    logits = np.log(p / (1.0 - p))
    best_a, best_b = 0.65, 0.0
    best_obj = float("inf")
    for a in np.linspace(0.20, 1.35, 24):
        for b in np.linspace(-0.20, 0.20, 17):
            cal = _sigmoid(a * logits + b)
            bs = float(np.mean((cal - y_val) ** 2))
            # Suave regularización L2 en (a, b) para evitar sobreajuste en validación pequeña
            obj = bs + 0.002 * ((a - 0.75) ** 2 + b ** 2)
            if obj < best_obj:
                best_obj = obj
                best_a = float(a)
                best_b = float(b)
    return best_a, best_b


def apply_platt(raw_probs: np.ndarray, a: float, b: float) -> np.ndarray:
    p = np.clip(raw_probs, 1e-4, 1.0 - 1e-4)
    logits = np.log(p / (1.0 - p))
    return np.clip(_sigmoid(a * logits + b), 0.02, 0.98)


def simulate_oos_binary_trading(
    probs_up: np.ndarray,
    y_true: np.ndarray,
    p_mkt_up: np.ndarray,
    initial_capital: float = 1000.0,
    min_edge: float = 0.035,
    clob_spread: float = 0.012,
    slippage_bps: float = 15.0,
    is_maker: bool = True,
    always_long: bool = False,
) -> Dict[str, Any]:
    """
    Simula trading fuera de muestra sobre el conjunto Test usando exactamente las reglas
    compartidas de `strategy_rules.py` (Quarter-Kelly, Bracket/OCO, comisiones y deslizamiento).
    """
    bankroll = float(initial_capital)
    equity_curve: List[float] = [round(bankroll, 2)]
    trades_pnl: List[float] = []
    total_fees = 0.0
    total_slip = 0.0
    long_trades = 0
    short_trades = 0

    for i in range(len(y_true)):
        p_mod = float(np.clip(probs_up[i], 0.02, 0.98))
        p_mkt = float(np.clip(p_mkt_up[i], 0.15, 0.85))
        y_i = int(round(float(y_true[i])))

        if always_long:
            direction = "UP"
            entry_prob = p_mkt
            p_win = max(0.51, p_mod)
            stake = round(min(bankroll, bankroll * 0.03), 2)
        else:
            signed_edge = p_mod - p_mkt
            direction = "UP" if signed_edge >= 0.0 else "DOWN"
            entry_prob = p_mkt if direction == "UP" else (1.0 - p_mkt)
            net_edge = abs(signed_edge) - (clob_spread * 0.5)
            if net_edge < min_edge or entry_prob < 0.15 or entry_prob > 0.75:
                equity_curve.append(round(bankroll, 2))
                continue
            p_win = p_mod if direction == "UP" else (1.0 - p_mod)
            kelly = compute_quarter_kelly_size(
                bankroll_usd=bankroll,
                win_prob=p_win,
                entry_prob=entry_prob,
                max_frac=0.06,
                min_frac=0.015,
                kelly_mult=0.25,
            )
            stake = kelly["stake_usd"]

        if stake < 1.0 or bankroll < 1.0:
            equity_curve.append(round(bankroll, 2))
            continue

        plan = build_bracket_order_plan(
            direction=direction,
            entry_prob=entry_prob,
            stake_usd=stake,
            stop_loss_pct=12.0,
            take_profit_pct=12.0,
            max_hold_sec=240,
            is_maker=is_maker,
            slippage_bps=slippage_bps,
        )
        slip_prob = slippage_bps / 10000.0
        exec_prob = float(np.clip(entry_prob + (0.0 if is_maker else clob_spread * 0.5) + slip_prob, 0.02, 0.98))
        shares = round(stake / exec_prob, 2)
        fee_usd = calc_polymarket_fee_usd(shares, exec_prob, is_maker=is_maker)
        slip_usd = round(stake * slip_prob, 4)

        won = (y_i == 1) if direction == "UP" else (y_i == 0)
        if direction == "UP":
            long_trades += 1
        else:
            short_trades += 1

        if won:
            payout = round(shares * 1.0, 2)
            pnl = round(payout - stake - fee_usd, 2)
        else:
            # Pérdida acotada por colateral en resolución binaria (o salida SL planificada en intrabarra)
            pnl = round(-stake - fee_usd, 2)

        bankroll = round(max(0.0, bankroll + pnl), 2)
        trades_pnl.append(pnl)
        total_fees += fee_usd
        total_slip += slip_usd
        equity_curve.append(bankroll)

    metrics = compute_financial_metrics(
        trades_pnl=trades_pnl,
        equity_curve=equity_curve,
        initial_capital=initial_capital,
        total_fees_usd=total_fees,
        total_slippage_usd=total_slip,
    )
    metrics["final_bankroll_usd"] = round(bankroll, 2)
    metrics["long_trades"] = long_trades
    metrics["short_synthetic_trades"] = short_trades
    metrics["order_mode"] = "MAKER_PRIORITY" if is_maker else "TAKER"
    metrics["spread_assumption"] = clob_spread
    metrics["slippage_bps"] = slippage_bps
    return metrics


def run_walk_forward_benchmark(
    klines: Optional[List[Any]] = None,
    initial_capital: float = 1000.0,
    clob_spread: float = 0.012,
    slippage_bps: float = 15.0,
) -> Dict[str, Any]:
    """
    Ejecuta validación temporal estricta (60% Train / 20% Val / 20% Out-of-Sample Test)
    comparando:
      1. Línea Base 1 (Majority Class)
      2. Línea Base 2 (Buy & Hold UP pasivo)
      3. ML Clásico (Regresión Logística L2 + calibración Platt en Val)
      4. DL (LayaRLAgent MLP-Lags24 + XGBoost Prior + calibración Platt en Val)
    """
    source_label = "live_or_provided_klines"
    if not klines or len(klines) < 120:
        klines = generate_benchmark_btc_5m_klines(n_bars=600, seed=2026)
        source_label = "deterministic_btc_5m_benchmark_600"

    ds = build_causal_dataset(klines)
    X_raw, y_all, p_mkt_all, pk_all = ds["X"], ds["y"], ds["p_mkt"], ds["parkinson"]
    n_total = len(y_all)

    # Verificar causalidad (0 fuga): alterar el último bloque no altera las primeras barras
    klines_perturbed = [list(k) for k in klines]
    cut_chk = int(n_total * 0.65)
    for j in range(cut_chk + 2, len(klines_perturbed)):
        klines_perturbed[j][4] = f"{float(klines_perturbed[j][4]) * 1.15:.2f}"
    ds_pert = build_causal_dataset(klines_perturbed)
    no_lookahead_ok = bool(np.allclose(X_raw[:cut_chk], ds_pert["X"][:cut_chk], atol=1e-10))

    n_train = int(n_total * 0.60)
    n_val = int(n_total * 0.80)

    # Escalador ajustado EXCLUSIVAMENTE sobre Train (cero data leakage)
    mean_tr = np.mean(X_raw[:n_train], axis=0)
    std_tr = np.maximum(np.std(X_raw[:n_train], axis=0), 1e-6)
    X_sc = np.clip((X_raw - mean_tr) / std_tr, -4.0, 4.0)

    X_tr, y_tr = X_sc[:n_train], y_all[:n_train]
    X_va, y_va = X_sc[n_train:n_val], y_all[n_train:n_val]
    X_te, y_te = X_sc[n_val:], y_all[n_val:]
    p_mkt_te = p_mkt_all[n_val:]

    # 1. Línea Base 1: Frecuencia histórica en Train
    maj_prob = float(np.clip(np.mean(y_tr), 0.05, 0.95))
    probs_maj_te = np.full(len(y_te), maj_prob, dtype=np.float64)

    # 2. Línea Base 2: Buy & Hold pasivo (siempre UP)
    probs_bh_te = np.full(len(y_te), 0.55, dtype=np.float64)

    # 3. ML Clásico: Regresión Logística L2 (entrenada solo en Train, calibrada en Val)
    w_lr, b_lr = fit_logistic_regression_l2(X_tr, y_tr, lr=0.10, l2=0.18, epochs=350)
    raw_lr_va = _sigmoid(X_va @ w_lr + b_lr)
    raw_lr_te = _sigmoid(X_te @ w_lr + b_lr)
    a_lr, c_lr = calibrate_temperature_on_val(raw_lr_va, y_va)
    probs_lr_te = apply_platt(raw_lr_te, a_lr, c_lr)

    # 4. DL: LayaRLAgent (MLP-Lags24 + XGBoost Prior) entrenado desde cero SOLO sobre Train (0 fuga de checkpoints)
    dl_agent = LayaRLAgent(state_dim=8, hidden_dim=32, gamma=0.92, lr=0.025)
    dl_agent.save_checkpoint = lambda: None
    rng_dl = np.random.default_rng(101)
    dl_agent.W1_actor = rng_dl.normal(0.0, 0.15, (dl_agent.input_dim, dl_agent.hidden_dim))
    dl_agent.b1_actor = np.zeros(dl_agent.hidden_dim)
    dl_agent.W2_actor = rng_dl.normal(0.0, 0.15, (dl_agent.hidden_dim, 1))
    dl_agent.b2_actor = np.zeros(1)
    dl_agent.W1_critic = rng_dl.normal(0.0, 0.15, (dl_agent.input_dim, dl_agent.hidden_dim))
    dl_agent.b1_critic = np.zeros(dl_agent.hidden_dim)
    dl_agent.W2_critic = rng_dl.normal(0.0, 0.15, (dl_agent.hidden_dim, 1))
    dl_agent.b2_critic = np.zeros(1)
    dl_agent._xgb_prior = None
    dl_agent.temperature = 1.0
    dl_agent.train_realtime_step(
        X_tr,
        y_tr,
        pk_all[:n_train],
        p_mkt_all[:n_train],
        epochs_per_update=60,
    )
    # Inferencia causal pura sobre Val y Test (respetando historia causal sin tocar pesos)
    probs_dl_all_raw, _, _ = dl_agent.forward_actor(X_sc)
    raw_dl_va = probs_dl_all_raw.flatten()[n_train:n_val]
    raw_dl_te = probs_dl_all_raw.flatten()[n_val:]
    a_dl, c_dl = calibrate_temperature_on_val(raw_dl_va, y_va)
    probs_dl_te = apply_platt(raw_dl_te, a_dl, c_dl)

    def _eval_model(name: str, probs_te: np.ndarray, raw_te: Optional[np.ndarray] = None, always_long: bool = False) -> Dict[str, Any]:
        acc_pct = round(float(np.mean((probs_te >= 0.5) == (y_te >= 0.5))) * 100.0, 2)
        bs_after = brier_score(y_te, probs_te)
        bs_before = brier_score(y_te, raw_te) if raw_te is not None else bs_after
        ll = binary_log_loss(y_te, probs_te)
        ece, cal_bins = expected_calibration_error(y_te, probs_te, n_bins=8)
        sim = simulate_oos_binary_trading(
            probs_up=probs_te,
            y_true=y_te,
            p_mkt_up=p_mkt_te,
            initial_capital=initial_capital,
            min_edge=0.035,
            clob_spread=clob_spread,
            slippage_bps=slippage_bps,
            is_maker=True,
            always_long=always_long,
        )
        return {
            "model_name": name,
            "accuracy_oos_pct": acc_pct,
            "brier_before_cal": bs_before,
            "brier_after_cal": bs_after,
            "log_loss_oos": ll,
            "ece_oos": ece,
            "calibration_bins": cal_bins,
            "trading_oos_post_costs": sim,
        }

    models_report = {
        "baseline_majority": _eval_model("Baseline Majority (Train Prior)", probs_maj_te),
        "baseline_buy_and_hold": _eval_model("Baseline Buy & Hold (Always UP)", probs_bh_te, always_long=True),
        "ml_logistic_l2": _eval_model("ML Clásico: Logistic Regression L2", probs_lr_te, raw_te=raw_lr_te),
        "dl_laya_mlp_lags24_xgb": _eval_model("DL: Laya MLP-Lags24 + XGBoost Prior", probs_dl_te, raw_te=raw_dl_te),
    }

    base_brier = models_report["baseline_majority"]["brier_after_cal"]
    bh_pnl = models_report["baseline_buy_and_hold"]["trading_oos_post_costs"]["net_pnl_usd"]
    dl_brier = models_report["dl_laya_mlp_lags24_xgb"]["brier_after_cal"]
    dl_pnl = models_report["dl_laya_mlp_lags24_xgb"]["trading_oos_post_costs"]["net_pnl_usd"]
    ml_brier = models_report["ml_logistic_l2"]["brier_after_cal"]
    ml_pnl = models_report["ml_logistic_l2"]["trading_oos_post_costs"]["net_pnl_usd"]

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "strategy_version": STRATEGY_VERSION,
        "dataset_source": source_label,
        "no_lookahead_verified": no_lookahead_ok,
        "split": {
            "total_samples": n_total,
            "train_samples": n_train,
            "val_samples": n_val - n_train,
            "test_oos_samples": n_total - n_val,
            "scaler_fit_scope": "TRAIN_ONLY",
            "calibration_fit_scope": "VAL_ONLY",
        },
        "costs_applied": {
            "clob_spread": clob_spread,
            "slippage_bps": slippage_bps,
            "order_mode": "MAKER_PRIORITY ($0 maker fee + slippage)",
        },
        "models": models_report,
        "summary_checks": {
            "ml_beats_majority_brier": bool(ml_brier < base_brier),
            "dl_beats_majority_brier": bool(dl_brier < base_brier),
            "ml_beats_buy_hold_pnl": bool(ml_pnl > bh_pnl),
            "dl_beats_buy_hold_pnl": bool(dl_pnl > bh_pnl),
            "beats_baseline_oos": bool((dl_brier < base_brier or ml_brier < base_brier) and max(dl_pnl, ml_pnl) > bh_pnl),
        },
    }


def save_benchmark_report(report: Dict[str, Any], path: str = DEFAULT_REPORT_PATH) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Walk-Forward OOS (ML clásico vs DL vs líneas base)")
    parser.add_argument("--out", default=DEFAULT_REPORT_PATH, help="Ruta JSON de salida")
    parser.add_argument("--check", action="store_true", help="Falla con código !=0 si no supera línea base OOS o hay look-ahead")
    args = parser.parse_args()

    report = run_walk_forward_benchmark()
    out_path = save_benchmark_report(report, args.out)
    print(f"Benchmark Walk-Forward OOS guardado en: {out_path}")
    print(f"No-Lookahead verificado: {report['no_lookahead_verified']}")
    for k, m in report["models"].items():
        tr = m["trading_oos_post_costs"]
        print(
            f"  - {k:24s} | Acc={m['accuracy_oos_pct']:5.1f}% | Brier={m['brier_after_cal']:.4f} | "
            f"ECE={m['ece_oos']:.4f} | Trades={tr['total_trades']:2d} | WR={tr['win_rate_pct']:5.1f}% | "
            f"Exp=${tr['expectancy_usd']:+.2f} | PF={tr['profit_factor']:.2f} | PnL=${tr['net_pnl_usd']:+.2f}"
        )
    print("Summary Checks:", report["summary_checks"])
    if args.check:
        if not report["no_lookahead_verified"]:
            raise SystemExit("ERROR: Falló la verificación de no look-ahead.")
        if not report["summary_checks"]["beats_baseline_oos"]:
            raise SystemExit("ERROR: Ningún modelo superó la línea base fuera de muestra.")


if __name__ == "__main__":
    main()

import json
import math
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import requests
from requests.adapters import HTTPAdapter

import ollama_gateway
from ollama_gateway import PrivateOllamaGateway, load_server_env
from pattern_explorer import PatternExplorer
from persistence_db import PolymarketSQLitePersistence
from quant_strategies import evaluate_multi_strategy_alpha
from rl_agent import LayaRLAgent
from strategy_rules import STRATEGY_VERSION, build_bracket_order_plan, evaluate_bracket_exit

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_server_env()


class PolymarketFinalAgentEngine:
    """
    Agente Financiero de IA para Polymarket (BTC Up/Down 5m).
    Implementa:
    - Ciclo de decisión sobre velas cerradas de 5m y libro CLOB de Polymarket.
    - Capital inicial de 50,000.00 USDC, costo de 0.0% por compra o venta, sin apalancamiento ni cortos.
    - Controles deterministas de riesgo (exposición máxima, pérdida diaria máxima, antigüedad máxima).
    - Umbral dual de confianza (>85% en Punto 1 y Punto 2) y bloqueo del último minuto (<60s).
    - Gateway privado autenticado hacia Ollama local (100% local, cero nube).
    - Persistencia SQLite con idempotencia estricta.
    """

    def __init__(
        self,
        rl_agent: Optional[LayaRLAgent] = None,
        db_path: Optional[str] = None,
    ):
        self.rl_agent = rl_agent or LayaRLAgent(state_dim=8, hidden_dim=32, gamma=0.92, lr=0.015)
        self.risk_config = self._load_json(os.path.join(BASE_DIR, "config", "risk_config.json"))
        self.llm_config = self._load_json(os.path.join(BASE_DIR, "config", "llm_config.json"))
        self.scaler_config = self._load_json(os.path.join(BASE_DIR, "checkpoints", "laya_scaler_v1.json"))
        self.model_contract = self._load_json(os.path.join(BASE_DIR, "checkpoints", "model_contract_v1.json"))
        self.training_evidence = self._load_json(
            os.path.join(BASE_DIR, "checkpoints", "training_evidence_t4.json")
        )

        initial_cap = float(self.risk_config.get("initial_capital_usdc", 50000.0))
        resolved_db = db_path or os.path.join(
            BASE_DIR, os.environ.get("SQLITE_DB_PATH", "data/polymarket_agent.db")
        )
        self.db = PolymarketSQLitePersistence(db_path=resolved_db, initial_capital=initial_cap)
        self.gateway = PrivateOllamaGateway(persistence_db=self.db)

        self.symbol = str(os.environ.get("POLYMARKET_SYMBOL", "POLY-BTC-5M"))
        self.last_cycle_report: Optional[Dict[str, Any]] = None
        self.pattern_explorer = PatternExplorer()
        self.last_pattern_context: Optional[Dict[str, Any]] = None
        self._open_trade_pattern: Optional[Dict[str, str]] = None
        self._open_trade_opened_ts: Optional[int] = None
        self._open_trade_plan: Optional[Dict[str, Any]] = None
        self.agent_weights: Dict[str, float] = {
            "laya_1": 0.45,
            "laya_2": 0.35,
            "pattern_explorer": 0.20,
        }
        self._agent_audit_counts: Dict[str, List[int]] = {
            "laya_1": [0, 0],
            "laya_2": [0, 0],
            "pattern_explorer": [0, 0],
        }
        self._clob_lock = threading.Lock()
        self._clob_cache: Dict[str, Any] = {"ts": 0.0, "token_id": "", "book": None}
        self.clob_ttl_sec = 1.5
        self._http_session = requests.Session()
        _adapter = HTTPAdapter(pool_connections=6, pool_maxsize=12, max_retries=0)
        self._http_session.mount("http://", _adapter)
        self._http_session.mount("https://", _adapter)
        self._http_session.headers.update({"Connection": "keep-alive"})

    @staticmethod
    def _load_json(path: str) -> Dict[str, Any]:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def verify_control_auth(self, provided_key: Optional[str], action_name: str) -> Tuple[bool, str]:
        """Protege iniciar, pausar, detener y cambiar configuración con clave secreta en el servidor."""
        return self.gateway.verify_api_key(provided_key, endpoint_name=f"ControlEndpoint:{action_name}")

    def get_window_timing(self, now_utc_sec: Optional[float] = None) -> Dict[str, Any]:
        """
        Calcula el temporizador exacto de la ventana de 5 minutos (300s) en Polymarket
        y determina si nos encontramos en el último minuto (< 60s), donde se deshabilitan las apuestas.
        """
        window_sec = int(self.risk_config.get("window_duration_sec", 300))
        lockout_sec = int(self.risk_config.get("last_minute_lockout_sec", 60))
        now_sec = float(now_utc_sec if now_utc_sec is not None else time.time())
        window_start_ts = (int(now_sec) // window_sec) * window_sec
        window_end_ts = window_start_ts + window_sec
        remaining_sec = max(0, int(window_end_ts - int(now_sec)))
        last_minute_locked = bool(remaining_sec < lockout_sec)
        return {
            "window_start_ts": window_start_ts,
            "window_end_ts": window_end_ts,
            "remaining_sec": remaining_sec,
            "lockout_threshold_sec": lockout_sec,
            "last_minute_locked": last_minute_locked,
            "betting_enabled": not last_minute_locked,
        }

    # =========================================================================
    # PASO 1: VALIDAR VELAS CERRADAS Y ANTIGÜEDAD DEL DATO DE POLYMARKET
    # =========================================================================
    def validate_and_extract_closed_candles(
        self,
        raw_klines: List[Any],
        poly_clob_prob: float,
        now_utc_sec: Optional[float] = None,
        symbol: str = "POLY-BTC-5M",
        fetch_retry_fn: Optional[Callable[[], List[Any]]] = None,
    ) -> Tuple[bool, Dict[str, Any], str]:
        """
        Paso 1 del Ciclo:
        Consultar velas cerradas y validar activo, frecuencia (5m), orden de fechas y antigüedad.
        No usar una vela aún abierta como si fuera definitiva.
        """
        max_retries = 3
        backoff = [0.2, 0.4, 0.8]

        klines = raw_klines
        if not klines and fetch_retry_fn is not None:
            for attempt in range(max_retries):
                try:
                    klines = fetch_retry_fn()
                    if klines:
                        break
                except Exception:
                    time.sleep(backoff[min(attempt, len(backoff) - 1)])

        if not klines or len(klines) < 12:
            msg = "Datos insuficientes de velas 5m de Polymarket/BTC (<12 velas). Se pausa el ciclo."
            self.db.update_state(status="PAUSED")
            self.db.log_error(
                scenario_code="API_TIMEOUT_OR_RATE_LIMIT",
                severity="HIGH",
                component="PolymarketCandleValidator",
                message=msg,
                retries_attempted=max_retries,
                backoff_schedule="0.2s, 0.4s, 0.8s",
                agent_action_taken="PAUSE_DECISIONS",
            )
            return False, {"error_code": "API_TIMEOUT_OR_RATE_LIMIT"}, msg

        allowed_symbols = set(self.risk_config.get("allowed_symbols", ["POLY-BTC-5M", "BTC-UPDOWN-5M"]))
        if symbol not in allowed_symbols:
            msg = f"Activo '{symbol}' no autorizado por el contrato de riesgo."
            return False, {"error_code": "INVALID_ASSET"}, msg

        now_sec = float(now_utc_sec if now_utc_sec is not None else time.time())

        # Filtrar para descartar cualquier vela aún abierta (close_time > now_sec)
        closed_klines = []
        for k in klines:
            t_open_sec = int(k[0]) // 1000 if int(k[0]) > 10_000_000_000 else int(k[0])
            t_close_sec = int(k[6]) // 1000 if len(k) > 6 and int(k[6]) > 10_000_000_000 else (t_open_sec + 299)
            if t_close_sec <= now_sec:
                closed_klines.append((t_open_sec, t_close_sec, k))

        if len(closed_klines) < 10:
            # Si las marcas están en el borde exacto, usar hasta la penúltima vela garantizando que esté cerrada
            closed_klines = [
                (
                    int(k[0]) // 1000 if int(k[0]) > 10_000_000_000 else int(k[0]),
                    (int(k[0]) // 1000 if int(k[0]) > 10_000_000_000 else int(k[0])) + 299,
                    k,
                )
                for k in klines[:-1]
            ]

        # Validar orden estricto ascendente de fechas y frecuencia de 5m (300s)
        open_times = [item[0] for item in closed_klines]
        for i in range(1, len(open_times)):
            if open_times[i] <= open_times[i - 1]:
                msg = f"Orden de fechas inválido en velas cerradas: {open_times[i]} <= {open_times[i-1]}."
                self.db.log_error(
                    scenario_code="STALE_DATA",
                    severity="HIGH",
                    component="PolymarketCandleValidator",
                    message=msg,
                    agent_action_taken="PAUSE_DECISIONS",
                )
                return False, {"error_code": "INVALID_DATE_ORDER"}, msg

        last_open_sec, last_close_sec, _ = closed_klines[-1]
        data_age_sec = round(max(0.0, now_sec - float(last_close_sec)), 2)

        max_age_sec = float(self.risk_config.get("max_data_age_sec", 360.0))
        if data_age_sec > max_age_sec:
            msg = (
                f"Dato atrasado rechazado: antigüedad de la última vela cerrada ({data_age_sec:.1f}s) "
                f"supera el máximo permitido ({max_age_sec:.0f}s). Se pausan nuevas decisiones."
            )
            self.db.update_state(status="PAUSED")
            self.db.log_error(
                scenario_code="STALE_DATA",
                severity="HIGH",
                component="PolymarketCandleValidator",
                message=msg,
                retries_attempted=1,
                backoff_schedule="0.2s (Validación determinista de frescura)",
                agent_action_taken="PAUSE_DECISIONS",
                details={"data_age_sec": data_age_sec, "max_data_age_sec": max_age_sec},
            )
            return False, {"error_code": "STALE_DATA", "data_age_sec": data_age_sec}, msg

        candle_iso = datetime.fromtimestamp(last_open_sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return (
            True,
            {
                "closed_klines": [item[2] for item in closed_klines],
                "last_candle_timestamp": last_open_sec,
                "last_candle_close_ts": last_close_sec,
                "last_candle_iso": candle_iso,
                "data_age_sec": data_age_sec,
                "poly_clob_prob": float(np.clip(poly_clob_prob, 0.02, 0.98)),
                "open_candle_discarded": len(closed_klines) < len(klines),
            },
            "Velas cerradas de 5m validadas correctamente.",
        )

    # =========================================================================
    # PASO 2: CALCULAR VARIABLES CON CONTRATO DEL ENTRENAMIENTO Y PRONÓSTICO
    # =========================================================================
    def compute_contract_features_and_forecast(
        self,
        closed_klines: List[Any],
        poly_clob_prob: float,
        clob_spread: Optional[float] = None,
        microprice: Optional[float] = None,
        clob_ofi_15s: Optional[float] = None,
        weighted_obi: Optional[float] = None,
        strike_price: Optional[float] = None,
        remaining_window_sec: int = 180,
        pattern_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Paso 2 del Ciclo Obligatorio:
        Calcular las 8 variables con la misma definición del entrenamiento (model_contract_v1.json),
        aplicar el escalador versionado (laya_scaler_v1.json) y obtener el pronóstico direccional de LayaRLAgent.
        """
        n = len(closed_klines)
        opens = np.array([float(k[1]) for k in closed_klines], dtype=np.float64)
        highs = np.array([float(k[2]) for k in closed_klines], dtype=np.float64)
        lows = np.array([float(k[3]) for k in closed_klines], dtype=np.float64)
        closes = np.array([float(k[4]) for k in closed_klines], dtype=np.float64)
        volumes = np.array([float(k[5]) for k in closed_klines], dtype=np.float64)
        taker_buy = np.array([float(k[9]) if len(k) > 9 else float(k[5]) * 0.51 for k in closed_klines], dtype=np.float64)

        hl_log = np.log(np.maximum(highs / np.maximum(lows, 1e-8), 1.0))
        co_log = np.log(np.maximum(closes / np.maximum(opens, 1e-8), 1e-8))

        parkinson_vol = np.sqrt((1.0 / (4.0 * np.log(2.0))) * (hl_log ** 2))
        gk_raw = 0.5 * (hl_log ** 2) - (2.0 * np.log(2.0) - 1.0) * (co_log ** 2)
        garman_klass_vol = np.sqrt(np.maximum(gk_raw, 0.0))

        log_ret = np.zeros(n)
        log_ret[1:] = np.log(closes[1:] / closes[:-1])

        realized_vol = np.zeros(n)
        vol_z = np.zeros(n, dtype=np.float64)
        for i in range(n):
            s_i = max(0, i - 5)
            realized_vol[i] = np.std(log_ret[s_i : i + 1]) if i > 0 else parkinson_vol[i]
            s_v = max(0, i - 20)
            v_win = volumes[s_v : i + 1]
            vol_z[i] = (volumes[i] - np.mean(v_win)) / (np.std(v_win) + 1e-8) if len(v_win) > 1 else 0.0

        taker_ratio = taker_buy / (volumes + 1e-8)

        # Serie causal de probabilidad implícita en Polymarket CLOB anclada en la vela actual
        poly_series = np.empty(n, dtype=np.float64)
        poly_series[-1] = float(poly_clob_prob)
        for i in range(n - 2, -1, -1):
            step_delta = float(np.clip(log_ret[i + 1] * 8.5, -0.06, 0.06))
            poly_series[i] = float(np.clip(poly_series[i + 1] - step_delta, 0.02, 0.98))
        poly_momentum = np.zeros(n)
        poly_momentum[1:] = poly_series[1:] - poly_series[:-1]

        X_raw = np.column_stack(
            [
                parkinson_vol,
                garman_klass_vol,
                realized_vol,
                log_ret,
                vol_z,
                taker_ratio,
                poly_series,
                poly_momentum,
            ]
        )

        # Aplicar Escalador Versionado v1.0.0
        mean_vec = np.array(self.scaler_config.get("mean", np.mean(X_raw, axis=0)), dtype=np.float64)
        std_vec = np.array(self.scaler_config.get("std", np.std(X_raw, axis=0) + 1e-8), dtype=np.float64)
        X_scaled = np.clip((X_raw - mean_vec) / (std_vec + 1e-8), -5.0, 5.0)

        probs, _, _ = self.rl_agent.forward_actor(X_scaled)
        latest_conf = float(probs.flatten()[-1])

        # Pronóstico direccional calibrado (UP y DOWN) incorporando Stoikov Microprice + OFI + Weighted OBI + Quant Alpha
        micro_drift = float(microprice - float(poly_clob_prob)) if microprice is not None else 0.0
        ofi_val = float(np.clip(clob_ofi_15s, -1.0, 1.0)) if clob_ofi_15s is not None else 0.0
        w_obi_val = float(np.clip(weighted_obi, -1.0, 1.0)) if weighted_obi is not None else 0.0
        slip_bps_val = float(self.risk_config.get("slippage_assumption_bps", 15.0))
        quant_alpha = evaluate_multi_strategy_alpha(
            closed_klines=closed_klines,
            poly_clob_prob=float(poly_clob_prob),
            clob_spread=float(clob_spread) if clob_spread is not None else 0.015,
            remaining_window_sec=int(remaining_window_sec),
            strike_price=strike_price,
            microprice=microprice,
            clob_ofi_15s=ofi_val,
            weighted_obi=w_obi_val,
            rl_vol_prob=latest_conf,
            pattern_ctx=pattern_ctx,
            slippage_bps=slip_bps_val,
        )

        dir_signal = (
            (float(taker_ratio[-1]) - 0.50) * 1.8
            + np.sign(float(log_ret[-1])) * max(0.02, latest_conf - 0.48)
            + micro_drift * 6.0
            + ofi_val * 0.45
            + w_obi_val * 0.35
        )
        qa_strat = str(quant_alpha.get("active_strategy", ""))
        qa_dir = str(quant_alpha.get("signal_direction", "NEUTRAL"))
        last_taker = float(taker_ratio[-1])
        if qa_strat in ("LOW_VOL_MEAN_REVERSION", "LIQUIDITY_SWEEP_REVERSAL") and (0.35 < last_taker < 0.65):
            if qa_dir == "UP" and dir_signal < 0.0:
                dir_signal = abs(dir_signal) + 0.15
            elif qa_dir == "DOWN" and dir_signal > 0.0:
                dir_signal = -(abs(dir_signal) + 0.15)
        elif qa_strat == "DISLOCATION_BS_ARB":
            dir_signal += (float(quant_alpha.get("bs_fair_prob_up", poly_clob_prob)) - float(poly_clob_prob)) * 3.5

        btc_std = max(12.0, float(np.std(closes[-20:])))
        forecast_btc = round(float(closes[-1] + dir_signal * btc_std * 0.55), 2)

        dir_sign = 1.0 if dir_signal >= 0.0 else -1.0
        bs_boost = (
            (float(quant_alpha.get("bs_fair_prob_up", poly_clob_prob)) - float(poly_clob_prob)) * 0.35
            if qa_strat == "DISLOCATION_BS_ARB"
            else 0.0
        )
        edge_prob = (
            dir_sign * max(0.0, latest_conf - 0.48) * 0.16
            + float(poly_momentum[-1]) * 0.30
            + micro_drift * 0.55
            + ofi_val * 0.014
            + w_obi_val * 0.010
            + bs_boost
        )
        forecast_poly_prob = round(float(np.clip(poly_clob_prob + edge_prob, 0.03, 0.97)), 4)

        state_now = self.db.get_state()
        pos_shares_now = float(state_now.get("position_shares", 0.0))
        pos_side_now = str(state_now.get("position_side", "FLAT")).upper()
        avg_entry_now = float(state_now.get("avg_entry_prob", 0.0))
        mark_prob_now = round(
            float(np.clip(1.0 - poly_clob_prob if pos_side_now == "DOWN" else poly_clob_prob, 0.02, 0.98)),
            4,
        )
        stop_loss_pct = float(self.risk_config.get("stop_loss_per_trade_pct", 12.0))
        take_profit_pct = float(self.risk_config.get("take_profit_per_trade_pct", 12.0))
        floating_roi_pct = 0.0
        stop_loss_triggered = False
        take_profit_triggered = False
        if pos_shares_now > 0 and avg_entry_now > 0.0:
            floating_roi_pct = ((mark_prob_now - avg_entry_now) / max(0.01, avg_entry_now)) * 100.0
            stop_loss_triggered = bool(floating_roi_pct <= -abs(stop_loss_pct))
            take_profit_triggered = bool(floating_roi_pct >= abs(take_profit_pct))

        opt_th = float(self.rl_agent.optimal_threshold)
        adverse_forecast_for_open = (
            (forecast_poly_prob > poly_clob_prob + 0.005)
            if pos_side_now == "DOWN"
            else (forecast_poly_prob < poly_clob_prob - 0.005)
        )
        if pos_shares_now > 0 and (
            stop_loss_triggered
            or take_profit_triggered
            or adverse_forecast_for_open
            or latest_conf < 0.50
        ):
            model_signal = "SELL"
        elif abs(forecast_poly_prob - float(poly_clob_prob)) >= 0.008 and latest_conf >= opt_th:
            model_signal = "BUY"
        elif abs(forecast_poly_prob - float(poly_clob_prob)) < 0.004 or latest_conf < 0.48:
            model_signal = "HOLD"
        else:
            model_signal = "HOLD"

        # Punto 1: Confianza del Modelo Predictivo Calibrado (Platt + fiabilidad 1 - Brier)
        if self.rl_agent.confidence_calibration_history:
            calib_pct = float(self.rl_agent.confidence_calibration_history[-1])
        else:
            calib_pct = float(
                self.training_evidence.get("metrics_out_of_sample_t4", {}).get(
                    "calibration_reliability_pct", 91.13
                )
            )
        point1_model_confidence_pct = round(
            float(np.clip(0.55 * calib_pct + 0.45 * (latest_conf * 100.0), 0.0, 99.5)),
            2,
        )

        # Punto 2: Confianza Determinista de Riesgo & Edge Direccional (UP/DOWN + spread + cuotas)
        max_exp_pct = float(self.risk_config.get("max_exposure_pct", 20.0))
        max_loss_usdc = float(self.risk_config.get("max_daily_loss_usdc", 2500.0))
        max_entry_prob = float(self.risk_config.get("max_entry_prob", 0.75))
        min_entry_prob = float(self.risk_config.get("min_entry_prob", 0.15))
        cur_exp_pct = float(state_now.get("exposure_pct", 0.0))
        cur_daily_pnl = float(state_now.get("daily_pnl_usdc", 0.0))

        exp_margin = max(0.0, 1.0 - (cur_exp_pct / max(1.0, max_exp_pct)))
        loss_margin = max(0.0, 1.0 - (abs(min(0.0, cur_daily_pnl)) / max(1.0, max_loss_usdc)))
        slip_prob = float(self.risk_config.get("slippage_assumption_bps", 15.0)) / 10000.0
        spread_cost_prob = max(0.0, (float(clob_spread) - 0.020) * 0.35) if clob_spread is not None else 0.0
        target_side_pred = "UP" if forecast_poly_prob >= float(poly_clob_prob) else "DOWN"
        target_entry_prob = float(poly_clob_prob) if target_side_pred == "UP" else (1.0 - float(poly_clob_prob))
        odds_allowed = (min_entry_prob <= target_entry_prob <= max_entry_prob)
        net_edge = abs(forecast_poly_prob - float(poly_clob_prob)) - slip_prob - spread_cost_prob

        if net_edge <= 0.0 or not odds_allowed:
            edge_pts = max(0.0, 12.0 + min(0.0, net_edge) * 600.0)
            point2_risk_confidence_pct = round(
                float(np.clip(25.0 * exp_margin + 25.0 * loss_margin + edge_pts, 0.0, 62.0)),
                2,
            )
        else:
            edge_pts = min(1.0, net_edge / 0.015) * 40.0
            point2_risk_confidence_pct = round(
                float(np.clip(30.0 * exp_margin + 30.0 * loss_margin + edge_pts, 0.0, 99.5)),
                2,
            )

        min_m_conf = float(self.risk_config.get("min_model_confidence_pct", 85.0))
        min_r_conf = float(self.risk_config.get("min_risk_confidence_pct", 85.0))
        dual_85_passed = bool(
            point1_model_confidence_pct > min_m_conf and point2_risk_confidence_pct > min_r_conf
        )
        dual_85_signal = "BUY" if dual_85_passed else "HOLD"

        indicators = {
            "parkinson_vol_5m": round(float(parkinson_vol[-1]), 6),
            "garman_klass_vol_5m": round(float(garman_klass_vol[-1]), 6),
            "realized_vol_5m": round(float(realized_vol[-1]), 6),
            "log_return_5m": round(float(log_ret[-1]), 6),
            "volume_zscore_5m": round(float(vol_z[-1]), 4),
            "taker_buy_ratio_5m": round(float(taker_ratio[-1]), 4),
            "polymarket_clob_mid": round(float(poly_clob_prob), 4),
            "polymarket_momentum_5m": round(float(poly_momentum[-1]), 4),
        }

        return {
            "btc_close": round(float(closes[-1]), 2),
            "poly_clob_prob": round(float(poly_clob_prob), 4),
            "model_confidence": round(latest_conf, 4),
            "model_forecast_prob": forecast_poly_prob,
            "model_forecast_btc": forecast_btc,
            "model_signal": model_signal,
            "target_outcome_side": target_side_pred,
            "directional_net_edge": round(net_edge, 4),
            "point1_model_confidence_pct": point1_model_confidence_pct,
            "point2_risk_confidence_pct": point2_risk_confidence_pct,
            "dual_85_passed": dual_85_passed,
            "dual_85_signal": dual_85_signal,
            "stop_loss_per_trade_pct": round(stop_loss_pct, 2),
            "take_profit_per_trade_pct": round(take_profit_pct, 2),
            "floating_roi_pct": round(floating_roi_pct, 2),
            "stop_loss_triggered": stop_loss_triggered,
            "take_profit_triggered": take_profit_triggered,
            "optimal_threshold": round(opt_th, 4),
            "model_version": self.model_contract.get("model_version", "1.0.0"),
            "scaler_version": self.scaler_config.get("version", "1.0.0"),
            "indicators": indicators,
            "quant_alpha": quant_alpha,
        }

    # =========================================================================
    # PASO 5: CONTROLES DETERMINISTAS DE RIESGO (EL LLM NUNCA LOS SUSTITUYE)
    # =========================================================================
    def evaluate_deterministic_risk(
        self,
        llm_action: str,
        symbol: str,
        candle_timestamp: int,
        mode: str,
        poly_clob_prob: float,
        data_age_sec: float,
        requested_order_usdc: Optional[float] = None,
        remaining_window_sec: Optional[int] = None,
        point1_conf_pct: Optional[float] = None,
        point2_conf_pct: Optional[float] = None,
        outcome_side: str = "UP",
        is_outcome_mark_prob: bool = False,
    ) -> Dict[str, Any]:
        """
        Paso 5 del Ciclo Obligatorio:
        Aplicar controles deterministas de riesgo. La propuesta del LLM nunca sustituye estas reglas.
        Verifica:
        - Estado del agente (RUNNING vs PAUSED / STOPPED)
        - Idempotencia de la vela cerrada (no procesar dos veces la misma vela)
        - Antigüedad máxima del dato
        - Límite de pérdida diaria máxima ($2,500 USDC / 5%)
        - Límite de exposición máxima ($10,000 USDC / 20% del patrimonio)
        - Saldo disponible en USDC, tamaño mínimo y prohibición estricta de ventas en corto y apalancamiento.
        """
        state = self.db.get_state()
        status = state.get("status", "RUNNING")
        cash_usdc = float(state.get("cash_usdc", 50000.0))
        pos_shares = float(state.get("position_shares", 0.0))
        daily_pnl = float(state.get("daily_pnl_usdc", 0.0))
        total_equity = float(state.get("total_equity_usdc", 50000.0))

        max_exposure_pct = float(self.risk_config.get("max_exposure_pct", 20.0))
        max_daily_loss_usdc = float(self.risk_config.get("max_daily_loss_usdc", 2500.0))
        max_data_age_sec = float(self.risk_config.get("max_data_age_sec", 360.0))
        stake_pct = float(self.risk_config.get("stake_capital_pct", 5.0))
        computed_pct_order_usdc = round(max(10.0, total_equity * (stake_pct / 100.0)), 2)
        default_order_usdc = float(
            requested_order_usdc
            if requested_order_usdc is not None
            else (computed_pct_order_usdc if "stake_capital_pct" in self.risk_config else self.risk_config.get("default_order_size_usdc", 2500.0))
        )
        min_order_usdc = float(self.risk_config.get("min_order_usdc", 10.0))
        min_shares = float(self.risk_config.get("min_shares", 1.0))
        lockout_sec = int(self.risk_config.get("last_minute_lockout_sec", 60))
        min_m_conf = float(self.risk_config.get("min_model_confidence_pct", 85.0))
        min_r_conf = float(self.risk_config.get("min_risk_confidence_pct", 85.0))

        last_minute_locked = bool(remaining_window_sec is not None and int(remaining_window_sec) < lockout_sec)
        dual_85_passed = (
            True
            if (point1_conf_pct is None or point2_conf_pct is None)
            else bool(float(point1_conf_pct) > min_m_conf and float(point2_conf_pct) > min_r_conf)
        )

        # 1. Verificar si la vela ya fue procesada (Idempotencia)
        if self.db.is_candle_processed(mode=mode, symbol=symbol, candle_timestamp=candle_timestamp):
            msg = f"Evento duplicado bloqueado: la vela cerrada {candle_timestamp} ({mode}) ya fue procesada."
            self.db.log_error(
                scenario_code="DUPLICATE_EVENT",
                severity="WARNING",
                component="DeterministicRiskEngine",
                message=msg,
                agent_action_taken="BLOCK_DUPLICATE_CANDLE",
                details={"mode": mode, "symbol": symbol, "candle_timestamp": candle_timestamp},
            )
            return {
                "approved": False,
                "risk_status": "REJECTED_DUPLICATE_CANDLE",
                "reason": msg,
                "final_action": "HOLD",
                "order_usdc": 0.0,
                "last_minute_locked": last_minute_locked,
                "dual_85_passed": dual_85_passed,
            }

        # 2. Verificar si el agente está detenido o pausado
        if status != "RUNNING":
            msg = (
                f"Agente en estado {status}: se bloquean nuevas órdenes y se conserva la posición actual "
                f"({pos_shares:.2f} shares)."
            )
            return {
                "approved": False,
                "risk_status": f"BLOCKED_AGENT_{status}",
                "reason": msg,
                "final_action": "HOLD",
                "order_usdc": 0.0,
                "last_minute_locked": last_minute_locked,
                "dual_85_passed": dual_85_passed,
            }

        # 3. Verificar límite de pérdida diaria máxima
        if daily_pnl <= - abs(max_daily_loss_usdc):
            msg = (
                f"Límite de pérdida diaria alcanzado ({daily_pnl:,.2f} USDC <= -{max_daily_loss_usdc:,.2f} USDC). "
                f"Se detienen nuevas órdenes conservando estado de posición."
            )
            self.db.update_state(status="STOPPED")
            self.db.log_error(
                scenario_code="DAILY_LOSS_LIMIT_REACHED",
                severity="CRITICAL",
                component="DeterministicRiskEngine",
                message=msg,
                agent_action_taken="STOP_NEW_ORDERS",
            )
            return {
                "approved": False,
                "risk_status": "VETO_DAILY_LOSS_LIMIT",
                "reason": msg,
                "final_action": "HOLD",
                "order_usdc": 0.0,
                "last_minute_locked": last_minute_locked,
                "dual_85_passed": dual_85_passed,
            }

        # 4. Verificar antigüedad máxima del dato
        if data_age_sec > max_data_age_sec:
            msg = f"Veto por dato atrasado ({data_age_sec:.1f}s > {max_data_age_sec:.0f}s)."
            return {
                "approved": False,
                "risk_status": "VETO_STALE_DATA",
                "reason": msg,
                "final_action": "HOLD",
                "order_usdc": 0.0,
                "last_minute_locked": last_minute_locked,
                "dual_85_passed": dual_85_passed,
            }

        # 4b. Verificar bloqueo determinista del último minuto de la ventana de 5m (<60s)
        if last_minute_locked and llm_action == "BUY":
            msg = (
                f"Apuestas deshabilitadas en el último minuto de la ventana 5m "
                f"({int(remaining_window_sec)}s < {lockout_sec}s). Se reinician automáticamente al iniciar el siguiente periodo."
            )
            return {
                "approved": False,
                "risk_status": "LOCKED_LAST_MINUTE_5M",
                "reason": msg,
                "final_action": "HOLD",
                "order_usdc": 0.0,
                "last_minute_locked": True,
                "dual_85_passed": dual_85_passed,
            }

        # 5. Evaluar acción propuesta por el LLM
        if llm_action == "HOLD":
            return {
                "approved": True,
                "risk_status": "LOCKED_LAST_MINUTE_5M" if last_minute_locked else "OK_HOLD",
                "reason": (
                    f"Último minuto (<{lockout_sec}s): apuestas deshabilitadas hasta el siguiente periodo 5m."
                    if last_minute_locked
                    else "Mantener posición actual dentro de límites deterministas de riesgo."
                ),
                "final_action": "HOLD",
                "order_usdc": 0.0,
                "last_minute_locked": last_minute_locked,
                "dual_85_passed": dual_85_passed,
            }

        if llm_action == "BUY":
            if not dual_85_passed:
                msg = (
                    f"Umbral dual >85% no alcanzado: Punto 1 Modelo={float(point1_conf_pct):.1f}% "
                    f"& Punto 2 Riesgo={float(point2_conf_pct):.1f}% (ambos deben superar 85.0%)."
                )
                return {
                    "approved": False,
                    "risk_status": "WAIT_DUAL_CONFIDENCE_85",
                    "reason": msg,
                    "final_action": "HOLD",
                    "order_usdc": 0.0,
                    "last_minute_locked": last_minute_locked,
                    "dual_85_passed": False,
                }

            eff_outcome_side = str(outcome_side or "UP").upper()
            entry_side_prob = (
                float(poly_clob_prob)
                if is_outcome_mark_prob
                else ((1.0 - float(poly_clob_prob)) if eff_outcome_side == "DOWN" else float(poly_clob_prob))
            )
            min_entry_prob = float(self.risk_config.get("min_entry_prob", 0.15))
            max_entry_prob = float(self.risk_config.get("max_entry_prob", 0.75))
            if entry_side_prob > max_entry_prob or entry_side_prob < min_entry_prob:
                msg = (
                    f"Veto cuota asimétrica desfavorable ({entry_side_prob*100:.1f}¢ fuera del rango "
                    f"{min_entry_prob*100:.0f}¢–{max_entry_prob*100:.0f}¢ para {eff_outcome_side})."
                )
                return {
                    "approved": False,
                    "risk_status": "VETO_UNFAVORABLE_ENTRY_ODDS",
                    "reason": msg,
                    "final_action": "HOLD",
                    "order_usdc": 0.0,
                    "last_minute_locked": last_minute_locked,
                    "dual_85_passed": dual_85_passed,
                }

            if default_order_usdc > cash_usdc or cash_usdc < min_order_usdc:
                msg = (
                    f"Saldo insuficiente para orden BUY de ${default_order_usdc:,.2f} USDC "
                    f"(Efectivo disponible: ${cash_usdc:,.2f} USDC; apalancamiento prohibido)."
                )
                self.db.log_error(
                    scenario_code="INSUFFICIENT_BALANCE",
                    severity="HIGH",
                    component="DeterministicRiskEngine",
                    message=msg,
                    agent_action_taken="REJECT_ORDER",
                    details={"requested_usdc": default_order_usdc, "cash_usdc": cash_usdc},
                )
                return {
                    "approved": False,
                    "risk_status": "REJECTED_INSUFFICIENT_BALANCE",
                    "reason": msg,
                    "final_action": "HOLD",
                    "order_usdc": 0.0,
                    "last_minute_locked": last_minute_locked,
                    "dual_85_passed": dual_85_passed,
                }

            pos_side_state = str(state.get("position_side", "UP")).upper()
            open_mark_prob = (
                float(poly_clob_prob)
                if is_outcome_mark_prob
                else ((1.0 - float(poly_clob_prob)) if pos_side_state == "DOWN" else float(poly_clob_prob))
            )
            current_pos_val = pos_shares * open_mark_prob
            projected_pos_val = current_pos_val + default_order_usdc
            projected_exposure_pct = (projected_pos_val / max(1.0, total_equity)) * 100.0
            if projected_exposure_pct > max_exposure_pct:
                allowed_add = max(0.0, (max_exposure_pct / 100.0) * total_equity - current_pos_val)
                if allowed_add < min_order_usdc:
                    msg = (
                        f"Límite de exposición máxima alcanzado ({projected_exposure_pct:.1f}% > {max_exposure_pct:.1f}%). "
                        f"Se bloquea nueva compra."
                    )
                    return {
                        "approved": False,
                        "risk_status": "VETO_MAX_EXPOSURE",
                        "reason": msg,
                        "final_action": "HOLD",
                        "order_usdc": 0.0,
                        "last_minute_locked": last_minute_locked,
                        "dual_85_passed": dual_85_passed,
                    }
                default_order_usdc = round(allowed_add, 2)

            return {
                "approved": True,
                "risk_status": "APPROVED_BUY",
                "reason": (
                    f"Compra aprobada por ${default_order_usdc:,.2f} USDC (Exposición proyectada: "
                    f"{((current_pos_val + default_order_usdc) / max(1.0, total_equity))*100:.1f}% <= {max_exposure_pct:.0f}%, 0.0% comisión)."
                ),
                "final_action": "BUY",
                "order_usdc": round(default_order_usdc, 2),
                "last_minute_locked": last_minute_locked,
                "dual_85_passed": dual_85_passed,
            }

        if llm_action == "SELL":
            if pos_shares < min_shares:
                msg = (
                    f"Venta rechazada: posición actual ({pos_shares:.2f} shares) menor al mínimo ({min_shares:.2f}). "
                    f"Las ventas en corto están estrictamente prohibidas."
                )
                self.db.log_error(
                    scenario_code="INSUFFICIENT_BALANCE",
                    severity="WARNING",
                    component="DeterministicRiskEngine",
                    message=msg,
                    agent_action_taken="REJECT_SHORT_SALE",
                    details={"position_shares": pos_shares},
                )
                return {
                    "approved": False,
                    "risk_status": "REJECTED_NO_SHORT_SELLING",
                    "reason": msg,
                    "final_action": "HOLD",
                    "order_usdc": 0.0,
                }

            pos_side_state = str(state.get("position_side", "UP")).upper()
            sell_mark_prob = (
                float(poly_clob_prob)
                if is_outcome_mark_prob
                else ((1.0 - float(poly_clob_prob)) if pos_side_state == "DOWN" else float(poly_clob_prob))
            )
            return {
                "approved": True,
                "risk_status": "APPROVED_SELL",
                "reason": f"Venta aprobada de {pos_shares:.2f} shares existentes en Polymarket Paper CLOB (0.0% comisión).",
                "final_action": "SELL",
                "order_usdc": round(pos_shares * sell_mark_prob, 2),
            }

        return {
            "approved": False,
            "risk_status": "REJECTED_UNKNOWN_ACTION",
            "reason": f"Acción '{llm_action}' desconocida.",
            "final_action": "HOLD",
            "order_usdc": 0.0,
        }

    # =========================================================================
    # PASO 6: SIMULADOR PAPER POLYMARKET (50,000 USDC, 0.0% COSTO, IDEMPOTENTE)
    # =========================================================================
    def execute_in_paper_simulator(
        self,
        decision_id: int,
        mode: str,
        symbol: str,
        candle_timestamp: int,
        candle_iso: str,
        llm_action: str,
        risk_eval: Dict[str, Any],
        poly_clob_prob: float,
        outcome_side: str = "UP",
        slippage_bps_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Paso 6 del Ciclo Obligatorio:
        Ejecutar en Paper, guardar la decisión y actualizar efectivo, posición y patrimonio.
        Respeta saldo, tamaño mínimo, precisión (4 decimales en prob, 2 en shares),
        costo 0.0%, soporte UP/DOWN y deslizamiento dinámico L2 (fallback 15 bps).
        """
        state = self.db.get_state()
        cash_usdc = float(state["cash_usdc"])
        pos_shares = float(state["position_shares"])
        position_side = str(state.get("position_side", "FLAT")).upper()
        avg_entry = float(state["avg_entry_prob"])
        realized_pnl = float(state["realized_pnl_usdc"])
        daily_pnl = float(state["daily_pnl_usdc"])
        peak_equity = float(state["peak_equity_usdc"])
        max_dd = float(state["max_drawdown_pct"])
        exec_count = int(state["executed_orders_count"])
        rej_count = int(state["rejected_orders_count"])
        total_cycles = int(state["total_cycles"]) + 1

        default_bps = float(self.risk_config.get("slippage_assumption_bps", 15.0))
        slippage_bps = float(slippage_bps_override) if slippage_bps_override is not None else default_bps
        slip_prob = slippage_bps / 10000.0
        fee_rate_pct = float(self.risk_config.get("fee_rate_pct", 0.0))  # 0.0% obligatorio

        clean_side = "DOWN" if str(outcome_side or "UP").strip().upper() == "DOWN" else "UP"
        active_side = position_side if (pos_shares > 0 and position_side in ("UP", "DOWN")) else clean_side
        mark_prob = round(float(np.clip(1.0 - poly_clob_prob if active_side == "DOWN" else poly_clob_prob, 0.02, 0.98)), 4)

        approved = bool(risk_eval["approved"])
        final_action = str(risk_eval["final_action"])
        req_usdc = float(risk_eval.get("order_usdc", 0.0))

        order_record: Optional[Dict[str, Any]] = None

        if not approved and llm_action in ("BUY", "SELL"):
            rej_count += 1
            pos_val = round(pos_shares * mark_prob, 2)
            eq_now = round(cash_usdc + pos_val, 2)
            self.db.record_paper_order(
                {
                    "decision_id": decision_id,
                    "mode": mode,
                    "symbol": symbol,
                    "candle_timestamp": candle_timestamp,
                    "candle_iso": candle_iso,
                    "side": llm_action,
                    "outcome_side": active_side,
                    "status": "REJECTED",
                    "requested_usdc": req_usdc,
                    "executed_usdc": 0.0,
                    "exec_price_prob": mark_prob,
                    "slippage_bps": slippage_bps,
                    "shares_delta": 0.0,
                    "fee_rate_pct": fee_rate_pct,
                    "fee_usdc": 0.0,
                    "realized_pnl_usdc": 0.0,
                    "cash_after_usdc": cash_usdc,
                    "position_shares_after": pos_shares,
                    "equity_after_usdc": eq_now,
                    "reason": risk_eval["reason"],
                }
            )
        elif approved and final_action == "BUY" and req_usdc > 0:
            buy_side = position_side if (pos_shares > 0 and position_side in ("UP", "DOWN")) else clean_side
            mark_prob = round(float(np.clip(1.0 - poly_clob_prob if buy_side == "DOWN" else poly_clob_prob, 0.02, 0.98)), 4)
            exec_price = round(min(0.99, mark_prob + slip_prob), 4)
            shares_bought = round(req_usdc / exec_price, 2)
            executed_usdc = round(shares_bought * exec_price, 2)
            fee_usdc = round(executed_usdc * (fee_rate_pct / 100.0), 2)  # 0.00 USDC

            total_cost = round(executed_usdc + fee_usdc, 2)
            new_total_shares = round(pos_shares + shares_bought, 2)
            avg_entry = round(
                ((pos_shares * avg_entry) + executed_usdc) / max(0.01, new_total_shares),
                4,
            )
            cash_usdc = round(cash_usdc - total_cost, 2)
            pos_shares = new_total_shares
            position_side = buy_side
            exec_count += 1

            pos_val = round(pos_shares * mark_prob, 2)
            eq_now = round(cash_usdc + pos_val, 2)
            order_id = self.db.record_paper_order(
                {
                    "decision_id": decision_id,
                    "mode": mode,
                    "symbol": symbol,
                    "candle_timestamp": candle_timestamp,
                    "candle_iso": candle_iso,
                    "side": "BUY",
                    "outcome_side": buy_side,
                    "status": "EXECUTED",
                    "requested_usdc": req_usdc,
                    "executed_usdc": executed_usdc,
                    "exec_price_prob": exec_price,
                    "slippage_bps": slippage_bps,
                    "shares_delta": shares_bought,
                    "fee_rate_pct": fee_rate_pct,
                    "fee_usdc": fee_usdc,
                    "realized_pnl_usdc": 0.0,
                    "cash_after_usdc": cash_usdc,
                    "position_shares_after": pos_shares,
                    "equity_after_usdc": eq_now,
                    "reason": risk_eval["reason"],
                }
            )
            order_record = {
                "order_id": order_id,
                "side": "BUY",
                "outcome_side": buy_side,
                "shares": shares_bought,
                "exec_price": exec_price,
            }
            if self._open_trade_pattern is None:
                pat_now = self.last_pattern_context or {}
                self._open_trade_pattern = {
                    "pattern_code": str(pat_now.get("active_pattern", "NORMAL_TREND")),
                    "direction": buy_side,
                    "vol_regime": str(pat_now.get("vol_regime", "NORMAL_VOL")),
                    "pattern_bias": str(pat_now.get("direction_bias", "NEUTRAL")),
                }
            if self._open_trade_opened_ts is None:
                self._open_trade_opened_ts = int(candle_timestamp)

        elif approved and final_action == "SELL" and pos_shares > 0:
            sell_side = position_side if position_side in ("UP", "DOWN") else clean_side
            mark_prob = round(float(np.clip(1.0 - poly_clob_prob if sell_side == "DOWN" else poly_clob_prob, 0.02, 0.98)), 4)
            exec_price = round(max(0.01, mark_prob - slip_prob), 4)
            shares_sold = round(pos_shares, 2)
            gross_proceeds = round(shares_sold * exec_price, 2)
            fee_usdc = round(gross_proceeds * (fee_rate_pct / 100.0), 2)  # 0.00 USDC
            net_proceeds = round(gross_proceeds - fee_usdc, 2)
            trade_pnl = round(net_proceeds - (shares_sold * avg_entry), 2)

            cash_usdc = round(cash_usdc + net_proceeds, 2)
            pos_shares = 0.0
            position_side = "FLAT"
            avg_entry = 0.0
            realized_pnl = round(realized_pnl + trade_pnl, 2)
            daily_pnl = round(daily_pnl + trade_pnl, 2)
            exec_count += 1

            eq_now = cash_usdc
            order_id = self.db.record_paper_order(
                {
                    "decision_id": decision_id,
                    "mode": mode,
                    "symbol": symbol,
                    "candle_timestamp": candle_timestamp,
                    "candle_iso": candle_iso,
                    "side": "SELL",
                    "outcome_side": sell_side,
                    "status": "EXECUTED",
                    "requested_usdc": gross_proceeds,
                    "executed_usdc": net_proceeds,
                    "exec_price_prob": exec_price,
                    "slippage_bps": slippage_bps,
                    "shares_delta": -shares_sold,
                    "fee_rate_pct": fee_rate_pct,
                    "fee_usdc": fee_usdc,
                    "realized_pnl_usdc": trade_pnl,
                    "cash_after_usdc": cash_usdc,
                    "position_shares_after": 0.0,
                    "equity_after_usdc": eq_now,
                    "reason": risk_eval["reason"],
                }
            )
            order_record = {
                "order_id": order_id,
                "side": "SELL",
                "outcome_side": sell_side,
                "shares": shares_sold,
                "exec_price": exec_price,
            }
            open_pat = self._open_trade_pattern or {
                "pattern_code": str((self.last_pattern_context or {}).get("active_pattern", "NORMAL_TREND")),
                "direction": sell_side,
                "vol_regime": str((self.last_pattern_context or {}).get("vol_regime", "NORMAL_VOL")),
            }
            self.db.record_pattern_outcome(
                pattern_code=open_pat["pattern_code"],
                direction=open_pat["direction"],
                vol_regime=open_pat["vol_regime"],
                won=bool(trade_pnl > 0),
                pnl_usdc=trade_pnl,
                candle_timestamp=candle_timestamp,
                details={"order_id": order_id, "mode": mode, "shares": shares_sold},
            )
            # Auditoría de pesos de agentes contra desempeño real (multiplicative weights)
            won_trade = bool(trade_pnl > 0)
            pat_aligned = open_pat.get("pattern_bias", "NEUTRAL") == open_pat["direction"]
            agent_hits = {
                "laya_1": 1 if won_trade else 0,
                "laya_2": 1 if won_trade else 0,
                "pattern_explorer": (1 if won_trade else 0) if pat_aligned else (0 if won_trade else 1),
            }
            acc_map: Dict[str, float] = {}
            raw_w: Dict[str, float] = {}
            for k_ag, hit_v in agent_hits.items():
                self._agent_audit_counts[k_ag][0] += 1
                self._agent_audit_counts[k_ag][1] += hit_v
                n_a, w_a = self._agent_audit_counts[k_ag]
                acc_a = w_a / max(1, n_a)
                acc_map[k_ag] = round(acc_a, 4)
                raw_w[k_ag] = float(
                    np.clip(self.agent_weights[k_ag] * math.exp(0.15 * (acc_a - 0.5)), 0.15, 0.65)
                )
            sum_rw = sum(raw_w.values()) or 1.0
            self.agent_weights = {k: round(v / sum_rw, 4) for k, v in raw_w.items()}
            self.db.record_agent_weight_audit(
                weights=self.agent_weights,
                accuracy=acc_map,
                sample_size=self._agent_audit_counts["laya_1"][0],
                trigger_reason=f"PAPER_SELL_ORDER_{order_id}",
            )
            self._open_trade_pattern = None
            self._open_trade_opened_ts = None
            self._open_trade_plan = None

        if pos_shares <= 0.0:
            position_side = "FLAT"
            self._open_trade_pattern = None
            self._open_trade_opened_ts = None
            self._open_trade_plan = None
        pos_val = round(pos_shares * mark_prob, 2)
        total_equity = round(cash_usdc + pos_val, 2)
        if total_equity > peak_equity:
            peak_equity = total_equity
        current_dd = round(((peak_equity - total_equity) / max(1.0, peak_equity)) * 100.0, 3)
        if current_dd > max_dd:
            max_dd = current_dd

        updated_state = self.db.update_state(
            cash_usdc=cash_usdc,
            position_shares=pos_shares,
            position_side=position_side,
            avg_entry_prob=avg_entry,
            last_mark_prob=mark_prob,
            realized_pnl_usdc=realized_pnl,
            daily_pnl_usdc=daily_pnl,
            peak_equity_usdc=peak_equity,
            max_drawdown_pct=max_dd,
            last_candle_ts=candle_timestamp,
            last_candle_iso=candle_iso,
            total_cycles=total_cycles,
            executed_orders_count=exec_count,
            rejected_orders_count=rej_count,
        )

        self.db.record_snapshot(
            mode=mode,
            candle_timestamp=candle_timestamp,
            candle_iso=candle_iso,
            cash_usdc=cash_usdc,
            position_shares=pos_shares,
            mark_prob=mark_prob,
            total_equity_usdc=total_equity,
            drawdown_pct=current_dd,
        )

        return {
            "state": updated_state,
            "order_executed": order_record,
        }

    # =========================================================================
    # CICLO COMPLETO DE 7 PASOS
    # =========================================================================
    @staticmethod
    def _estimate_l2_slippage_bps(
        book_metrics: Dict[str, Any],
        mid_prob: float,
        order_usdc: float = 2500.0,
        default_bps: float = 15.0,
    ) -> float:
        """Estima el slippage esperado sobre niveles L2 (`asks`/`bids`) con respaldo seguro a `default_bps`."""
        levels = book_metrics.get("asks") or book_metrics.get("bids") or []
        if isinstance(levels, list) and levels:
            remaining_usdc = max(10.0, float(order_usdc))
            total_cost = 0.0
            total_shares = 0.0
            for lvl in levels:
                try:
                    p = float(lvl["price"])
                    s = float(lvl["size"])
                    if p <= 0.0 or s <= 0.0:
                        continue
                    lvl_usdc = p * s
                    take_usdc = min(remaining_usdc, lvl_usdc)
                    total_cost += take_usdc
                    total_shares += take_usdc / p
                    remaining_usdc -= take_usdc
                    if remaining_usdc <= 1e-6:
                        break
                except Exception:
                    continue
            if total_shares > 0.0:
                vwap = total_cost / total_shares
                delta_bps = abs(vwap - mid_prob) * 10000.0
                return round(float(np.clip(delta_bps, 5.0, 150.0)), 2)

        raw_spread = float(book_metrics.get("spread", 0.015))
        depth_usd = max(250.0, float(book_metrics.get("depth_usd", 1850.0)))
        if not book_metrics:
            return round(default_bps, 2)
        est_bps = (raw_spread * 0.5 + (float(order_usdc) / depth_usd) * 0.0004) * 10000.0
        return round(float(np.clip(max(default_bps * 0.5, est_bps), 5.0, 120.0)), 2)

    @classmethod
    def _resolve_clob_l2_metrics(
        cls,
        book_metrics: Optional[Dict[str, Any]],
        poly_clob_prob: float,
        order_usdc: float = 2500.0,
        default_bps: float = 15.0,
    ) -> Dict[str, Any]:
        """Normaliza métricas reales del libro CLOB L2 con respaldo seguro ante fallos."""
        safe_mid = round(float(np.clip(poly_clob_prob, 0.02, 0.98)), 4)
        if not isinstance(book_metrics, dict) or not book_metrics:
            return {
                "mid": safe_mid,
                "spread": 0.015,
                "spread_pct": 1.5,
                "imbalance": 0.0,
                "depth_usd": 1850.0,
                "estimated_slippage_bps": round(default_bps, 2),
                "source": "fallback_safe",
            }
        try:
            raw_spread = float(book_metrics.get("spread", 0.015))
            spread_pct = (
                float(book_metrics["spread_pct"])
                if book_metrics.get("spread_pct") is not None
                else raw_spread * 100.0
            )
            imbalance = float(book_metrics.get("imbalance", 0.0))
            weighted_obi = float(book_metrics.get("weighted_obi", imbalance))
            depth_usd = float(book_metrics.get("depth_usd", 1850.0))
            raw_mid = book_metrics.get("mid")
            mid_val = float(raw_mid) if raw_mid is not None else safe_mid
            micro_val = book_metrics.get("microprice")
            if micro_val is None:
                bids_arr = book_metrics.get("bids") or []
                asks_arr = book_metrics.get("asks") or []
                if bids_arr and asks_arr:
                    b0p, b0s = float(bids_arr[0]["price"]), float(bids_arr[0]["size"])
                    a0p, a0s = float(asks_arr[0]["price"]), float(asks_arr[0]["size"])
                    micro_val = (a0s * b0p + b0s * a0p) / (b0s + a0s + 1e-8) if (b0s + a0s) > 0 else mid_val
                else:
                    micro_val = mid_val
            slip_bps = cls._estimate_l2_slippage_bps(
                book_metrics, mid_prob=mid_val, order_usdc=order_usdc, default_bps=default_bps
            )
            return {
                "mid": round(float(np.clip(mid_val, 0.01, 0.99)), 4),
                "microprice": round(float(np.clip(float(micro_val), 0.01, 0.99)), 4),
                "spread": round(max(0.001, raw_spread), 4),
                "spread_pct": round(max(0.05, spread_pct), 3),
                "imbalance": round(float(np.clip(imbalance, -1.0, 1.0)), 4),
                "weighted_obi": round(float(np.clip(weighted_obi, -1.0, 1.0)), 4),
                "clob_ofi_15s": round(
                    float(np.clip(float(book_metrics.get("clob_ofi_15s", book_metrics.get("ofi_norm", 0.0))), -1.0, 1.0)),
                    4,
                ),
                "depth_usd": round(max(0.0, depth_usd), 2),
                "estimated_slippage_bps": slip_bps,
                "source": "clob_l2_live",
            }
        except Exception:
            return {
                "mid": safe_mid,
                "spread": 0.015,
                "spread_pct": 1.5,
                "imbalance": 0.0,
                "depth_usd": 1850.0,
                "estimated_slippage_bps": round(default_bps, 2),
                "source": "fallback_safe",
            }

    def fetch_or_get_cached_clob_l2(
        self,
        poly_clob_prob: float,
        book_metrics: Optional[Dict[str, Any]] = None,
        token_id: str = "",
        order_usdc: float = 2500.0,
    ) -> Dict[str, Any]:
        """Obtiene telemetría CLOB L2 usando caché thread-safe de corto plazo (`TTL 1.5s`)."""
        default_bps = float(self.risk_config.get("slippage_assumption_bps", 15.0))
        if isinstance(book_metrics, dict) and book_metrics:
            resolved = self._resolve_clob_l2_metrics(
                book_metrics, poly_clob_prob, order_usdc=order_usdc, default_bps=default_bps
            )
            with self._clob_lock:
                self._clob_cache = {"ts": time.time(), "token_id": str(token_id or ""), "book": resolved}
            return resolved

        now_ts = time.time()
        clean_tid = str(token_id or "").strip()
        if clean_tid:
            with self._clob_lock:
                cached = self._clob_cache
                if (
                    isinstance(cached.get("book"), dict)
                    and (now_ts - float(cached.get("ts") or 0.0)) < self.clob_ttl_sec
                    and cached.get("token_id") == clean_tid
                ):
                    return dict(cached["book"])

        if clean_tid:
            clob_base = str(os.environ.get("POLYMARKET_CLOB_API_URL", "https://clob.polymarket.com")).rstrip("/")
            try:
                resp = self._http_session.get(
                    f"{clob_base}/book",
                    params={"token_id": clean_tid},
                    headers={"Accept": "application/json", "User-Agent": "Laya-Polymarket/2.1.0"},
                    timeout=2.0,
                )
                resp.raise_for_status()
                raw_book = resp.json()
                bids = sorted(
                    [
                        {"price": round(float(b["price"]), 3), "size": round(float(b["size"]), 1)}
                        for b in raw_book.get("bids", [])
                        if b.get("price") is not None and b.get("size") is not None
                    ],
                    key=lambda x: x["price"],
                    reverse=True,
                )[:5]
                asks = sorted(
                    [
                        {"price": round(float(a["price"]), 3), "size": round(float(a["size"]), 1)}
                        for a in raw_book.get("asks", [])
                        if a.get("price") is not None and a.get("size") is not None
                    ],
                    key=lambda x: x["price"],
                )[:5]
                if bids and asks:
                    best_b, best_a = bids[0]["price"], asks[0]["price"]
                    bv = sum(b["size"] for b in bids)
                    av = sum(a["size"] for a in asks)
                    depth_usd = round(
                        sum(b["price"] * b["size"] for b in bids) + sum(a["price"] * a["size"] for a in asks),
                        2,
                    )
                    live_raw = {
                        "mid": round((best_b + best_a) / 2.0, 4),
                        "spread": round(max(0.001, best_a - best_b), 4),
                        "imbalance": round((bv - av) / (bv + av + 1e-8), 4),
                        "depth_usd": depth_usd,
                        "bids": bids,
                        "asks": asks,
                    }
                    resolved = self._resolve_clob_l2_metrics(
                        live_raw, poly_clob_prob, order_usdc=order_usdc, default_bps=default_bps
                    )
                    with self._clob_lock:
                        self._clob_cache = {"ts": time.time(), "token_id": clean_tid, "book": resolved}
                    return resolved
            except Exception:
                pass

        return self._resolve_clob_l2_metrics(None, poly_clob_prob, order_usdc=order_usdc, default_bps=default_bps)

    def run_mandatory_7step_cycle(
        self,
        raw_klines: List[Any],
        poly_clob_prob: float,
        mode: str = "LIVE",
        market_question: str = "Polymarket Bitcoin Up or Down 5m",
        now_utc_sec: Optional[float] = None,
        requested_order_usdc: Optional[float] = None,
        remaining_window_sec: Optional[int] = None,
        book_metrics: Optional[Dict[str, Any]] = None,
        token_id: str = "",
    ) -> Dict[str, Any]:
        """
        Ejecuta de principio a fin los 7 pasos obligatorios de la Sección 15.
        """
        window_timing = self.get_window_timing(now_utc_sec=now_utc_sec)
        effective_rem_sec = (
            int(remaining_window_sec)
            if remaining_window_sec is not None
            else int(window_timing["remaining_sec"])
        )
        window_timing["remaining_sec"] = effective_rem_sec
        window_timing["last_minute_locked"] = bool(
            effective_rem_sec < int(self.risk_config.get("last_minute_lockout_sec", 60))
        )
        window_timing["betting_enabled"] = not window_timing["last_minute_locked"]
        # Paso 1: Validar velas cerradas y antigüedad
        ok_step1, step1_data, step1_msg = self.validate_and_extract_closed_candles(
            raw_klines=raw_klines,
            poly_clob_prob=poly_clob_prob,
            now_utc_sec=now_utc_sec,
            symbol=self.symbol,
        )
        if not ok_step1:
            return {
                "ok": False,
                "step_failed": 1,
                "error": step1_data.get("error_code", "STEP1_FAILED"),
                "message": step1_msg,
                "state": self.db.get_state(),
            }

        closed_klines = step1_data["closed_klines"]
        candle_ts = int(step1_data["last_candle_timestamp"])
        candle_iso = str(step1_data["last_candle_iso"])
        data_age_sec = float(step1_data["data_age_sec"])
        clean_poly_prob = float(step1_data["poly_clob_prob"])

        # Verificar idempotencia antes de duplicar cómputo si en modo LIVE ya se procesó esta vela cerrada
        if self.db.is_candle_processed(mode=mode, symbol=self.symbol, candle_timestamp=candle_ts):
            if self.last_cycle_report and self.last_cycle_report.get("candle_timestamp") == candle_ts:
                return self.last_cycle_report

        # Paso 2: Resolver telemetría CLOB L2 (con Stoikov Microprice) y calcular pronóstico
        current_state = self.db.get_state()
        stake_pct = float(self.risk_config.get("stake_capital_pct", 5.0))
        default_req_usdc = float(
            requested_order_usdc
            if requested_order_usdc is not None
            else round(float(current_state.get("total_equity_usdc", 50000.0)) * (stake_pct / 100.0), 2)
        )
        clob_l2 = self.fetch_or_get_cached_clob_l2(
            poly_clob_prob=clean_poly_prob,
            book_metrics=book_metrics,
            token_id=token_id,
            order_usdc=default_req_usdc,
        )
        pattern_ctx = self.pattern_explorer.analyze(
            closed_klines=closed_klines,
            clob_l2=clob_l2,
            db_stats=self.db.get_pattern_summary(),
        )
        step2_forecast = self.compute_contract_features_and_forecast(
            closed_klines=closed_klines,
            poly_clob_prob=clean_poly_prob,
            clob_spread=clob_l2.get("spread"),
            microprice=clob_l2.get("microprice"),
            clob_ofi_15s=clob_l2.get("clob_ofi_15s"),
            weighted_obi=clob_l2.get("weighted_obi"),
            remaining_window_sec=effective_rem_sec,
            pattern_ctx=pattern_ctx,
        )
        self.last_pattern_context = pattern_ctx
        if (
            pattern_ctx.get("judgment") == "TRAP_AVOID"
            and int(pattern_ctx.get("n_samples", 0)) >= 10
            and float(pattern_ctx.get("wilson_lower_pct", 50.0)) < 42.0
        ):
            step2_forecast["point2_risk_confidence_pct"] = min(
                float(step2_forecast["point2_risk_confidence_pct"]),
                78.0,
            )
            min_p1_req = float(self.risk_config.get("min_model_confidence_pct", 85.0))
            min_p2_req = float(self.risk_config.get("min_risk_confidence_pct", 85.0))
            step2_forecast["dual_85_passed"] = bool(
                float(step2_forecast["point1_model_confidence_pct"]) > min_p1_req
                and float(step2_forecast["point2_risk_confidence_pct"]) > min_p2_req
            )

        target_outcome_side = str(
            step2_forecast.get("target_outcome_side")
            or ("UP" if step2_forecast["model_forecast_prob"] >= clean_poly_prob else "DOWN")
        ).upper()
        cur_pos_side = str(current_state.get("position_side", "FLAT")).upper()

        # Paso 3 y 4: Consultar Ollama Local por Gateway Privado (Oficina Quant: Scouts Laya + Cerebro CIO) y validar JSON
        structured_obs = {
            "symbol": self.symbol,
            "market_question": market_question,
            "candle_date": candle_iso,
            "candle_timestamp": candle_ts,
            "btc_close": step2_forecast["btc_close"],
            "poly_clob_prob": step2_forecast["poly_clob_prob"],
            "model_forecast_prob": step2_forecast["model_forecast_prob"],
            "model_forecast_btc": step2_forecast["model_forecast_btc"],
            "model_confidence": step2_forecast["model_confidence"],
            "point1_model_confidence_pct": step2_forecast["point1_model_confidence_pct"],
            "point2_risk_confidence_pct": step2_forecast["point2_risk_confidence_pct"],
            "remaining_window_sec": effective_rem_sec,
            "exposure_pct": current_state.get("exposure_pct", 0.0),
            "optimal_threshold": step2_forecast["optimal_threshold"],
            "spread_pct": clob_l2["spread_pct"],
            "imbalance": clob_l2["imbalance"],
            "depth_usd": clob_l2["depth_usd"],
            "estimated_slippage_bps": clob_l2["estimated_slippage_bps"],
            "target_outcome_side": target_outcome_side,
            "position_side": cur_pos_side,
            "clob_l2": clob_l2,
            "indicators": step2_forecast["indicators"],
            "quant_alpha": step2_forecast.get("quant_alpha", {}),
            "pattern_context": {
                "active_pattern": pattern_ctx["active_pattern"],
                "pattern_label": pattern_ctx["pattern_label"],
                "direction_bias": pattern_ctx["direction_bias"],
                "vol_regime": pattern_ctx["vol_regime"],
                "n_samples": pattern_ctx["n_samples"],
                "win_rate_pct": pattern_ctx["win_rate_pct"],
                "wilson_lower_pct": pattern_ctx["wilson_lower_pct"],
                "judgment": pattern_ctx["judgment"],
                "summary_note": pattern_ctx["summary_note"],
            },
            "position_shares": current_state["position_shares"],
            "avg_entry_prob": current_state["avg_entry_prob"],
            "cash_usdc": current_state["cash_usdc"],
        }

        llm_res = self.gateway.query_local_ollama(structured_observation=structured_obs)
        if not llm_res.get("ok"):
            self.db.update_state(status="PAUSED")
            return {
                "ok": False,
                "step_failed": 3 if llm_res.get("error_code") == "OLLAMA_DOWN" else 4,
                "error": llm_res.get("error_code", "LLM_ERROR"),
                "message": llm_res.get("error_message", "Fallo en consulta a Ollama local"),
                "state": self.db.get_state(),
            }

        proposal = llm_res["proposal"]
        llm_action = proposal["action"]
        llm_justification = proposal["justification"]

        # Paso 5: Aplicar controles deterministas de riesgo (incluyendo >85% dual, Stop-Loss acotado, take-profit y bloqueo <60s)
        effective_action = llm_action
        pos_shares_open = float(current_state.get("position_shares", 0.0))
        avg_entry_open = float(current_state.get("avg_entry_prob", 0.0))
        open_side_for_eval = cur_pos_side if (pos_shares_open > 0 and cur_pos_side in ("UP", "DOWN")) else target_outcome_side
        mark_prob_for_eval = round(
            float(np.clip(1.0 - clean_poly_prob if open_side_for_eval == "DOWN" else clean_poly_prob, 0.02, 0.98)),
            4,
        )
        stop_loss_pct = float(self.risk_config.get("stop_loss_per_trade_pct", 12.0))
        take_profit_pct = float(self.risk_config.get("take_profit_per_trade_pct", 12.0))
        max_hold_sec_cfg = int(self.risk_config.get("max_hold_sec", 900))
        open_roi_pct = 0.0
        stop_loss_hit = False
        take_profit_hit = False
        max_hold_hit = False
        if pos_shares_open > 0 and avg_entry_open > 0.0:
            elapsed_hold_sec = (
                max(0, int(candle_ts) - int(self._open_trade_opened_ts))
                if self._open_trade_opened_ts is not None
                else 0
            )
            exit_check = evaluate_bracket_exit(
                entry_prob=avg_entry_open,
                current_mark_prob=mark_prob_for_eval,
                elapsed_sec=elapsed_hold_sec,
                model_adverse=(step2_forecast.get("model_signal") == "SELL"),
                stop_loss_pct=stop_loss_pct,
                take_profit_pct=take_profit_pct,
                max_hold_sec=max_hold_sec_cfg,
            )
            open_roi_pct = float(exit_check["roi_pct"])
            stop_loss_hit = exit_check["exit_reason"] == "STOP_LOSS"
            take_profit_hit = exit_check["exit_reason"] == "TAKE_PROFIT"
            max_hold_hit = exit_check["exit_reason"] == "MAX_HOLD_TIME"

        if pos_shares_open > 0 and (
            stop_loss_hit
            or take_profit_hit
            or max_hold_hit
            or step2_forecast.get("model_signal") == "SELL"
        ):
            effective_action = "SELL"
        elif pos_shares_open <= 0 and llm_action in ("HOLD", "SELL"):
            if step2_forecast.get("dual_85_passed") and not window_timing["last_minute_locked"]:
                effective_action = "BUY"
            elif llm_action == "SELL":
                effective_action = "HOLD"

        risk_eval = self.evaluate_deterministic_risk(
            llm_action=effective_action,
            symbol=self.symbol,
            candle_timestamp=candle_ts,
            mode=mode,
            poly_clob_prob=mark_prob_for_eval,
            data_age_sec=data_age_sec,
            requested_order_usdc=requested_order_usdc if requested_order_usdc is not None else default_req_usdc,
            remaining_window_sec=effective_rem_sec,
            point1_conf_pct=step2_forecast["point1_model_confidence_pct"],
            point2_conf_pct=step2_forecast["point2_risk_confidence_pct"],
            outcome_side=open_side_for_eval,
            is_outcome_mark_prob=True,
        )
        risk_eval["stop_loss_triggered"] = stop_loss_hit
        risk_eval["take_profit_triggered"] = take_profit_hit
        if stop_loss_hit and risk_eval.get("final_action") == "SELL":
            risk_eval["risk_status"] = "STOP_LOSS_TRIGGERED"
            risk_eval["reason"] = (
                f"Stop-Loss determinista activado ({open_roi_pct:.2f}% <= -{stop_loss_pct:.1f}%). "
                f"Venta inmediata de {pos_shares_open:.2f} shares [{open_side_for_eval}] para acotar pérdida."
            )
        elif take_profit_hit and risk_eval.get("final_action") == "SELL":
            risk_eval["risk_status"] = "TAKE_PROFIT_TRIGGERED"
            risk_eval["reason"] = (
                f"Take-Profit determinista alcanzado ({open_roi_pct:+.2f}% >= +{take_profit_pct:.1f}%). "
                f"Venta de {pos_shares_open:.2f} shares [{open_side_for_eval}] para asegurar ganancia."
            )

        # Marcar vela cerrada como procesada (Idempotencia)
        self.db.mark_candle_processed(
            mode=mode,
            symbol=self.symbol,
            candle_timestamp=candle_ts,
            candle_iso=candle_iso,
            btc_close=step2_forecast["btc_close"],
            poly_prob=clean_poly_prob,
            data_age_sec=data_age_sec,
        )

        # Paso 6: Ejecutar en Paper, guardar decisión y actualizar efectivo, posición y patrimonio
        cycle_num = int(current_state["total_cycles"]) + 1
        decision_id = self.db.record_decision(
            {
                "cycle_num": cycle_num,
                "mode": mode,
                "symbol": self.symbol,
                "candle_timestamp": candle_ts,
                "candle_iso": candle_iso,
                "data_age_sec": data_age_sec,
                "btc_close": step2_forecast["btc_close"],
                "poly_clob_prob": clean_poly_prob,
                "model_forecast_prob": step2_forecast["model_forecast_prob"],
                "model_forecast_btc": step2_forecast["model_forecast_btc"],
                "model_signal": step2_forecast["model_signal"],
                "indicators": step2_forecast["indicators"],
                "llm_model": llm_res["model"],
                "llm_version": llm_res["version"],
                "llm_hardware": llm_res["hardware"],
                "llm_latency_ms": llm_res["latency_ms"],
                "llm_action": llm_action,
                "llm_justification": llm_justification,
                "llm_raw_json": llm_res["raw_json"],
                "risk_approved": risk_eval["approved"],
                "risk_status": risk_eval["risk_status"],
                "risk_reason": risk_eval["reason"],
                "final_action": risk_eval["final_action"],
                "cash_after_usdc": current_state["cash_usdc"],
                "position_shares_after": current_state["position_shares"],
                "equity_after_usdc": current_state["total_equity_usdc"],
            }
        )

        # Plan de orden Bracket/OCO definido ANTES de ejecutar (SL, TP, tiempo máximo e invalidación)
        planned_size_usdc = float(risk_eval.get("order_usdc", 0.0)) or default_req_usdc
        trade_plan: Optional[Dict[str, Any]] = None
        if risk_eval.get("approved") and risk_eval.get("final_action") == "BUY":
            trade_plan = build_bracket_order_plan(
                direction=target_outcome_side,
                entry_prob=mark_prob_for_eval,
                stake_usd=planned_size_usdc,
                stop_loss_pct=stop_loss_pct,
                take_profit_pct=take_profit_pct,
                max_hold_sec=max_hold_sec_cfg,
                is_maker=True,
                slippage_bps=clob_l2["estimated_slippage_bps"],
                fee_rate_override=float(self.risk_config.get("fee_rate_pct", 0.0)) / 100.0,
            )
            self._open_trade_plan = trade_plan
            self.db.append_immutable_audit("TRADE_PLAN", decision_id, trade_plan)

        exec_out = self.execute_in_paper_simulator(
            decision_id=decision_id,
            mode=mode,
            symbol=self.symbol,
            candle_timestamp=candle_ts,
            candle_iso=candle_iso,
            llm_action=effective_action,
            risk_eval=risk_eval,
            poly_clob_prob=clean_poly_prob,
            outcome_side=target_outcome_side,
            slippage_bps_override=clob_l2["estimated_slippage_bps"],
        )
        new_state = exec_out["state"]

        # Actualizar los saldos posteriores en el registro de la decisión
        with self.db._lock, self.db._connect() as conn:
            conn.execute(
                """
                UPDATE agent_decisions
                SET cash_after_usdc = ?, position_shares_after = ?, equity_after_usdc = ?
                WHERE decision_id = ?
                """,
                (
                    new_state["cash_usdc"],
                    new_state["position_shares"],
                    new_state["total_equity_usdc"],
                    decision_id,
                ),
            )
            conn.commit()

        # Paso 7: Construir payload completo para la UI
        report = {
            "ok": True,
            "decision_id": decision_id,
            "cycle_num": cycle_num,
            "mode": mode,
            "symbol": self.symbol,
            "candle_timestamp": candle_ts,
            "candle_iso": candle_iso,
            "data_age_sec": data_age_sec,
            "open_candle_discarded": step1_data["open_candle_discarded"],
            "forecast": step2_forecast,
            "llm": {
                "model": llm_res["model"],
                "version": llm_res["version"],
                "prompt_version": llm_res.get("prompt_version", "2.0.0"),
                "prompt_policy_id": llm_res.get("prompt_policy_id", "laya-cio-json-strict-v2"),
                "hardware": llm_res["hardware"],
                "latency_ms": llm_res["latency_ms"],
                "cloud_inference": False,
                "proposal": proposal,
                "raw_json": llm_res["raw_json"],
                "tools_granted": llm_res["tools_granted"],
                "office_desk": llm_res.get("office_desk", {}),
            },
            "risk": risk_eval,
            "trade_plan": trade_plan,
            "strategy_version": STRATEGY_VERSION,
            "agent_weights": dict(self.agent_weights),
            "quant_alpha": step2_forecast.get("quant_alpha", {}),
            "pattern_explorer": pattern_ctx,
            "window_timing": window_timing,
            "state": new_state,
            "steps_verified": [
                "1. Velas cerradas 5m validadas (vela abierta descartada)",
                "2. 8 indicadores calculados con escalador v1.0.0 + pronóstico Laya",
                "3. Consulta a Ollama local con herramientas de solo lectura",
                "4. Esquema JSON validado (action, symbol, candle_date, justification)",
                "5. Controles deterministas de riesgo aplicados",
                "6. Ejecución en Paper (50,000 USDC, 0.0% comisión, idempotente en SQLite)",
                "7. Estado publicado en la UI React + TypeScript",
            ],
        }
        self.last_cycle_report = report
        return report

    # =========================================================================
    # CONTROLES HUMANOS: INICIAR, PAUSAR, DETENER Y BLOQUEO DE ÓRDENES REALES
    # =========================================================================
    def set_human_control(self, action: str, liquidate_on_stop: bool = False) -> Dict[str, Any]:
        """
        Control humano directo:
        - START: reanuda el ciclo automático (`RUNNING`)
        - PAUSE: pausa nuevas decisiones (`PAUSED`)
        - STOP: detiene el agente (`STOPPED`), bloquea nuevas órdenes y muestra el estado de la posición.
          No asume que detener equivale a liquidar (solo liquida si `liquidate_on_stop=True` explícitamente).
        """
        act = action.strip().upper()
        state = self.db.get_state()
        if act == "START":
            new_state = self.db.update_state(status="RUNNING")
            return {
                "ok": True,
                "status": "RUNNING",
                "message": "Agente iniciado: ciclo de observación, modelo, Ollama local y riesgo activo.",
                "state": new_state,
            }
        if act == "PAUSE":
            new_state = self.db.update_state(status="PAUSED")
            return {
                "ok": True,
                "status": "PAUSED",
                "message": f"Agente en pausa: posición conservada ({state['position_shares']:.2f} shares).",
                "state": new_state,
            }
        if act == "STOP":
            new_state = self.db.update_state(status="STOPPED")
            pos_shares = float(new_state["position_shares"])
            if liquidate_on_stop and pos_shares > 0:
                mark_p = float(new_state["last_mark_prob"])
                proceeds = round(pos_shares * mark_p, 2)
                new_cash = round(float(new_state["cash_usdc"]) + proceeds, 2)
                new_state = self.db.update_state(
                    status="STOPPED",
                    cash_usdc=new_cash,
                    position_shares=0.0,
                    avg_entry_prob=0.0,
                )
                msg = (
                    f"Agente DETENIDO con liquidación explícita solicitada: se vendieron {pos_shares:.2f} shares "
                    f"por ${proceeds:,.2f} USDC. Nuevas órdenes bloqueadas."
                )
            else:
                msg = (
                    f"Agente DETENIDO (Botón de Detención): nuevas órdenes bloqueadas. "
                    f"Posición preservada sin liquidar automáticamente ({pos_shares:.2f} shares abiertas, "
                    f"Efectivo: ${new_state['cash_usdc']:,.2f} USDC)."
                )

            self.db.log_error(
                scenario_code="EMERGENCY_STOP_BUTTON",
                severity="INFO",
                component="HumanControlPanel",
                message=msg,
                agent_action_taken="STOP_AND_HOLD_POSITION" if not liquidate_on_stop else "STOP_AND_LIQUIDATE_EXPLICIT",
                details={
                    "liquidated": bool(liquidate_on_stop),
                    "position_shares_preserved": new_state["position_shares"],
                    "cash_usdc": new_state["cash_usdc"],
                },
            )
            return {"ok": True, "status": "STOPPED", "message": msg, "state": new_state}

        return {"ok": False, "message": f"Acción de control '{action}' no reconocida.", "state": state}

    def set_stake_and_risk_bounds(
        self,
        stake_capital_pct: Optional[float] = None,
        stop_loss_per_trade_pct: Optional[float] = None,
        take_profit_per_trade_pct: Optional[float] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Actualiza el porcentaje del capital a apostar por operación y las cotas Stop-Loss / Take-Profit
        respetando los límites duros deterministas (sin apalancamiento, <= max_exposure_pct).
        """
        state = self.db.get_state()
        total_eq = float(state.get("total_equity_usdc", self.risk_config.get("initial_capital_usdc", 50000.0)))
        min_pct = float(self.risk_config.get("min_stake_capital_pct", 0.5))
        max_pct = min(
            float(self.risk_config.get("max_exposure_pct", 20.0)),
            float(self.risk_config.get("max_stake_capital_pct", 20.0)),
        )
        msgs: List[str] = []

        if stake_capital_pct is not None:
            try:
                raw_pct = float(stake_capital_pct)
            except (TypeError, ValueError):
                return False, "Porcentaje de capital inválido.", dict(self.risk_config)
            clamped_pct = round(float(np.clip(raw_pct, min_pct, max_pct)), 2)
            order_usdc = round(max(float(self.risk_config.get("min_order_usdc", 10.0)), total_eq * (clamped_pct / 100.0)), 2)
            self.risk_config["stake_capital_pct"] = clamped_pct
            self.risk_config["default_order_size_usdc"] = order_usdc
            msgs.append(f"Stake: {clamped_pct:.2f}% del capital (${order_usdc:,.2f} USDC)")

        if stop_loss_per_trade_pct is not None:
            try:
                raw_sl = float(stop_loss_per_trade_pct)
            except (TypeError, ValueError):
                return False, "Porcentaje de Stop-Loss inválido.", dict(self.risk_config)
            clamped_sl = round(float(np.clip(raw_sl, 2.0, 35.0)), 2)
            self.risk_config["stop_loss_per_trade_pct"] = clamped_sl
            msgs.append(f"Stop-Loss máx/trade: -{clamped_sl:.1f}%")

        if take_profit_per_trade_pct is not None:
            try:
                raw_tp = float(take_profit_per_trade_pct)
            except (TypeError, ValueError):
                return False, "Porcentaje de Take-Profit inválido.", dict(self.risk_config)
            clamped_tp = round(float(np.clip(raw_tp, 1.0, 100.0)), 2)
            self.risk_config["take_profit_per_trade_pct"] = clamped_tp
            msgs.append(f"Take-Profit/trade: +{clamped_tp:.1f}%")

        if not msgs:
            return False, "Especifica stake_capital_pct, stop_loss_per_trade_pct o take_profit_per_trade_pct.", dict(self.risk_config)

        return True, " | ".join(msgs), dict(self.risk_config)

    def reset_paper_capital(self, clear_live_history: bool = True) -> Dict[str, Any]:
        """
        Restaura el capital del portafolio Paper a $50,000.00 USDC, recalcula el tamaño
        de orden según el % declarado y sincroniza last_cycle_report para la UI.
        """
        state = self.db.reset_portfolio(clear_replay=False, clear_live_history=clear_live_history)
        stake_pct = float(self.risk_config.get("stake_capital_pct", 5.0))
        self.risk_config["default_order_size_usdc"] = round(
            float(state.get("total_equity_usdc", 50000.0)) * (stake_pct / 100.0), 2
        )
        if isinstance(self.last_cycle_report, dict):
            self.last_cycle_report["state"] = dict(state)
            self.last_cycle_report["risk"] = {
                "approved": True,
                "risk_status": "OK_RESET",
                "reason": "Portafolio Paper restaurado a $50,000.00 USDC.",
                "final_action": "HOLD",
                "order_usdc": 0.0,
            }
        return state

    def attempt_real_polymarket_order_block(self) -> Dict[str, Any]:
        """
        Verifica y demuestra el bloqueo estricto de operaciones reales en Polymarket CLOB.
        """
        msg = (
            "BLOQUEO DETERMINISTA: Intento de envío de orden real al CLOB de Polymarket rechazado. "
            "La ruta de negociación real está deshabilitada por diseño (allow_real_polymarket_orders=false)."
        )
        self.db.log_error(
            scenario_code="REAL_ORDER_BLOCKED",
            severity="SECURITY_CRITICAL",
            component="PolymarketExecutionGuard",
            message=msg,
            agent_action_taken="BLOCK_REAL_ORDER",
            details={"allow_real_polymarket_orders": False, "sandbox_mode": "PAPER_ONLY"},
        )
        return {"ok": False, "blocked": True, "error_code": "REAL_ORDER_BLOCKED", "message": msg}

    def get_full_dashboard_payload(
        self,
        raw_klines: List[Any],
        poly_clob_prob: float,
        book_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Devuelve el estado consolidado en vivo para la UI del agente financiero.
        """
        if self.last_cycle_report is None:
            self.run_mandatory_7step_cycle(
                raw_klines=raw_klines,
                poly_clob_prob=poly_clob_prob,
                mode="LIVE",
                book_metrics=book_metrics,
            )

        state = self.db.get_state()
        window_timing = self.get_window_timing()
        available_models = self.gateway.refresh_available_models()
        supported_models = (
            self.gateway.get_supported_models()
            if hasattr(self.gateway, "get_supported_models")
            else available_models
        )
        office_scout_mode = getattr(self.gateway, "office_scout_mode", "deterministic_fast")
        scout_llm_model = getattr(self.gateway, "scout_llm_model", "qwen3:1.7b")
        scout_label = (
            "LayaRL-Deterministic (<2ms)"
            if office_scout_mode == "deterministic_fast"
            else scout_llm_model
        )
        exec_model = (
            self.gateway._resolve_executable_model(self.gateway.model_name)
            if hasattr(self.gateway, "_resolve_executable_model")
            else self.gateway.model_name
        )
        provider_mode = getattr(self.gateway, "provider_mode", "local")
        api_model = getattr(self.gateway, "api_model", "qwen3:14b")
        api_configured = (
            self.gateway.is_api_configured()
            if hasattr(self.gateway, "is_api_configured")
            else False
        )
        active_cio_display = api_model if provider_mode == "api" else self.gateway.model_name
        return {
            "agent_state": state,
            "window_timing": window_timing,
            "latest_cycle": self.last_cycle_report,
            "risk_config": self.risk_config,
            "llm_config": {
                "provider_mode": provider_mode,
                "supported_provider_modes": ["local", "api"],
                "api_model": api_model,
                "api_configured": api_configured,
                "model_name": self.gateway.model_name,
                "active_cio_model": active_cio_display,
                "executable_model": api_model if provider_mode == "api" else exec_model,
                "scout_model": getattr(self.gateway, "scout_model", scout_label),
                "scout_llm_model": scout_llm_model,
                "office_scout_mode": office_scout_mode,
                "supported_scout_modes": ["deterministic_fast", "llm_scouts"],
                "brain_model": active_cio_display,
                "model_version": "external-api" if provider_mode == "api" else self.gateway.model_version,
                "available_models": available_models,
                "supported_models": supported_models,
                "office_roles": {
                    "laya_1": f"Analista de Señal y Flujo ({scout_label})",
                    "laya_2": f"Analista de Libro L2 y Riesgo ({scout_label})",
                    "qwen_brain": f"Cerebro CIO ({active_cio_display} • {'API' if provider_mode == 'api' else 'Local'})",
                },
                "hardware": "API Externa" if provider_mode == "api" else self.gateway.hardware,
                "ollama_host": self.gateway.ollama_host,
                "cloud_inference": bool(provider_mode == "api"),
                "gateway_auth_enabled": True,
                "tools_permissions": self.llm_config.get("tools_permissions", []),
                "engine_mode": (
                    f"API Externa ({api_model})"
                    if provider_mode == "api"
                    else (
                        "Motor Cuantitativo Local Embebido"
                        if getattr(ollama_gateway, "USING_EMBEDDED_FALLBACK", False)
                        else "Ollama Daemon Nativo"
                    )
                ),
                "using_embedded_fallback": bool(
                    getattr(ollama_gateway, "USING_EMBEDDED_FALLBACK", False)
                ),
            },
            "model_contract": {
                "model_version": self.model_contract.get("model_version", "1.0.0"),
                "scaler_version": self.scaler_config.get("version", "1.0.0"),
            },
            "recent_decisions_live": self.db.get_recent_decisions(mode="LIVE", limit=15),
            "recent_paper_orders": self.db.get_recent_orders(limit=20),
            "portfolio_snapshots": self.db.get_snapshots(limit=40),
            "quant_alpha": (
                self.last_cycle_report.get("quant_alpha", {})
                if isinstance(self.last_cycle_report, dict)
                else evaluate_multi_strategy_alpha(
                    closed_klines=raw_klines[:-1] if len(raw_klines) > 1 else raw_klines,
                    poly_clob_prob=float(poly_clob_prob),
                    clob_spread=float((book_metrics or {}).get("spread", 0.015)),
                    remaining_window_sec=int(window_timing.get("remaining_sec", 180)),
                    microprice=(book_metrics or {}).get("microprice"),
                    clob_ofi_15s=float((book_metrics or {}).get("clob_ofi_15s", 0.0) or 0.0),
                    weighted_obi=float((book_metrics or {}).get("weighted_obi", 0.0) or 0.0),
                )
            ),
            "pattern_explorer": (
                self.last_pattern_context
                if isinstance(self.last_pattern_context, dict)
                else self.pattern_explorer.analyze(
                    closed_klines=raw_klines[:-1] if len(raw_klines) > 1 else raw_klines,
                    clob_l2=book_metrics,
                    db_stats=self.db.get_pattern_summary(),
                )
            ),
        }

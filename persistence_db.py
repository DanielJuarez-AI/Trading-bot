from contextlib import contextmanager
import hashlib
import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "polymarket_agent.db")


class PolymarketSQLitePersistence:
    """
    Persistencia SQLite transaccional para el Agente Financiero de IA en Polymarket.
    Cumple con la Sección 15 y 16 de la rúbrica:
    - Almacena velas cerradas procesadas (idempotencia estricta sin duplicados),
      decisiones del ciclo (modelo + Ollama local), órdenes Paper, costos (0.0%),
      evolución de patrimonio (50,000 USDC iniciales) y bitácora trazable de errores.
    - Al reiniciar el backend, recupera el estado exacto sin duplicar operaciones.
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH, initial_capital: float = 50000.0):
        self.db_path = db_path
        self.initial_capital = float(initial_capital)
        self._lock = threading.RLock()
        self._state_cache: Optional[Dict[str, Any]] = None
        self._processed_candles_cache: set = set()
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA cache_size=-16000;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    status TEXT NOT NULL DEFAULT 'RUNNING',
                    symbol TEXT NOT NULL DEFAULT 'POLY-BTC-5M',
                    cash_usdc REAL NOT NULL DEFAULT 50000.0,
                    position_shares REAL NOT NULL DEFAULT 0.0,
                    avg_entry_prob REAL NOT NULL DEFAULT 0.0,
                    last_mark_prob REAL NOT NULL DEFAULT 0.50,
                    realized_pnl_usdc REAL NOT NULL DEFAULT 0.0,
                    daily_pnl_usdc REAL NOT NULL DEFAULT 0.0,
                    peak_equity_usdc REAL NOT NULL DEFAULT 50000.0,
                    max_drawdown_pct REAL NOT NULL DEFAULT 0.0,
                    last_candle_ts INTEGER NOT NULL DEFAULT 0,
                    last_candle_iso TEXT NOT NULL DEFAULT '',
                    total_cycles INTEGER NOT NULL DEFAULT 0,
                    executed_orders_count INTEGER NOT NULL DEFAULT 0,
                    rejected_orders_count INTEGER NOT NULL DEFAULT 0,
                    restart_recoveries INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS processed_candles (
                    candle_key TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    candle_timestamp INTEGER NOT NULL,
                    candle_iso TEXT NOT NULL,
                    btc_close REAL NOT NULL,
                    poly_prob REAL NOT NULL,
                    data_age_sec REAL NOT NULL,
                    processed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_decisions (
                    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cycle_num INTEGER NOT NULL,
                    mode TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    candle_timestamp INTEGER NOT NULL,
                    candle_iso TEXT NOT NULL,
                    data_age_sec REAL NOT NULL,
                    btc_close REAL NOT NULL,
                    poly_clob_prob REAL NOT NULL,
                    model_forecast_prob REAL NOT NULL,
                    model_forecast_btc REAL NOT NULL,
                    model_signal TEXT NOT NULL,
                    indicators_json TEXT NOT NULL,
                    llm_model TEXT NOT NULL,
                    llm_version TEXT NOT NULL,
                    llm_hardware TEXT NOT NULL,
                    llm_latency_ms REAL NOT NULL,
                    llm_action TEXT NOT NULL,
                    llm_justification TEXT NOT NULL,
                    llm_raw_json TEXT NOT NULL,
                    risk_approved INTEGER NOT NULL,
                    risk_status TEXT NOT NULL,
                    risk_reason TEXT NOT NULL,
                    final_action TEXT NOT NULL,
                    cash_after_usdc REAL NOT NULL,
                    position_shares_after REAL NOT NULL,
                    equity_after_usdc REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS paper_orders (
                    order_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id INTEGER,
                    mode TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    candle_timestamp INTEGER NOT NULL,
                    candle_iso TEXT NOT NULL,
                    side TEXT NOT NULL,
                    status TEXT NOT NULL,
                    requested_usdc REAL NOT NULL,
                    executed_usdc REAL NOT NULL,
                    exec_price_prob REAL NOT NULL,
                    slippage_bps REAL NOT NULL,
                    shares_delta REAL NOT NULL,
                    fee_rate_pct REAL NOT NULL DEFAULT 0.0,
                    fee_usdc REAL NOT NULL DEFAULT 0.0,
                    realized_pnl_usdc REAL NOT NULL DEFAULT 0.0,
                    cash_after_usdc REAL NOT NULL,
                    position_shares_after REAL NOT NULL,
                    equity_after_usdc REAL NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mode TEXT NOT NULL,
                    candle_timestamp INTEGER NOT NULL,
                    candle_iso TEXT NOT NULL,
                    cash_usdc REAL NOT NULL,
                    position_shares REAL NOT NULL,
                    mark_prob REAL NOT NULL,
                    position_value_usdc REAL NOT NULL,
                    total_equity_usdc REAL NOT NULL,
                    net_pnl_usdc REAL NOT NULL,
                    drawdown_pct REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS error_logs (
                    error_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scenario_code TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    component TEXT NOT NULL,
                    message TEXT NOT NULL,
                    retries_attempted INTEGER NOT NULL DEFAULT 0,
                    backoff_schedule TEXT NOT NULL DEFAULT '',
                    agent_action_taken TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pattern_outcomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pattern_code TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    vol_regime TEXT NOT NULL DEFAULT 'NORMAL_VOL',
                    won INTEGER NOT NULL,
                    pnl_usdc REAL NOT NULL DEFAULT 0.0,
                    candle_timestamp INTEGER NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_pattern_outcomes_code
                    ON pattern_outcomes(pattern_code, direction);

                CREATE TABLE IF NOT EXISTS immutable_audit_log (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    ref_id INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_weight_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    weights_json TEXT NOT NULL,
                    accuracy_json TEXT NOT NULL,
                    sample_size INTEGER NOT NULL DEFAULT 0,
                    trigger_reason TEXT NOT NULL DEFAULT 'PERIODIC_AUDIT',
                    created_at TEXT NOT NULL
                );
                """
            )
            cur = conn.execute("SELECT id FROM agent_state WHERE id = 1")
            if cur.fetchone() is None:
                now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                conn.execute(
                    """
                    INSERT INTO agent_state (
                        id, status, symbol, cash_usdc, position_shares, avg_entry_prob,
                        last_mark_prob, realized_pnl_usdc, daily_pnl_usdc, peak_equity_usdc,
                        max_drawdown_pct, last_candle_ts, last_candle_iso, total_cycles,
                        executed_orders_count, rejected_orders_count, restart_recoveries, updated_at
                    ) VALUES (1, 'RUNNING', 'POLY-BTC-5M', ?, 0.0, 0.0, 0.50, 0.0, 0.0, ?, 0.0, 0, '', 0, 0, 0, 0, ?)
                    """,
                    (self.initial_capital, self.initial_capital, now_iso),
                )

            # Migración retrocompatible para soporte UP / DOWN
            state_cols = {row["name"] for row in conn.execute("PRAGMA table_info(agent_state)").fetchall()}
            if "position_side" not in state_cols:
                conn.execute("ALTER TABLE agent_state ADD COLUMN position_side TEXT NOT NULL DEFAULT 'FLAT'")

            order_cols = {row["name"] for row in conn.execute("PRAGMA table_info(paper_orders)").fetchall()}
            if "outcome_side" not in order_cols:
                conn.execute("ALTER TABLE paper_orders ADD COLUMN outcome_side TEXT NOT NULL DEFAULT 'UP'")

            conn.commit()
            rows_keys = conn.execute("SELECT candle_key FROM processed_candles").fetchall()
            self._processed_candles_cache = {str(r["candle_key"]) for r in rows_keys}
            self._state_cache = None

    def _build_state_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d.setdefault("position_side", "FLAT")
        pos_shares = float(d["position_shares"])
        if pos_shares <= 0.0 and str(d.get("position_side", "FLAT")).upper() != "FLAT":
            d["position_side"] = "FLAT"
        pos_val = round(pos_shares * float(d["last_mark_prob"]), 2)
        total_eq = round(float(d["cash_usdc"]) + pos_val, 2)
        d["position_value_usdc"] = pos_val
        d["total_equity_usdc"] = total_eq
        d["net_pnl_usdc"] = round(total_eq - self.initial_capital, 2)
        d["net_return_pct"] = round(((total_eq - self.initial_capital) / self.initial_capital) * 100.0, 3)
        d["exposure_pct"] = round((pos_val / max(1.0, total_eq)) * 100.0, 2)
        return d

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            if self._state_cache is not None:
                return dict(self._state_cache)
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM agent_state WHERE id = 1").fetchone()
                if not row:
                    return {}
                self._state_cache = self._build_state_dict(row)
                return dict(self._state_cache)

    def update_state(self, **kwargs) -> Dict[str, Any]:
        if not kwargs:
            return self.get_state()
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        kwargs["updated_at"] = now_iso
        cols = ", ".join(f"{k} = ?" for k in kwargs.keys())
        vals = list(kwargs.values())
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE agent_state SET {cols} WHERE id = 1", vals)
            conn.commit()
            self._state_cache = None
        return self.get_state()

    def is_candle_processed(self, mode: str, symbol: str, candle_timestamp: int) -> bool:
        key = f"{mode}:{symbol}:{int(candle_timestamp)}"
        with self._lock:
            if key in self._processed_candles_cache:
                return True
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT candle_key FROM processed_candles WHERE candle_key = ?", (key,)
                ).fetchone()
                if row is not None:
                    self._processed_candles_cache.add(key)
                    return True
                return False

    def mark_candle_processed(
        self,
        mode: str,
        symbol: str,
        candle_timestamp: int,
        candle_iso: str,
        btc_close: float,
        poly_prob: float,
        data_age_sec: float,
    ) -> bool:
        key = f"{mode}:{symbol}:{int(candle_timestamp)}"
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock, self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO processed_candles (
                        candle_key, mode, symbol, candle_timestamp, candle_iso,
                        btc_close, poly_prob, data_age_sec, processed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        mode,
                        symbol,
                        int(candle_timestamp),
                        candle_iso,
                        float(btc_close),
                        float(poly_prob),
                        float(data_age_sec),
                        now_iso,
                    ),
                )
                conn.commit()
                self._processed_candles_cache.add(key)
                return True
            except sqlite3.IntegrityError:
                self._processed_candles_cache.add(key)
                return False

    def record_decision(self, payload: Dict[str, Any]) -> int:
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO agent_decisions (
                    cycle_num, mode, symbol, candle_timestamp, candle_iso, data_age_sec,
                    btc_close, poly_clob_prob, model_forecast_prob, model_forecast_btc,
                    model_signal, indicators_json, llm_model, llm_version, llm_hardware,
                    llm_latency_ms, llm_action, llm_justification, llm_raw_json,
                    risk_approved, risk_status, risk_reason, final_action,
                    cash_after_usdc, position_shares_after, equity_after_usdc, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(payload["cycle_num"]),
                    str(payload["mode"]),
                    str(payload["symbol"]),
                    int(payload["candle_timestamp"]),
                    str(payload["candle_iso"]),
                    float(payload["data_age_sec"]),
                    float(payload["btc_close"]),
                    float(payload["poly_clob_prob"]),
                    float(payload["model_forecast_prob"]),
                    float(payload["model_forecast_btc"]),
                    str(payload["model_signal"]),
                    json.dumps(payload.get("indicators", {}), ensure_ascii=False),
                    str(payload["llm_model"]),
                    str(payload["llm_version"]),
                    str(payload["llm_hardware"]),
                    float(payload["llm_latency_ms"]),
                    str(payload["llm_action"]),
                    str(payload["llm_justification"]),
                    str(payload["llm_raw_json"]),
                    1 if payload.get("risk_approved") else 0,
                    str(payload["risk_status"]),
                    str(payload["risk_reason"]),
                    str(payload["final_action"]),
                    float(payload["cash_after_usdc"]),
                    float(payload["position_shares_after"]),
                    float(payload["equity_after_usdc"]),
                    now_iso,
                ),
            )
            dec_id = int(cur.lastrowid)
            self._append_immutable_audit_tx(
                conn,
                event_type="DECISION",
                ref_id=dec_id,
                payload={
                    "cycle_num": int(payload["cycle_num"]),
                    "mode": str(payload["mode"]),
                    "symbol": str(payload["symbol"]),
                    "candle_iso": str(payload["candle_iso"]),
                    "btc_close": float(payload["btc_close"]),
                    "poly_clob_prob": float(payload["poly_clob_prob"]),
                    "model_forecast_prob": float(payload["model_forecast_prob"]),
                    "llm_action": str(payload["llm_action"]),
                    "final_action": str(payload["final_action"]),
                    "risk_status": str(payload["risk_status"]),
                    "risk_approved": bool(payload.get("risk_approved")),
                },
                now_iso=now_iso,
            )
            conn.commit()
            return dec_id

    def record_paper_order(self, payload: Dict[str, Any]) -> int:
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO paper_orders (
                    decision_id, mode, symbol, candle_timestamp, candle_iso,
                    side, outcome_side, status, requested_usdc, executed_usdc, exec_price_prob,
                    slippage_bps, shares_delta, fee_rate_pct, fee_usdc,
                    realized_pnl_usdc, cash_after_usdc, position_shares_after,
                    equity_after_usdc, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload.get("decision_id"),
                    str(payload["mode"]),
                    str(payload["symbol"]),
                    int(payload["candle_timestamp"]),
                    str(payload["candle_iso"]),
                    str(payload["side"]),
                    str(payload.get("outcome_side", "UP")),
                    str(payload["status"]),
                    float(payload["requested_usdc"]),
                    float(payload["executed_usdc"]),
                    float(payload["exec_price_prob"]),
                    float(payload.get("slippage_bps", 15.0)),
                    float(payload["shares_delta"]),
                    float(payload.get("fee_rate_pct", 0.0)),
                    float(payload.get("fee_usdc", 0.0)),
                    float(payload.get("realized_pnl_usdc", 0.0)),
                    float(payload["cash_after_usdc"]),
                    float(payload["position_shares_after"]),
                    float(payload["equity_after_usdc"]),
                    str(payload["reason"]),
                    now_iso,
                ),
            )
            ord_id = int(cur.lastrowid)
            self._append_immutable_audit_tx(
                conn,
                event_type="PAPER_ORDER",
                ref_id=ord_id,
                payload={
                    "decision_id": payload.get("decision_id"),
                    "mode": str(payload["mode"]),
                    "side": str(payload["side"]),
                    "outcome_side": str(payload.get("outcome_side", "UP")),
                    "status": str(payload["status"]),
                    "executed_usdc": float(payload["executed_usdc"]),
                    "exec_price_prob": float(payload["exec_price_prob"]),
                    "shares_delta": float(payload["shares_delta"]),
                    "realized_pnl_usdc": float(payload.get("realized_pnl_usdc", 0.0)),
                },
                now_iso=now_iso,
            )
            conn.commit()
            return ord_id

    def record_snapshot(
        self,
        mode: str,
        candle_timestamp: int,
        candle_iso: str,
        cash_usdc: float,
        position_shares: float,
        mark_prob: float,
        total_equity_usdc: float,
        drawdown_pct: float,
    ) -> None:
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        pos_val = round(position_shares * mark_prob, 2)
        net_pnl = round(total_equity_usdc - self.initial_capital, 2)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO portfolio_snapshots (
                    mode, candle_timestamp, candle_iso, cash_usdc, position_shares,
                    mark_prob, position_value_usdc, total_equity_usdc, net_pnl_usdc,
                    drawdown_pct, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mode,
                    int(candle_timestamp),
                    candle_iso,
                    round(cash_usdc, 2),
                    round(position_shares, 2),
                    round(mark_prob, 4),
                    pos_val,
                    round(total_equity_usdc, 2),
                    net_pnl,
                    round(drawdown_pct, 3),
                    now_iso,
                ),
            )
            conn.commit()

    def log_error(
        self,
        scenario_code: str,
        severity: str,
        component: str,
        message: str,
        retries_attempted: int = 0,
        backoff_schedule: str = "",
        agent_action_taken: str = "PAUSE_DECISIONS",
        details: Optional[Dict[str, Any]] = None,
    ) -> int:
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO error_logs (
                    scenario_code, severity, component, message,
                    retries_attempted, backoff_schedule, agent_action_taken,
                    details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scenario_code,
                    severity,
                    component,
                    message,
                    int(retries_attempted),
                    backoff_schedule,
                    agent_action_taken,
                    json.dumps(details or {}, ensure_ascii=False),
                    now_iso,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_recent_decisions(self, mode: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if mode:
                rows = conn.execute(
                    "SELECT * FROM agent_decisions WHERE mode = ? ORDER BY decision_id DESC LIMIT ?",
                    (mode, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM agent_decisions ORDER BY decision_id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                try:
                    d["indicators"] = json.loads(d.get("indicators_json") or "{}")
                except Exception:
                    d["indicators"] = {}
                out.append(d)
            return out

    def get_recent_orders(self, mode: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if mode:
                rows = conn.execute(
                    "SELECT * FROM paper_orders WHERE mode = ? ORDER BY order_id DESC LIMIT ?",
                    (mode, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM paper_orders ORDER BY order_id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_recent_errors(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM error_logs ORDER BY error_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                try:
                    d["details"] = json.loads(d.get("details_json") or "{}")
                except Exception:
                    d["details"] = {}
                out.append(d)
            return out

    def get_snapshots(self, mode: Optional[str] = None, limit: int = 60) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if mode:
                rows = conn.execute(
                    "SELECT * FROM portfolio_snapshots WHERE mode = ? ORDER BY snapshot_id DESC LIMIT ?",
                    (mode, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM portfolio_snapshots ORDER BY snapshot_id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return list(reversed([dict(r) for r in rows]))

    def reset_portfolio(self, clear_replay: bool = False, clear_live_history: bool = False) -> Dict[str, Any]:
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        extra_set = (
            ", last_candle_ts = 0, last_candle_iso = '', total_cycles = 0, "
            "executed_orders_count = 0, rejected_orders_count = 0"
            if clear_live_history
            else ""
        )
        modes_to_clear = []
        if clear_live_history:
            modes_to_clear.append("LIVE")
        if clear_replay:
            modes_to_clear.append("REPLAY")

        with self._lock, self._connect() as conn:
            conn.execute(
                f"""
                UPDATE agent_state SET
                    status = 'RUNNING',
                    cash_usdc = ?,
                    position_shares = 0.0,
                    position_side = 'FLAT',
                    avg_entry_prob = 0.0,
                    last_mark_prob = 0.50,
                    realized_pnl_usdc = 0.0,
                    daily_pnl_usdc = 0.0,
                    peak_equity_usdc = ?,
                    max_drawdown_pct = 0.0{extra_set},
                    updated_at = ?
                WHERE id = 1
                """,
                (self.initial_capital, self.initial_capital, now_iso),
            )
            for mode_name in modes_to_clear:
                for tbl in ("processed_candles", "agent_decisions", "paper_orders", "portfolio_snapshots"):
                    conn.execute(f"DELETE FROM {tbl} WHERE mode = ?", (mode_name,))
                prefix = f"{mode_name}:"
                self._processed_candles_cache = {
                    k for k in self._processed_candles_cache if not k.startswith(prefix)
                }
            conn.commit()
            self._state_cache = None
        return self.get_state()

    def record_pattern_outcome(
        self,
        pattern_code: str,
        direction: str,
        vol_regime: str,
        won: bool,
        pnl_usdc: float,
        candle_timestamp: int,
        details: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Registra en SQLite el resultado real de una operación cerrada bajo un patrón estructural."""
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        clean_code = str(pattern_code or "NORMAL_TREND").strip().upper()[:64]
        clean_dir = str(direction or "NEUTRAL").strip().upper()[:16]
        clean_vol = str(vol_regime or "NORMAL_VOL").strip().upper()[:24]
        won_int = 1 if bool(won) else 0
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO pattern_outcomes (
                    pattern_code, direction, vol_regime, won, pnl_usdc,
                    candle_timestamp, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_code,
                    clean_dir,
                    clean_vol,
                    won_int,
                    float(round(pnl_usdc, 4)),
                    int(candle_timestamp),
                    json.dumps(details or {}, ensure_ascii=False),
                    now_iso,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_pattern_summary(self, limit_recent: int = 300) -> Dict[str, Dict[str, Any]]:
        """Devuelve estadísticas agregadas por pattern_code desde las operaciones reales guardadas."""
        summary: Dict[str, Dict[str, Any]] = {}
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    pattern_code,
                    COUNT(*) AS n,
                    COALESCE(SUM(won), 0) AS wins,
                    COALESCE(SUM(pnl_usdc), 0.0) AS total_pnl_usdc
                FROM (
                    SELECT pattern_code, won, pnl_usdc
                    FROM pattern_outcomes
                    ORDER BY id DESC
                    LIMIT ?
                )
                GROUP BY pattern_code
                """,
                (max(1, int(limit_recent)),),
            ).fetchall()
            for r in rows:
                n_val = int(r["n"] or 0)
                w_val = int(r["wins"] or 0)
                l_val = max(0, n_val - w_val)
                summary[str(r["pattern_code"])] = {
                    "n": n_val,
                    "wins": w_val,
                    "losses": l_val,
                    "win_rate_pct": round((w_val / n_val) * 100.0, 1) if n_val > 0 else 50.0,
                    "total_pnl_usdc": round(float(r["total_pnl_usdc"] or 0.0), 2),
                }
        return summary

    @staticmethod
    def _compute_audit_hash(
        prev_hash: str,
        event_type: str,
        ref_id: int,
        canonical_payload: str,
        created_at: str,
    ) -> str:
        raw = f"{prev_hash}|{event_type}|{int(ref_id)}|{canonical_payload}|{created_at}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _append_immutable_audit_tx(
        self,
        conn: sqlite3.Connection,
        event_type: str,
        ref_id: int,
        payload: Dict[str, Any],
        now_iso: Optional[str] = None,
    ) -> Dict[str, Any]:
        ts = now_iso or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        row = conn.execute("SELECT entry_hash FROM immutable_audit_log ORDER BY seq DESC LIMIT 1").fetchone()
        prev_hash = str(row["entry_hash"]) if row is not None else ("0" * 64)
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        entry_hash = self._compute_audit_hash(prev_hash, str(event_type), int(ref_id), canonical, ts)
        cur = conn.execute(
            """
            INSERT INTO immutable_audit_log (
                event_type, ref_id, payload_json, prev_hash, entry_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (str(event_type), int(ref_id), canonical, prev_hash, entry_hash, ts),
        )
        return {
            "seq": int(cur.lastrowid),
            "event_type": str(event_type),
            "ref_id": int(ref_id),
            "prev_hash": prev_hash,
            "entry_hash": entry_hash,
            "created_at": ts,
        }

    def append_immutable_audit(
        self,
        event_type: str,
        ref_id: int,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Inserta un evento sellado criptográficamente (SHA-256 encadenado) en la bitácora inmutable."""
        with self._lock, self._connect() as conn:
            res = self._append_immutable_audit_tx(conn, event_type, ref_id, payload)
            conn.commit()
            return res

    def verify_audit_chain(self) -> Dict[str, Any]:
        """Verifica la integridad criptográfica completa de la cadena SHA-256 en immutable_audit_log."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT seq, event_type, ref_id, payload_json, prev_hash, entry_hash, created_at "
                "FROM immutable_audit_log ORDER BY seq ASC"
            ).fetchall()
        expected_prev = "0" * 64
        head_hash = expected_prev
        for r in rows:
            seq = int(r["seq"])
            if str(r["prev_hash"]) != expected_prev:
                return {
                    "valid": False,
                    "total_entries": len(rows),
                    "head_hash": head_hash,
                    "broken_seq": seq,
                    "reason": "PREV_HASH_MISMATCH",
                }
            recalc = self._compute_audit_hash(
                expected_prev,
                str(r["event_type"]),
                int(r["ref_id"]),
                str(r["payload_json"]),
                str(r["created_at"]),
            )
            if recalc != str(r["entry_hash"]):
                return {
                    "valid": False,
                    "total_entries": len(rows),
                    "head_hash": head_hash,
                    "broken_seq": seq,
                    "reason": "ENTRY_HASH_TAMPERED",
                }
            expected_prev = recalc
            head_hash = recalc
        return {
            "valid": True,
            "total_entries": len(rows),
            "head_hash": head_hash,
            "broken_seq": None,
            "reason": "OK",
        }

    def reconstruct_decision_trace(self, decision_id: Optional[int] = None) -> Dict[str, Any]:
        """Reconstruye de punta a punta una decisión auditable junto con sus órdenes y sellos SHA-256."""
        with self._lock, self._connect() as conn:
            if decision_id is not None:
                dec_row = conn.execute(
                    "SELECT * FROM agent_decisions WHERE decision_id = ?",
                    (int(decision_id),),
                ).fetchone()
            else:
                dec_row = conn.execute(
                    "SELECT * FROM agent_decisions ORDER BY decision_id DESC LIMIT 1"
                ).fetchone()
            if dec_row is None:
                return {
                    "found": False,
                    "decision": None,
                    "orders": [],
                    "audit_entries": [],
                    "chain_verification": self.verify_audit_chain(),
                }
            dec = dict(dec_row)
            try:
                dec["indicators"] = json.loads(dec.get("indicators_json") or "{}")
            except Exception:
                dec["indicators"] = {}
            did = int(dec["decision_id"])
            orders = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM paper_orders WHERE decision_id = ? ORDER BY order_id ASC",
                    (did,),
                ).fetchall()
            ]
            order_ids = [int(o["order_id"]) for o in orders]
            audit_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM immutable_audit_log WHERE (event_type = 'DECISION' AND ref_id = ?) "
                    "OR (event_type = 'TRADE_PLAN' AND ref_id = ?) ORDER BY seq ASC",
                    (did, did),
                ).fetchall()
            ]
            if order_ids:
                ph = ",".join("?" for _ in order_ids)
                ord_audits = [
                    dict(r)
                    for r in conn.execute(
                        f"SELECT * FROM immutable_audit_log WHERE event_type = 'PAPER_ORDER' AND ref_id IN ({ph}) ORDER BY seq ASC",
                        tuple(order_ids),
                    ).fetchall()
                ]
                audit_rows.extend(ord_audits)
                audit_rows.sort(key=lambda x: int(x["seq"]))
        return {
            "found": True,
            "decision_id": did,
            "decision": dec,
            "orders": orders,
            "audit_entries": audit_rows,
            "chain_verification": self.verify_audit_chain(),
        }

    def record_agent_weight_audit(
        self,
        weights: Dict[str, float],
        accuracy: Dict[str, float],
        sample_size: int,
        trigger_reason: str = "TRADE_CLOSE_AUDIT",
    ) -> int:
        """Persiste y sella en bitácora inmutable una auditoría de pesos de los agentes contra desempeño real."""
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        clean_w = {str(k): round(float(v), 4) for k, v in (weights or {}).items()}
        clean_acc = {str(k): round(float(v), 4) for k, v in (accuracy or {}).items()}
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO agent_weight_audit (
                    weights_json, accuracy_json, sample_size, trigger_reason, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    json.dumps(clean_w, ensure_ascii=False),
                    json.dumps(clean_acc, ensure_ascii=False),
                    int(sample_size),
                    str(trigger_reason),
                    now_iso,
                ),
            )
            aid = int(cur.lastrowid)
            self._append_immutable_audit_tx(
                conn,
                event_type="AGENT_WEIGHT_AUDIT",
                ref_id=aid,
                payload={
                    "weights": clean_w,
                    "accuracy": clean_acc,
                    "sample_size": int(sample_size),
                    "trigger_reason": str(trigger_reason),
                },
                now_iso=now_iso,
            )
            conn.commit()
            return aid

    def get_agent_weight_history(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_weight_audit ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["weights"] = json.loads(d.get("weights_json") or "{}")
            except Exception:
                d["weights"] = {}
            try:
                d["accuracy"] = json.loads(d.get("accuracy_json") or "{}")
            except Exception:
                d["accuracy"] = {}
            out.append(d)
        return out

"""
Genera evidencia reproducible para la Rúbrica · Proyecto de App de Trading con IA (Nov 26, 2026):
1. `evidence/model_benchmark_report.json`: Validación temporal Walk-Forward OOS (ML clásico vs DL vs líneas base).
2. `evidence/traced_decision_e2e.json`: Decisión trazada de punta a punta con plan Bracket/OCO,
   orden Paper ejecutada, cierre, auditoría de pesos y verificación criptográfica SHA-256 de la bitácora inmutable.
"""

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from model_evaluation import generate_benchmark_btc_5m_klines, run_walk_forward_benchmark, save_benchmark_report
from polymarket_final_agent import PolymarketFinalAgentEngine


def generate_e2e_traced_decision() -> dict:
    klines = generate_benchmark_btc_5m_klines(n_bars=120, seed=2026)
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_db = os.path.join(tmpd, "demo_e2e_trace.db")
        engine = PolymarketFinalAgentEngine(db_path=tmp_db)
        engine.set_human_control("START")

        # Forzar una señal clara >85% sobre velas cerradas para demostrar un ciclo completo BUY -> SELL auditable
        orig_fw = engine.rl_agent.forward_actor
        try:
            engine.rl_agent.forward_actor = lambda X: (
                np.full((len(X), 1), 0.91, dtype=np.float64),
                np.zeros((len(X), 32), dtype=np.float64),
                np.zeros((len(X), 32), dtype=np.float64),
            )
            last_close_sec = int(klines[-2][6]) // 1000
            buy_cycle = engine.run_mandatory_7step_cycle(
                raw_klines=klines[:-1],
                poly_clob_prob=0.52,
                mode="DEMO_E2E",
                now_utc_sec=last_close_sec + 15,
                remaining_window_sec=210,
                book_metrics={
                    "mid": 0.52,
                    "microprice": 0.534,
                    "spread": 0.010,
                    "imbalance": 0.42,
                    "weighted_obi": 0.48,
                    "clob_ofi_15s": 0.35,
                    "depth_usd": 3200.0,
                    "bids": [{"price": 0.515, "size": 1200.0}],
                    "asks": [{"price": 0.525, "size": 1100.0}],
                },
            )
            buy_dec_id = buy_cycle.get("decision_id")

            # Siguiente vela cerrada: el precio sube y activa TAKE-PROFIT (+12%+) -> SELL auditable + auditoría de pesos
            next_close_sec = int(klines[-1][6]) // 1000
            sell_cycle = engine.run_mandatory_7step_cycle(
                raw_klines=klines,
                poly_clob_prob=0.61,
                mode="DEMO_E2E",
                now_utc_sec=next_close_sec + 12,
                remaining_window_sec=205,
                book_metrics={
                    "mid": 0.61,
                    "microprice": 0.612,
                    "spread": 0.010,
                    "imbalance": 0.12,
                    "weighted_obi": 0.10,
                    "clob_ofi_15s": 0.05,
                    "depth_usd": 3100.0,
                    "bids": [{"price": 0.605, "size": 1200.0}],
                    "asks": [{"price": 0.615, "size": 1100.0}],
                },
            )
            sell_dec_id = sell_cycle.get("decision_id")

            buy_trace = engine.db.reconstruct_decision_trace(decision_id=buy_dec_id)
            sell_trace = engine.db.reconstruct_decision_trace(decision_id=sell_dec_id)
            chain_verify = engine.db.verify_audit_chain()
            weight_hist = engine.db.get_agent_weight_history(limit=10)
            final_state = engine.db.get_state()
        finally:
            engine.rl_agent.forward_actor = orig_fw

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": "Traza completa punta a punta (Entry Bracket/OCO -> Ejecución Paper -> Take-Profit -> Auditoría Pesos -> Cadena SHA-256).",
        "entry_cycle_summary": {
            "decision_id": buy_dec_id,
            "candle_iso": buy_cycle.get("candle_iso"),
            "open_candle_discarded": buy_cycle.get("open_candle_discarded"),
            "prompt_version": (buy_cycle.get("llm") or {}).get("prompt_version"),
            "llm_action": ((buy_cycle.get("llm") or {}).get("proposal") or {}).get("action"),
            "llm_justification": ((buy_cycle.get("llm") or {}).get("proposal") or {}).get("justification"),
            "risk_status": (buy_cycle.get("risk") or {}).get("risk_status"),
            "final_action": (buy_cycle.get("risk") or {}).get("final_action"),
            "trade_plan": buy_cycle.get("trade_plan"),
            "pattern_explorer": (buy_cycle.get("pattern_explorer") or {}).get("summary_note"),
            "quant_alpha": (buy_cycle.get("quant_alpha") or {}).get("summary_note"),
        },
        "exit_cycle_summary": {
            "decision_id": sell_dec_id,
            "candle_iso": sell_cycle.get("candle_iso"),
            "risk_status": (sell_cycle.get("risk") or {}).get("risk_status"),
            "final_action": (sell_cycle.get("risk") or {}).get("final_action"),
            "reason": (sell_cycle.get("risk") or {}).get("reason"),
            "agent_weights_after": sell_cycle.get("agent_weights"),
        },
        "entry_trace_from_sqlite": buy_trace,
        "exit_trace_from_sqlite": sell_trace,
        "agent_weight_audit_history": weight_hist,
        "immutable_chain_verification": chain_verify,
        "final_paper_state": final_state,
    }


def main() -> None:
    bench = run_walk_forward_benchmark()
    bench_path = save_benchmark_report(bench)
    e2e = generate_e2e_traced_decision()
    e2e_path = os.path.join(BASE_DIR, "evidence", "traced_decision_e2e.json")
    os.makedirs(os.path.dirname(e2e_path), exist_ok=True)
    with open(e2e_path, "w", encoding="utf-8") as f:
        json.dump(e2e, f, indent=2, ensure_ascii=False)
    print(f"BENCHMARK_OK: {bench_path} (beats_baseline_oos={bench['summary_checks']['beats_baseline_oos']})")
    print(
        f"E2E_TRACE_OK: {e2e_path} | chain_valid={e2e['immutable_chain_verification']['valid']} "
        f"| entries={e2e['immutable_chain_verification']['total_entries']} "
        f"| head={e2e['immutable_chain_verification']['head_hash'][:16]}..."
    )


if __name__ == "__main__":
    main()

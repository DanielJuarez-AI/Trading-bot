import json
import os
import sys
import tempfile
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from polymarket_final_agent import PolymarketFinalAgentEngine
from server import fetch_btc_5m_klines


class TestPolymarketFinalProjectRubric(unittest.TestCase):
    """
    Pruebas automatizadas de los 8 criterios de la Rúbrica Independiente de 100 Puntos
    (Secciones 14, 15 y 16) enfocada en Polymarket.
    """

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.test_db_path = os.path.join(cls.temp_dir.name, "test_polymarket_agent.db")
        cls.engine = PolymarketFinalAgentEngine(db_path=cls.test_db_path)
        cls.sample_klines = fetch_btc_5m_klines(limit=96)

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_01_integration_and_versioned_model_15pts(self):
        """Criterio 1 (15 pts): Modelo y escalador versionados, Ollama local y UI React+TS."""
        self.assertTrue(os.path.exists(os.path.join(BASE_DIR, "checkpoints", "laya_rl_weights.npz")))
        self.assertTrue(os.path.exists(os.path.join(BASE_DIR, "checkpoints", "laya_scaler_v1.json")))
        self.assertTrue(os.path.exists(os.path.join(BASE_DIR, "checkpoints", "model_contract_v1.json")))
        self.assertTrue(os.path.exists(os.path.join(BASE_DIR, "checkpoints", "training_evidence_t4.json")))
        self.assertTrue(
            os.path.exists(os.path.join(BASE_DIR, "frontend", "src", "react", "PolymarketAgentDashboard.tsx"))
        )

        # Verificar inferencia local en Ollama sin nube
        obs = {
            "symbol": "POLY-BTC-5M",
            "candle_date": "2026-11-17T20:20:00Z",
            "model_forecast_prob": 0.61,
            "poly_clob_prob": 0.52,
            "optimal_threshold": 0.54,
            "indicators": {"parkinson_vol_5m": 0.0018, "taker_buy_ratio_5m": 0.55},
        }
        res = self.engine.gateway.query_local_ollama(structured_observation=obs)
        self.assertTrue(res["ok"])
        self.assertFalse(res["cloud_inference"])
        self.assertGreater(res["latency_ms"], 0.0)
        self.assertIn(res["proposal"]["action"], {"BUY", "HOLD", "SELL"})
        self.assertIn("office_desk", res)
        desk = res["office_desk"]
        for member_key in ("laya_1", "laya_2", "qwen_brain"):
            self.assertIn(member_key, desk)
            self.assertGreater(float(desk[member_key].get("confidence_pct", 0.0)), 0.0)

    def test_02_private_api_and_secrets_10pts(self):
        """Criterio 2 (10 pts): Autenticación del Gateway y rechazo de claves ausentes o inválidas; sin secretos en UI."""
        # Clave ausente
        ok_missing, _ = self.engine.gateway.verify_api_key(None, "UnitTestGateway")
        self.assertFalse(ok_missing)

        # Clave incorrecta
        ok_bad, _ = self.engine.gateway.verify_api_key("wrong-key-123", "UnitTestGateway")
        self.assertFalse(ok_bad)

        # Clave correcta del servidor
        valid_key = self.engine.gateway._get_gateway_secret()
        ok_good, _ = self.engine.gateway.verify_api_key(valid_key, "UnitTestGateway")
        self.assertTrue(ok_good)

        # Verificar que .env.example existe y solo contiene placeholders (sin secretos reales)
        env_example = os.path.join(BASE_DIR, ".env.example")
        self.assertTrue(os.path.exists(env_example))
        with open(env_example, "r", encoding="utf-8") as f:
            txt = f.read()
        self.assertIn("REEMPLAZAR_CON_SECRETO", txt)
        if valid_key:
            self.assertNotIn(valid_key, txt)

    def test_03_polymarket_data_and_paper_simulator_15pts(self):
        """Criterio 3 (15 pts): Velas cerradas válidas, simulador con $50,000 USDC y 0.0% costo, bloqueo de órdenes reales."""
        state = self.engine.db.reset_portfolio(clear_replay=True)
        self.assertEqual(state["cash_usdc"], 50000.0)
        self.assertEqual(self.engine.risk_config["fee_rate_pct"], 0.0)
        self.assertFalse(self.engine.risk_config["allow_leverage"])
        self.assertFalse(self.engine.risk_config["allow_short_selling"])

        # Verificar bloqueo determinista de órdenes reales
        real_block = self.engine.attempt_real_polymarket_order_block()
        self.assertFalse(real_block["ok"])
        self.assertTrue(real_block["blocked"])
        self.assertEqual(real_block["error_code"], "REAL_ORDER_BLOCKED")

    def test_04_mandatory_7step_cycle_and_validation_15pts(self):
        """Criterio 4 (15 pts): Ciclo obligatorio de 7 pasos y validación estricta de JSON."""
        self.engine.db.reset_portfolio(clear_replay=True)
        res = self.engine.run_mandatory_7step_cycle(
            raw_klines=self.sample_klines,
            poly_clob_prob=0.51,
            mode="LIVE",
        )
        self.assertTrue(res["ok"])
        self.assertEqual(len(res["steps_verified"]), 7)
        self.assertIn(res["llm"]["proposal"]["action"], {"BUY", "HOLD", "SELL"})
        self.assertEqual(res["llm"]["proposal"]["symbol"], "POLY-BTC-5M")

    def test_05_deterministic_risk_and_human_controls_10pts(self):
        """Criterio 5 (10 pts): Límites deterministas e Iniciar, Pausar y Detener sin asumir liquidación."""
        # Iniciar
        r_start = self.engine.set_human_control("START")
        self.assertEqual(r_start["status"], "RUNNING")

        # Pausar
        r_pause = self.engine.set_human_control("PAUSE")
        self.assertEqual(r_pause["status"], "PAUSED")

        # Detener conservando posición (stop_liquidates_position = False)
        r_stop = self.engine.set_human_control("STOP", liquidate_on_stop=False)
        self.assertEqual(r_stop["status"], "STOPPED")

        # Verificar que estando STOPPED se bloquean nuevas compras
        risk_blocked = self.engine.evaluate_deterministic_risk(
            llm_action="BUY",
            symbol="POLY-BTC-5M",
            candle_timestamp=1999999999,
            mode="LIVE",
            poly_clob_prob=0.52,
            data_age_sec=5.0,
        )
        self.assertFalse(risk_blocked["approved"])
        self.engine.set_human_control("START")

    def test_06_sqlite_persistence_and_risk_guards(self):
        """Persistencia SQLite, idempotencia de velas, guardas de saldo/cortos y payload limpio."""
        self.engine.db.reset_portfolio(clear_replay=True)
        self.engine.set_human_control("START")

        dup_ts = 1900000900
        self.engine.db.mark_candle_processed(
            mode="TEST_DUP",
            symbol=self.engine.symbol,
            candle_timestamp=dup_ts,
            candle_iso="2026-11-19T12:00:00Z",
            btc_close=81500.0,
            poly_prob=0.51,
            data_age_sec=5.0,
        )
        dup_res = self.engine.evaluate_deterministic_risk(
            llm_action="BUY",
            symbol=self.engine.symbol,
            candle_timestamp=dup_ts,
            mode="TEST_DUP",
            poly_clob_prob=0.51,
            data_age_sec=5.0,
        )
        self.assertFalse(dup_res["approved"])
        self.assertEqual(dup_res["risk_status"], "REJECTED_DUPLICATE_CANDLE")

        bal_res = self.engine.evaluate_deterministic_risk(
            llm_action="BUY",
            symbol=self.engine.symbol,
            candle_timestamp=1900000950,
            mode="TEST_GUARD",
            poly_clob_prob=0.52,
            data_age_sec=5.0,
            requested_order_usdc=999999.0,
            remaining_window_sec=180,
            point1_conf_pct=90.0,
            point2_conf_pct=90.0,
        )
        self.assertFalse(bal_res["approved"])
        self.assertEqual(bal_res["risk_status"], "REJECTED_INSUFFICIENT_BALANCE")

        short_res = self.engine.evaluate_deterministic_risk(
            llm_action="SELL",
            symbol=self.engine.symbol,
            candle_timestamp=1900000960,
            mode="TEST_GUARD",
            poly_clob_prob=0.52,
            data_age_sec=5.0,
        )
        self.assertFalse(short_res["approved"])
        self.assertEqual(short_res["risk_status"], "REJECTED_NO_SHORT_SELLING")

        payload = self.engine.get_full_dashboard_payload(self.sample_klines, 0.51)
        for required_key in ("agent_state", "window_timing", "latest_cycle", "recent_decisions_live"):
            self.assertIn(required_key, payload)
        for removed_key in ("strategy_comparison", "error_suite_summary", "recent_decisions_replay"):
            self.assertNotIn(removed_key, payload)

    def test_08_dual_85_confidence_and_last_minute_lockout(self):
        """Punto 1 + Punto 2 > 85% para operar y bloqueo en el último minuto (<60s) con reinicio al siguiente periodo."""
        self.engine.db.reset_portfolio(clear_replay=True)
        self.engine.set_human_control("START")

        # 1. Cuando Punto 1 > 85% y Punto 2 > 85% y remaining_window_sec >= 60 (180s), aprueba la compra
        res_ok = self.engine.evaluate_deterministic_risk(
            llm_action="BUY",
            symbol="POLY-BTC-5M",
            candle_timestamp=1900000100,
            mode="TEST_DUAL_85",
            poly_clob_prob=0.52,
            data_age_sec=5.0,
            remaining_window_sec=180,
            point1_conf_pct=87.5,
            point2_conf_pct=88.2,
        )
        self.assertTrue(res_ok["approved"])
        self.assertEqual(res_ok["risk_status"], "APPROVED_BUY")
        self.assertEqual(res_ok["final_action"], "BUY")
        self.assertFalse(res_ok["last_minute_locked"])
        self.assertTrue(res_ok["dual_85_passed"])

        # 2. Cuando Punto 1 <= 85% o Punto 2 <= 85%, NO se ejecuta operación (HOLD)
        res_low_p1 = self.engine.evaluate_deterministic_risk(
            llm_action="BUY",
            symbol="POLY-BTC-5M",
            candle_timestamp=1900000200,
            mode="TEST_DUAL_85",
            poly_clob_prob=0.52,
            data_age_sec=5.0,
            remaining_window_sec=180,
            point1_conf_pct=84.9,
            point2_conf_pct=91.0,
        )
        self.assertFalse(res_low_p1["approved"])
        self.assertEqual(res_low_p1["risk_status"], "WAIT_DUAL_CONFIDENCE_85")
        self.assertEqual(res_low_p1["final_action"], "HOLD")

        res_low_p2 = self.engine.evaluate_deterministic_risk(
            llm_action="BUY",
            symbol="POLY-BTC-5M",
            candle_timestamp=1900000300,
            mode="TEST_DUAL_85",
            poly_clob_prob=0.52,
            data_age_sec=5.0,
            remaining_window_sec=180,
            point1_conf_pct=90.5,
            point2_conf_pct=85.0,
        )
        self.assertFalse(res_low_p2["approved"])
        self.assertEqual(res_low_p2["risk_status"], "WAIT_DUAL_CONFIDENCE_85")
        self.assertEqual(res_low_p2["final_action"], "HOLD")

        # 3. En el último minuto (< 60s, ej. 45s), las apuestas quedan deshabilitadas aunque ambas superen 85%
        res_locked = self.engine.evaluate_deterministic_risk(
            llm_action="BUY",
            symbol="POLY-BTC-5M",
            candle_timestamp=1900000400,
            mode="TEST_DUAL_85",
            poly_clob_prob=0.52,
            data_age_sec=5.0,
            remaining_window_sec=45,
            point1_conf_pct=93.0,
            point2_conf_pct=94.0,
        )
        self.assertFalse(res_locked["approved"])
        self.assertEqual(res_locked["risk_status"], "LOCKED_LAST_MINUTE_5M")
        self.assertEqual(res_locked["final_action"], "HOLD")
        self.assertTrue(res_locked["last_minute_locked"])

        # Verificar también que get_window_timing detecta el último minuto y la reapertura
        timing_locked = self.engine.get_window_timing(now_utc_sec=1900000455.0)  # +255s en ventana -> quedan 45s
        self.assertTrue(timing_locked["last_minute_locked"])
        self.assertFalse(timing_locked["betting_enabled"])

        # 4. Al iniciar el siguiente periodo (remaining_window_sec = 295 >= 60), se reactivan las apuestas
        timing_next = self.engine.get_window_timing(now_utc_sec=1900000505.0)  # +5s en siguiente ventana -> quedan 295s
        self.assertFalse(timing_next["last_minute_locked"])
        self.assertTrue(timing_next["betting_enabled"])

        res_reopened = self.engine.evaluate_deterministic_risk(
            llm_action="BUY",
            symbol="POLY-BTC-5M",
            candle_timestamp=1900000500,
            mode="TEST_DUAL_85",
            poly_clob_prob=0.52,
            data_age_sec=5.0,
            remaining_window_sec=timing_next["remaining_sec"],
            point1_conf_pct=90.0,
            point2_conf_pct=91.0,
        )
        self.assertTrue(res_reopened["approved"])
        self.assertEqual(res_reopened["risk_status"], "APPROVED_BUY")
        self.assertFalse(res_reopened["last_minute_locked"])

    def test_09_structured_outputs_and_quant_office_optimization(self):
        """Structured Outputs (JSON Schema), think=false Qwen3, modo deterministic_fast L2 y manejo de fallos."""
        from ollama_gateway import (
            CIO_PROPOSAL_JSON_SCHEMA,
            SCOUT_LAYA1_JSON_SCHEMA,
            SCOUT_LAYA2_JSON_SCHEMA,
            is_qwen3_family,
        )

        gw = self.engine.gateway
        orig_model = gw.model_name
        orig_mode = gw.office_scout_mode

        try:
            # 1. Payload con JSON Schema, temperature=0.0, num_ctx=2048, num_predict=180, keep_alive=15m
            self.assertTrue(is_qwen3_family("qwen3:1.7b"))
            self.assertTrue(is_qwen3_family("qwen3:4b"))
            self.assertTrue(is_qwen3_family("qwen3.5:4b"))
            self.assertFalse(is_qwen3_family("llama3.2:3b"))

            payload_llama = gw._build_chat_payload(
                model="llama3.2:3b",
                system_prompt="SYS",
                user_payload={"symbol": "POLY-BTC-5M"},
                json_schema=CIO_PROPOSAL_JSON_SCHEMA,
            )
            self.assertIsInstance(payload_llama["format"], dict)
            self.assertEqual(payload_llama["format"]["type"], "object")
            self.assertEqual(
                payload_llama["format"]["required"],
                ["action", "symbol", "candle_date", "justification"],
            )
            self.assertEqual(payload_llama["options"]["temperature"], 0.0)
            self.assertEqual(payload_llama["options"]["num_ctx"], 2048)
            self.assertEqual(payload_llama["options"]["num_predict"], 160)
            self.assertEqual(payload_llama["options"]["top_p"], 0.9)
            self.assertEqual(payload_llama["options"]["repeat_penalty"], 1.05)
            self.assertEqual(payload_llama["keep_alive"], "30m")
            self.assertEqual(
                payload_llama["format"]["properties"]["justification"].get("maxLength"), 220
            )
            self.assertNotIn("think", payload_llama)

            payload_qwen3 = gw._build_chat_payload(
                model="qwen3:4b",
                system_prompt="SYS",
                user_payload={"symbol": "POLY-BTC-5M"},
                json_schema=CIO_PROPOSAL_JSON_SCHEMA,
            )
            self.assertIn("think", payload_qwen3)
            self.assertIs(payload_qwen3["think"], False)

            payload_scout_q35 = gw._build_chat_payload(
                model="qwen3.5:4b",
                system_prompt="SCOUT",
                user_payload={"btc_close": 82000.0},
                json_schema=SCOUT_LAYA1_JSON_SCHEMA,
            )
            self.assertIs(payload_scout_q35["think"], False)
            self.assertIn("bias", payload_scout_q35["format"]["properties"])
            self.assertIn("execution_status", SCOUT_LAYA2_JSON_SCHEMA["properties"])

            # 2. Modo deterministic_fast: Laya-1 y Laya-2 con CLOB L2 en <10ms sin llamar laya:latest por red
            ok_m, _ = gw.set_office_scout_mode("deterministic_fast")
            self.assertTrue(ok_m)
            obs_l2 = {
                "symbol": "POLY-BTC-5M",
                "candle_date": "2026-11-22T22:00:00Z",
                "btc_close": 82500.0,
                "model_forecast_prob": 0.63,
                "poly_clob_prob": 0.52,
                "optimal_threshold": 0.55,
                "point1_model_confidence_pct": 89.2,
                "point2_risk_confidence_pct": 87.6,
                "spread_pct": 1.2,
                "imbalance": 0.21,
                "depth_usd": 4250.0,
                "remaining_window_sec": 180,
                "exposure_pct": 0.0,
                "indicators": {"parkinson_vol_5m": 0.0017, "taker_buy_ratio_5m": 0.56},
            }
            l1_rep, l2_rep = gw._run_office_scouts(target_host=gw.ollama_host, safe_obs=obs_l2)
            self.assertTrue(l1_rep["ok"])
            self.assertTrue(l2_rep["ok"])
            self.assertEqual(l1_rep["mode"], "deterministic_fast")
            self.assertEqual(l2_rep["mode"], "deterministic_fast")
            self.assertNotEqual(l1_rep["model"], "laya:latest")
            self.assertLess(l1_rep["latency_ms"], 10.0)
            self.assertLess(l2_rep["latency_ms"], 10.0)
            self.assertEqual(l1_rep["confidence_pct"], 89.2)
            self.assertEqual(l2_rep["confidence_pct"], 87.6)
            self.assertEqual(l2_rep["clob_metrics"]["spread_pct"], 1.2)
            self.assertEqual(l2_rep["clob_metrics"]["imbalance"], 0.21)
            self.assertEqual(l2_rep["clob_metrics"]["depth_usd"], 4250.0)

            # 3. Cambio dinámico de modelos CIO y modos de Oficina Quant
            for cand in ("llama3.2:3b", "qwen3:4b", "qwen2.5-3b-quant:latest", "laya:latest"):
                ok_set, _ = gw.set_model(cand)
                self.assertTrue(ok_set, f"Debe soportar cambio a {cand}")
                self.assertEqual(gw.model_name, cand)
                self.assertNotEqual(gw._resolve_executable_model(cand), "laya:latest")

            ok_bad_model, _ = gw.set_model("modelo-inexistente-999b")
            self.assertFalse(ok_bad_model)

            ok_sc2, _ = gw.set_office_scout_mode("llm_scouts")
            self.assertTrue(ok_sc2)
            self.assertEqual(gw.scout_model, gw.scout_llm_model)
            ok_sc_bad, _ = gw.set_office_scout_mode("modo_invalido")
            self.assertFalse(ok_sc_bad)
            gw.set_office_scout_mode("deterministic_fast")
            gw.set_model("qwen2.5-3b-quant:latest")

            # 4. Inyección de métricas L2 en el ciclo de 7 pasos
            cyc = self.engine.run_mandatory_7step_cycle(
                raw_klines=self.sample_klines,
                poly_clob_prob=0.52,
                mode="REPLAY",
                book_metrics={"spread": 0.012, "imbalance": 0.18, "depth_usd": 4250.0},
            )
            self.assertTrue(cyc["ok"])
            self.assertEqual(cyc["llm"]["office_desk"]["laya_2"]["clob_metrics"]["depth_usd"], 4250.0)

            # 5. Respuesta JSON inválida -> INVALID_LLM_JSON
            bad_json_res = gw.query_local_ollama(structured_observation=obs_l2, force_invalid_json=True)
            self.assertFalse(bad_json_res["ok"])
            self.assertEqual(bad_json_res["error_code"], "INVALID_LLM_JSON")

            # 6. Caída de Ollama -> OLLAMA_DOWN y pausa al correr ciclo completo
            down_res = gw.query_local_ollama(structured_observation=obs_l2, force_ollama_down=True)
            self.assertFalse(down_res["ok"])
            self.assertEqual(down_res["error_code"], "OLLAMA_DOWN")
            self.assertEqual(down_res["retries_attempted"], 3)

            self.engine.set_human_control("START")
            orig_query_fn = gw.query_local_ollama
            try:
                gw.query_local_ollama = lambda **kwargs: orig_query_fn(force_ollama_down=True, **kwargs)
                fresh_klines = [list(k) for k in self.sample_klines]
                fresh_klines[-1][0] = int(fresh_klines[-1][0]) + 600_000
                fresh_klines[-1][6] = int(fresh_klines[-1][6]) + 600_000
                paused_cycle = self.engine.run_mandatory_7step_cycle(
                    raw_klines=fresh_klines,
                    poly_clob_prob=0.52,
                    mode="LIVE",
                    now_utc_sec=(int(fresh_klines[-1][6]) // 1000) + 5.0,
                )
                self.assertFalse(paused_cycle["ok"])
                self.assertEqual(paused_cycle["error"], "OLLAMA_DOWN")
                self.assertEqual(self.engine.db.get_state()["status"], "PAUSED")
            finally:
                gw.query_local_ollama = orig_query_fn
                self.engine.set_human_control("START")
        finally:
            gw.set_model(orig_model)
            gw.set_office_scout_mode(orig_mode)

    def test_10_local_qwen3_4b_and_api_qwen3_14b_switch(self):
        """Switch entre modelo local Ollama (qwen3:4b) y modelo externo vía API (qwen3:14b)."""
        gw = self.engine.gateway
        orig_provider = gw.provider_mode
        orig_model = gw.model_name
        orig_api_url = gw.api_base_url
        orig_api_model = gw.api_model

        try:
            # 1. Modo local con qwen3:4b
            ok_loc, _ = gw.set_provider_mode("local")
            self.assertTrue(ok_loc)
            ok_q4, _ = gw.set_model("qwen3:4b")
            self.assertTrue(ok_q4)
            self.assertEqual(gw.provider_mode, "local")
            self.assertEqual(gw._resolve_executable_model(gw.model_name), "qwen3:4b")

            obs = {
                "symbol": "POLY-BTC-5M",
                "candle_date": "2026-11-23T16:10:00Z",
                "btc_close": 82500.0,
                "model_forecast_prob": 0.61,
                "poly_clob_prob": 0.52,
                "optimal_threshold": 0.55,
                "point1_model_confidence_pct": 89.0,
                "point2_risk_confidence_pct": 88.0,
                "spread_pct": 1.2,
                "imbalance": 0.15,
                "depth_usd": 3500.0,
                "indicators": {"parkinson_vol_5m": 0.0017, "taker_buy_ratio_5m": 0.54},
            }
            res_local = gw.query_local_ollama(structured_observation=obs)
            self.assertTrue(res_local["ok"])
            self.assertFalse(res_local["cloud_inference"])
            self.assertEqual(res_local["provider_mode"], "local")
            self.assertEqual(res_local["model"], "qwen3:4b")

            # 2. Switch a API sin configurar URL -> API_NOT_CONFIGURED seguro
            gw.api_base_url = ""
            ok_api, _ = gw.set_provider_mode("api")
            self.assertTrue(ok_api)
            ok_api_m, _ = gw.set_api_model("qwen3:14b")
            self.assertTrue(ok_api_m)
            res_unconf = gw.query_local_ollama(structured_observation=obs)
            self.assertFalse(res_unconf["ok"])
            self.assertEqual(res_unconf["error_code"], "API_NOT_CONFIGURED")

            # 3. Construir petición API OpenAI-compatible y Ollama-compatible para qwen3:14b
            gw.api_base_url = "https://api.test-provider.local/v1"
            url_oa, pay_oa, _, fmt_oa = gw._build_external_api_request(
                system_prompt="SYS",
                user_payload={"symbol": "POLY-BTC-5M"},
                json_schema={"type": "object"},
            )
            self.assertEqual(fmt_oa, "openai")
            self.assertTrue(url_oa.endswith("/chat/completions"))
            self.assertEqual(pay_oa["model"], "qwen3:14b")
            self.assertEqual(pay_oa["response_format"]["type"], "json_schema")

            gw.api_base_url = "http://127.0.0.1:11434"
            url_ol, pay_ol, _, fmt_ol = gw._build_external_api_request(
                system_prompt="SYS",
                user_payload={"symbol": "POLY-BTC-5M"},
                json_schema={"type": "object"},
            )
            self.assertEqual(fmt_ol, "ollama")
            self.assertTrue(url_ol.endswith("/api/chat"))
            self.assertEqual(pay_ol["model"], "qwen3:14b")
            self.assertIs(pay_ol["think"], False)

            # 4. Modo inválido rechazado
            ok_bad_p, _ = gw.set_provider_mode("cloud_magic")
            self.assertFalse(ok_bad_p)
        finally:
            gw.api_base_url = orig_api_url
            gw.api_model = orig_api_model
            gw.set_provider_mode(orig_provider)
            gw.set_model(orig_model)

    def test_11_high_perf_qwen3_4b_pragmas_and_caches(self):
        """SQLite WAL/RAM pragmas, CLOB L2 cache (TTL 1.5s), slippage dinámico, soporte UP/DOWN, warmup y eval pura."""
        import numpy as np
        import requests

        gw = self.engine.gateway
        self.assertEqual(gw.backoff_schedule, [0.15, 0.35, 0.75])
        self.assertIsInstance(gw._http_session, requests.Session)

        # 1. Verificar PRAGMAs de SQLite WAL y columnas de UP/DOWN
        with self.engine.db._connect() as conn:
            jm = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            ts_mode = conn.execute("PRAGMA temp_store;").fetchone()[0]
            cs = conn.execute("PRAGMA cache_size;").fetchone()[0]
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(agent_state);").fetchall()}
        self.assertEqual(str(jm).lower(), "wal")
        self.assertEqual(int(ts_mode), 2)
        self.assertEqual(int(cs), -16000)
        self.assertIn("position_side", cols)

        # 2. Caché en RAM de estado e idempotencia
        st1 = self.engine.db.get_state()
        self.assertIsNotNone(self.engine.db._state_cache)
        st2 = self.engine.db.get_state()
        self.assertEqual(st1["cash_usdc"], st2["cash_usdc"])

        # 3. Caché CLOB L2 (TTL 1.5s) y cálculo de slippage VWAP sobre libro L2
        book_input = {
            "mid": 0.52,
            "spread": 0.012,
            "imbalance": 0.25,
            "depth_usd": 4500.0,
            "asks": [{"price": 0.522, "size": 2000.0}, {"price": 0.526, "size": 5000.0}],
            "bids": [{"price": 0.510, "size": 2500.0}, {"price": 0.506, "size": 5000.0}],
        }
        c1 = self.engine.fetch_or_get_cached_clob_l2(poly_clob_prob=0.52, book_metrics=book_input, token_id="tok-test-1", order_usdc=2500.0)
        c2 = self.engine.fetch_or_get_cached_clob_l2(poly_clob_prob=0.52, book_metrics=None, token_id="tok-test-1", order_usdc=2500.0)
        self.assertEqual(c1["spread_pct"], c2["spread_pct"])
        self.assertEqual(c1["estimated_slippage_bps"], c2["estimated_slippage_bps"])
        self.assertGreater(c1["estimated_slippage_bps"], 0.0)

        # Fallback seguro a 15.0 bps sin book_metrics
        c_fb = self.engine.fetch_or_get_cached_clob_l2(poly_clob_prob=0.52, book_metrics=None, token_id="")
        self.assertEqual(c_fb["estimated_slippage_bps"], 15.0)
        self.assertEqual(c_fb["source"], "fallback_safe")

        # 4. Soporte explícito DOWN y consistencia avg_entry_prob -> BUY y luego SELL a FLAT
        self.engine.db.reset_portfolio(clear_replay=True)
        self.engine.set_human_control("START")
        buy_eval = {"approved": True, "risk_status": "APPROVED_BUY", "reason": "Test DOWN", "final_action": "BUY", "order_usdc": 500.0}
        dec_id = self.engine.db.record_decision({
            "cycle_num": 1, "mode": "REPLAY", "symbol": "POLY-BTC-5M", "candle_timestamp": 1900001000,
            "candle_iso": "2026-11-23T21:50:00Z", "data_age_sec": 3.0, "btc_close": 82000.0,
            "poly_clob_prob": 0.55, "model_forecast_prob": 0.49, "model_forecast_btc": 81900.0,
            "model_signal": "BUY", "indicators": {}, "llm_model": "qwen3:4b", "llm_version": "native",
            "llm_hardware": "CPU", "llm_latency_ms": 100.0, "llm_action": "BUY",
            "llm_justification": "Test DOWN entry", "llm_raw_json": "{}", "risk_approved": True,
            "risk_status": "APPROVED_BUY", "risk_reason": "OK", "final_action": "BUY",
            "cash_after_usdc": 50000.0, "position_shares_after": 0.0, "equity_after_usdc": 50000.0,
        })
        exec_down = self.engine.execute_in_paper_simulator(
            decision_id=dec_id, mode="REPLAY", symbol="POLY-BTC-5M", candle_timestamp=1900001000,
            candle_iso="2026-11-23T21:50:00Z", llm_action="BUY", risk_eval=buy_eval,
            poly_clob_prob=0.55, outcome_side="DOWN", slippage_bps_override=15.0,
        )
        self.assertEqual(exec_down["state"]["position_side"], "DOWN")
        self.assertGreater(exec_down["state"]["position_shares"], 0.0)
        self.assertAlmostEqual(exec_down["state"]["last_mark_prob"], 0.45, places=4)

        sell_eval = {"approved": True, "risk_status": "APPROVED_SELL", "reason": "Take Profit DOWN", "final_action": "SELL", "order_usdc": 510.0}
        exec_close = self.engine.execute_in_paper_simulator(
            decision_id=dec_id, mode="REPLAY", symbol="POLY-BTC-5M", candle_timestamp=1900001300,
            candle_iso="2026-11-23T21:55:00Z", llm_action="SELL", risk_eval=sell_eval,
            poly_clob_prob=0.52, outcome_side="DOWN", slippage_bps_override=15.0,
        )
        self.assertEqual(exec_close["state"]["position_side"], "FLAT")
        self.assertEqual(exec_close["state"]["position_shares"], 0.0)
        self.assertGreater(exec_close["state"]["realized_pnl_usdc"], 0.0)

        # 5. Inferencia pura (epochs_per_update=0) no muta episodios ni pasos
        ep_before = self.engine.rl_agent.episodes_trained
        st_before = self.engine.rl_agent.total_rl_steps
        X_dummy = np.zeros((16, 8), dtype=np.float64)
        y_dummy = np.zeros(16, dtype=np.float64)
        pk_dummy = np.full(16, 0.0014, dtype=np.float64)
        pr_dummy = np.full(16, 0.50, dtype=np.float64)
        pure_out = self.engine.rl_agent.train_realtime_step(X_dummy, y_dummy, pk_dummy, pr_dummy, epochs_per_update=0)
        self.assertIn("probs", pure_out)
        self.assertIn("optimal_threshold", pure_out)
        self.assertEqual(self.engine.rl_agent.episodes_trained, ep_before)
        self.assertEqual(self.engine.rl_agent.total_rl_steps, st_before)

        # 6. Precalentamiento real con qwen3:4b
        warm = gw.warmup_model_sync("qwen3:4b")
        self.assertTrue(warm["ok"], f"Warmup falló: {warm}")

    def test_12_startup_rl_100_candles(self):
        """Al iniciar el programa, LayaRLAgent se entrena automáticamente con las últimas 100 velas cerradas de 5m."""
        import server

        closed_100 = server.fetch_closed_btc_5m_candles(limit=100)
        self.assertEqual(len(closed_100), 100)

        ep_before = server.RL_AGENT.episodes_trained
        st_before = server.RL_AGENT.total_rl_steps

        out = server.run_startup_rl_100_candles(epochs=16)
        self.assertTrue(out["ok"])
        self.assertEqual(out["candles_used"], 100)
        self.assertEqual(len(server.FAST_CACHE["klines"]), 100)
        self.assertGreater(server.RL_AGENT.episodes_trained, ep_before)
        self.assertGreaterEqual(server.RL_AGENT.total_rl_steps, st_before + 16)
        self.assertIsNotNone(server._COMPARE_CACHE["data"])
        self.assertEqual(len(server._COMPARE_CACHE["data"]["series"]), 100)

    def test_13_loss_limits_custom_stake_pct_and_capital_reset(self):
        """Acotaciones de Stop-Loss determinista, % de capital configurable y reiniciadores de capital."""
        import server

        orig_stake = self.engine.risk_config.get("stake_capital_pct", 5.0)
        orig_sl = self.engine.risk_config.get("stop_loss_per_trade_pct", 12.0)
        orig_query_fn = self.engine.gateway.query_local_ollama

        try:
            # 1. Configurar % de capital y Stop-Loss máximo respetando max_exposure_pct (20%)
            self.engine.reset_paper_capital(clear_live_history=True)
            ok_cfg, _, cfg_out = self.engine.set_stake_and_risk_bounds(
                stake_capital_pct=4.0,
                stop_loss_per_trade_pct=10.0,
            )
            self.assertTrue(ok_cfg)
            self.assertEqual(cfg_out["stake_capital_pct"], 4.0)
            self.assertEqual(cfg_out["default_order_size_usdc"], 2000.0)
            self.assertEqual(cfg_out["stop_loss_per_trade_pct"], 10.0)

            ok_clamp, _, cfg_clamped = self.engine.set_stake_and_risk_bounds(stake_capital_pct=45.0)
            self.assertTrue(ok_clamp)
            self.assertEqual(cfg_clamped["stake_capital_pct"], 20.0)
            self.assertEqual(cfg_clamped["default_order_size_usdc"], 10000.0)

            self.engine.set_stake_and_risk_bounds(stake_capital_pct=4.0, stop_loss_per_trade_pct=10.0)

            # 2. Acotación Stop-Loss determinista en UP cuando mark_prob cae >= 10%
            self.engine.db.update_state(
                cash_usdc=47800.0,
                position_shares=4000.0,
                position_side="UP",
                avg_entry_prob=0.55,
                last_mark_prob=0.55,
                status="RUNNING",
            )
            fc_sl_up = self.engine.compute_contract_features_and_forecast(
                closed_klines=self.sample_klines,
                poly_clob_prob=0.46,
            )
            self.assertTrue(fc_sl_up["stop_loss_triggered"])
            self.assertLessEqual(fc_sl_up["floating_roi_pct"], -10.0)
            self.assertEqual(fc_sl_up["model_signal"], "SELL")

            # Incluso si Ollama propone HOLD, Step 5 fuerza SELL por STOP_LOSS_TRIGGERED en ciclo de 7 pasos
            fresh_klines = [list(k) for k in self.sample_klines]
            fresh_klines[-1][0] = int(fresh_klines[-1][0]) + 1_200_000
            fresh_klines[-1][6] = int(fresh_klines[-1][6]) + 1_200_000
            self.engine.gateway.query_local_ollama = lambda **kwargs: {
                "ok": True,
                "model": "qwen3:4b",
                "version": "native",
                "hardware": "CPU",
                "latency_ms": 12.0,
                "cloud_inference": False,
                "proposal": {
                    "action": "HOLD",
                    "symbol": "POLY-BTC-5M",
                    "candle_date": "2026-11-24T08:00:00Z",
                    "justification": "Test HOLD sobrepuesto por Stop-Loss.",
                },
                "raw_json": "{}",
                "tools_granted": [],
                "office_desk": {},
            }
            cyc_sl = self.engine.run_mandatory_7step_cycle(
                raw_klines=fresh_klines,
                poly_clob_prob=0.46,
                mode="LIVE",
                now_utc_sec=(int(fresh_klines[-1][6]) // 1000) + 5.0,
            )
            self.assertTrue(cyc_sl["ok"])
            self.assertTrue(cyc_sl["risk"]["stop_loss_triggered"])
            self.assertEqual(cyc_sl["risk"]["risk_status"], "STOP_LOSS_TRIGGERED")
            self.assertEqual(cyc_sl["risk"]["final_action"], "SELL")
            self.assertEqual(cyc_sl["state"]["position_shares"], 0.0)
            self.assertEqual(cyc_sl["state"]["position_side"], "FLAT")

            # 3. Acotación Stop-Loss determinista también para posición DOWN (mark DOWN = 1 - poly_clob_prob)
            self.engine.db.update_state(
                cash_usdc=47800.0,
                position_shares=4000.0,
                position_side="DOWN",
                avg_entry_prob=0.55,
                last_mark_prob=0.55,
                status="RUNNING",
            )
            fc_sl_down = self.engine.compute_contract_features_and_forecast(
                closed_klines=self.sample_klines,
                poly_clob_prob=0.54,  # DOWN mark = 0.46 vs 0.55 entry -> -16.36%
            )
            self.assertTrue(fc_sl_down["stop_loss_triggered"])
            self.assertEqual(fc_sl_down["model_signal"], "SELL")

            # 4. Reiniciadores de Capital ($50,000 Paper + $1,000 Live Simulator + caché)
            server.ORCHESTRATOR.executor.bankroll_usd = 777.0
            server.LIVE_BET_ENGINE.bankroll_usd = 654.0
            server._COMPARE_CACHE["data"] = {"stale": True}
            exec_rst = server._reset_live_simulator_accounts(1000.0)
            self.assertEqual(exec_rst["bankroll_usd"], 1000.0)
            self.assertEqual(server.ORCHESTRATOR.executor.bankroll_usd, 1000.0)
            self.assertEqual(server.LIVE_BET_ENGINE.bankroll_usd, 1000.0)
            self.assertIsNone(server._COMPARE_CACHE["data"])

            paper_rst = self.engine.reset_paper_capital(clear_live_history=True)
            self.assertEqual(paper_rst["cash_usdc"], 50000.0)
            self.assertEqual(paper_rst["position_shares"], 0.0)
            self.assertEqual(paper_rst["position_side"], "FLAT")
            self.assertEqual(paper_rst["total_cycles"], 0)
            self.assertEqual(self.engine.last_cycle_report["state"]["cash_usdc"], 50000.0)
            self.assertEqual(self.engine.db.get_recent_decisions(mode="LIVE", limit=5), [])
        finally:
            self.engine.gateway.query_local_ollama = orig_query_fn
            self.engine.set_stake_and_risk_bounds(
                stake_capital_pct=float(orig_stake),
                stop_loss_per_trade_pct=float(orig_sl),
            )
            self.engine.reset_paper_capital(clear_live_history=True)

    def test_14_take_profit_declared_and_risk_endpoint(self):
        """Take-Profit configurable por operación en backend + verificación de retención antes del objetivo."""
        orig_stake = self.engine.risk_config.get("stake_capital_pct", 5.0)
        orig_sl = self.engine.risk_config.get("stop_loss_per_trade_pct", 12.0)
        orig_tp = self.engine.risk_config.get("take_profit_per_trade_pct", 12.0)
        orig_query_fn = self.engine.gateway.query_local_ollama

        try:
            self.engine.reset_paper_capital(clear_live_history=True)
            ok_tp, _, cfg_tp = self.engine.set_stake_and_risk_bounds(take_profit_per_trade_pct=15.0)
            self.assertTrue(ok_tp)
            self.assertEqual(cfg_tp["take_profit_per_trade_pct"], 15.0)

            ok_tp_clamp, _, cfg_tp_clamped = self.engine.set_stake_and_risk_bounds(take_profit_per_trade_pct=250.0)
            self.assertTrue(ok_tp_clamp)
            self.assertEqual(cfg_tp_clamped["take_profit_per_trade_pct"], 100.0)

            self.engine.set_stake_and_risk_bounds(take_profit_per_trade_pct=15.0)

            # Posición UP abierta a 0.50 -> con 0.52 (+4% < 15%) NO dispara take_profit_triggered
            self.engine.db.update_state(
                cash_usdc=48000.0,
                position_shares=4000.0,
                position_side="UP",
                avg_entry_prob=0.50,
                last_mark_prob=0.50,
                status="RUNNING",
            )
            fc_hold = self.engine.compute_contract_features_and_forecast(
                closed_klines=self.sample_klines,
                poly_clob_prob=0.52,
            )
            self.assertFalse(fc_hold["take_profit_triggered"])
            self.assertEqual(fc_hold["take_profit_per_trade_pct"], 15.0)

            # Al subir a 0.58 (+16% >= 15%), fuerza SELL con risk_status TAKE_PROFIT_TRIGGERED
            fc_hit = self.engine.compute_contract_features_and_forecast(
                closed_klines=self.sample_klines,
                poly_clob_prob=0.58,
            )
            self.assertTrue(fc_hit["take_profit_triggered"])
            self.assertEqual(fc_hit["model_signal"], "SELL")

            fresh_klines = [list(k) for k in self.sample_klines]
            fresh_klines[-1][0] = int(fresh_klines[-1][0]) + 1_500_000
            fresh_klines[-1][6] = int(fresh_klines[-1][6]) + 1_500_000
            self.engine.gateway.query_local_ollama = lambda **kwargs: {
                "ok": True,
                "model": "qwen3:4b",
                "version": "native",
                "hardware": "CPU",
                "latency_ms": 10.0,
                "cloud_inference": False,
                "proposal": {
                    "action": "HOLD",
                    "symbol": "POLY-BTC-5M",
                    "candle_date": "2026-11-25T18:00:00Z",
                    "justification": "Test HOLD sobrepuesto por Take-Profit.",
                },
                "raw_json": "{}",
                "tools_granted": [],
                "office_desk": {},
            }
            cyc_tp = self.engine.run_mandatory_7step_cycle(
                raw_klines=fresh_klines,
                poly_clob_prob=0.58,
                mode="LIVE",
                now_utc_sec=(int(fresh_klines[-1][6]) // 1000) + 5.0,
            )
            self.assertTrue(cyc_tp["ok"])
            self.assertTrue(cyc_tp["risk"]["take_profit_triggered"])
            self.assertEqual(cyc_tp["risk"]["risk_status"], "TAKE_PROFIT_TRIGGERED")
            self.assertEqual(cyc_tp["risk"]["final_action"], "SELL")
            self.assertEqual(cyc_tp["state"]["position_shares"], 0.0)
            self.assertEqual(cyc_tp["state"]["position_side"], "FLAT")
        finally:
            self.engine.gateway.query_local_ollama = orig_query_fn
            self.engine.set_stake_and_risk_bounds(
                stake_capital_pct=float(orig_stake),
                stop_loss_per_trade_pct=float(orig_sl),
                take_profit_per_trade_pct=float(orig_tp),
            )
            self.engine.reset_paper_capital(clear_live_history=True)


    def test_15_gamma_and_clob_public_price_integration(self):
        """Gamma API descubre el contrato 5m y CLOB API entrega Bid/Ask/Midpoint/L2 en vivo (solo lectura)."""
        import server

        orig_http_get = server.http_get_json
        orig_sync_cache = dict(server.POLY_5M_SYNC_CACHE)
        orig_gamma_cache = dict(server._GAMMA_5M_META_CACHE)

        def fake_http_get(url: str, timeout: int = 6):
            if "api.binance.com/api/v3/time" in url:
                return {"serverTime": 1_764_100_020_000}
            if "gamma-api.polymarket.com/events" in url:
                return [
                    {
                        "title": "Bitcoin Up or Down - 5m Live",
                        "endDate": "2026-11-26T20:00:00Z",
                        "eventMetadata": {"priceToBeat": 91542.5},
                        "markets": [
                            {
                                "clobTokenIds": json.dumps(["tok_up_5m", "tok_down_5m"]),
                                "outcomePrices": json.dumps(["0.51", "0.49"]),
                            }
                        ],
                    }
                ]
            if "clob.polymarket.com/book?token_id=tok_up_5m" in url:
                return {
                    "bids": [{"price": "0.57", "size": "400"}, {"price": "0.56", "size": "600"}],
                    "asks": [{"price": "0.59", "size": "350"}, {"price": "0.60", "size": "500"}],
                }
            if "clob.polymarket.com/book?token_id=tok_down_5m" in url:
                return {
                    "bids": [{"price": "0.41", "size": "380"}],
                    "asks": [{"price": "0.43", "size": "420"}],
                }
            raise ValueError(f"URL inesperada en mock: {url}")

        try:
            server._GAMMA_5M_META_CACHE.update({"ts": 0.0, "slug": "", "meta": None})
            server.http_get_json = fake_http_get
            res = server.fetch_polymarket_5m_live_event(0)
            self.assertEqual(res["clob_source"], "clob_api_live")
            self.assertEqual(res["price_to_beat"], 91542.5)
            self.assertEqual(res["up_token_id"], "tok_up_5m")
            self.assertEqual(res["down_token_id"], "tok_down_5m")
            self.assertAlmostEqual(res["up_best_bid"], 0.57, places=4)
            self.assertAlmostEqual(res["up_best_ask"], 0.59, places=4)
            self.assertAlmostEqual(res["up_mid"], 0.58, places=4)
            self.assertEqual(res["up_cents"], 58)
            self.assertEqual(res["down_cents"], 42)
            self.assertAlmostEqual(res["clob_spread"], 0.02, places=4)
            self.assertGreater(res["clob_depth_usd"], 0.0)
        finally:
            server.http_get_json = orig_http_get
            server.POLY_5M_SYNC_CACHE.clear()
            server.POLY_5M_SYNC_CACHE.update(orig_sync_cache)
            server._GAMMA_5M_META_CACHE.clear()
            server._GAMMA_5M_META_CACHE.update(orig_gamma_cache)


    def test_16_mlp_lags24_xgboost_rl_architecture(self):
        """MLP-Lags24 + XGBoost Prior: causalidad temporal estricta 24D, ensemble estable e inferencia pura."""
        import numpy as np
        from rl_agent import LayaRLAgent

        rng = np.random.default_rng(7)
        X8 = rng.normal(0.0, 1.0, (48, 8))
        enc_a = LayaRLAgent.encode_temporal_features(X8)
        self.assertEqual(enc_a.shape, (48, 24))

        # Causalidad estricta: alterar el futuro [30:] no afecta la codificación [0:30]
        X8_mod = X8.copy()
        X8_mod[30:, :] += 4.5
        enc_b = LayaRLAgent.encode_temporal_features(X8_mod)
        np.testing.assert_allclose(enc_a[:30], enc_b[:30], atol=1e-10)

        agent = LayaRLAgent(state_dim=8, hidden_dim=32, gamma=0.92, lr=0.015)
        self.assertEqual(agent.input_dim, 24)
        self.assertEqual(agent.W1_actor.shape, (24, 32))

        y = (np.arange(48) % 2 == 0).astype(np.float64)
        pk = np.full(48, 0.0016, dtype=np.float64)
        pr = np.linspace(0.45, 0.55, 48, dtype=np.float64)
        out = agent.train_realtime_step(X8, y, pk, pr, epochs_per_update=10)
        self.assertEqual(out["feature_dim"], 24)
        self.assertIn("MLP-Lags24", out["architecture"])
        self.assertEqual(out["probs"].shape, (48,))
        self.assertTrue(np.all((out["probs"] > 0.0) & (out["probs"] < 1.0)))

        # Inferencia pura con entrada 8D conservando episodios y pasos
        ep_before = agent.episodes_trained
        st_before = agent.total_rl_steps
        pure = agent.train_realtime_step(X8, y, pk, pr, epochs_per_update=0)
        self.assertEqual(agent.episodes_trained, ep_before)
        self.assertEqual(agent.total_rl_steps, st_before)
        self.assertEqual(pure["feature_dim"], 24)

        probs_fw, _, _ = agent.forward_actor(X8)
        self.assertEqual(probs_fw.shape, (48, 1))

    def test_17_architectural_audit_fixes_microprice_down_edge_and_locks(self):
        """Auditoría profunda: Stoikov Microprice + OBI ponderado, edge direccional DOWN, tope cuotas 15¢–75¢ y RLock."""
        import threading
        import numpy as np
        import server
        from rl_agent import LayaRLAgent

        # 1. Stoikov Microprice y Weighted OBI multi-nivel
        bids = [{"price": 0.50, "size": 900.0}, {"price": 0.49, "size": 300.0}]
        asks = [{"price": 0.52, "size": 100.0}, {"price": 0.53, "size": 500.0}]
        micro = server._compute_microstructure_metrics(bids, asks)
        self.assertAlmostEqual(micro["mid"], 0.51, places=4)
        self.assertAlmostEqual(micro["microprice"], 0.5180, places=4)
        self.assertGreater(micro["microprice_drift_bps"], 0.0)
        self.assertGreater(micro["weighted_obi"], micro["imbalance"])

        # 2. Edge direccional simétrico para señales DOWN y resguardo de posición DOWN abierta
        self.engine.reset_paper_capital(clear_live_history=True)
        n_bars = 40
        bear_klines = []
        base_ts = int(self.sample_klines[-1][0])
        px = 92000.0
        for i in range(n_bars):
            px_next = px * 0.9975
            vol_i = 120.0 + (i % 5) * 15.0
            bear_klines.append([
                base_ts + i * 300_000,
                f"{px:.2f}",
                f"{px * 1.001:.2f}",
                f"{px_next * 0.999:.2f}",
                f"{px_next:.2f}",
                f"{vol_i:.2f}",
                base_ts + i * 300_000 + 299_999,
                "0", "10", f"{vol_i * 0.25:.2f}", "0", "0"
            ])
            px = px_next

        orig_fw = self.engine.rl_agent.forward_actor
        try:
            self.engine.rl_agent.forward_actor = lambda X: (
                np.full((len(X), 1), 0.90, dtype=np.float64),
                np.zeros((len(X), 32), dtype=np.float64),
                np.zeros((len(X), 32), dtype=np.float64),
            )
            fc_down = self.engine.compute_contract_features_and_forecast(
                closed_klines=bear_klines,
                poly_clob_prob=0.58,
                clob_spread=0.014,
                microprice=0.565,
            )
            self.assertLess(fc_down["model_forecast_prob"], 0.58)
            self.assertEqual(fc_down["target_outcome_side"], "DOWN")
            self.assertGreater(fc_down["directional_net_edge"], 0.015)
            self.assertGreater(fc_down["point2_risk_confidence_pct"], 85.0)
            self.assertTrue(fc_down["dual_85_passed"])

            # Posición DOWN abierta con pronóstico bajista alineado no dispara SELL falso
            self.engine.db.update_state(
                cash_usdc=48000.0,
                position_shares=4000.0,
                position_side="DOWN",
                avg_entry_prob=0.42,
                last_mark_prob=0.42,
                status="RUNNING",
            )
            fc_down_hold = self.engine.compute_contract_features_and_forecast(
                closed_klines=bear_klines,
                poly_clob_prob=0.58,
                clob_spread=0.014,
                microprice=0.565,
            )
            self.assertNotEqual(fc_down_hold["model_signal"], "SELL")
        finally:
            self.engine.rl_agent.forward_actor = orig_fw
            self.engine.reset_paper_capital(clear_live_history=True)

        # 3. Tope determinista de cuotas asimétricas (15¢ a 75¢)
        self.engine.set_human_control("START")
        veto_high = self.engine.evaluate_deterministic_risk(
            llm_action="BUY",
            symbol="POLY-BTC-5M",
            candle_timestamp=1900002100,
            mode="TEST_ODDS",
            poly_clob_prob=0.84,
            data_age_sec=5.0,
            remaining_window_sec=180,
            point1_conf_pct=92.0,
            point2_conf_pct=91.0,
            outcome_side="UP",
        )
        self.assertFalse(veto_high["approved"])
        self.assertEqual(veto_high["risk_status"], "VETO_UNFAVORABLE_ENTRY_ODDS")

        veto_low = self.engine.evaluate_deterministic_risk(
            llm_action="BUY",
            symbol="POLY-BTC-5M",
            candle_timestamp=1900002150,
            mode="TEST_ODDS",
            poly_clob_prob=0.08,
            data_age_sec=5.0,
            remaining_window_sec=180,
            point1_conf_pct=92.0,
            point2_conf_pct=91.0,
            outcome_side="UP",
        )
        self.assertFalse(veto_low["approved"])
        self.assertEqual(veto_low["risk_status"], "VETO_UNFAVORABLE_ENTRY_ODDS")

        ok_mid = self.engine.evaluate_deterministic_risk(
            llm_action="BUY",
            symbol="POLY-BTC-5M",
            candle_timestamp=1900002200,
            mode="TEST_ODDS",
            poly_clob_prob=0.55,
            data_age_sec=5.0,
            remaining_window_sec=180,
            point1_conf_pct=92.0,
            point2_conf_pct=91.0,
            outcome_side="UP",
        )
        self.assertTrue(ok_mid["approved"])
        self.assertEqual(ok_mid["risk_status"], "APPROVED_BUY")

        # 4. Concurrencia thread-safe en LayaRLAgent con RLock
        rng = np.random.default_rng(19)
        X8 = rng.normal(0.0, 1.0, (32, 8))
        y = (np.arange(32) % 2 == 0).astype(np.float64)
        pk = np.full(32, 0.0015, dtype=np.float64)
        pr = np.linspace(0.46, 0.54, 32, dtype=np.float64)
        rl_thread_agent = LayaRLAgent(state_dim=8, hidden_dim=32)
        rl_thread_agent.save_checkpoint = lambda: None

        thread_errors = []

        def _reader_worker():
            try:
                for _ in range(15):
                    p, _, _ = rl_thread_agent.forward_actor(X8)
                    assert p.shape == (32, 1)
                    assert np.all((p > 0.0) & (p < 1.0))
            except Exception as exc:
                thread_errors.append(exc)

        def _trainer_worker():
            try:
                for _ in range(3):
                    res = rl_thread_agent.train_realtime_step(X8, y, pk, pr, epochs_per_update=2)
                    assert len(res["probs"]) == 32
            except Exception as exc:
                thread_errors.append(exc)

        workers = [threading.Thread(target=_reader_worker) for _ in range(4)]
        workers.extend(threading.Thread(target=_trainer_worker) for _ in range(2))
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=15.0)
        self.assertEqual(thread_errors, [])

    def test_18_polymarket_clob_ofi_calculation(self):
        """Cont-Kukanov-Stoikov Order Flow Imbalance (OFI L1) sobre el libro CLOB de Polymarket."""
        import server

        tid = "tok-ofi-test-unit"
        with server._CLOB_OFI_LOCK:
            server._CLOB_OFI_STATE.pop(tid, None)

        try:
            # 1. Primer snapshot inicializa referencia sin pulso OFI
            r0, n0 = server._compute_clob_ofi(tid, best_bid=0.50, bid_size=200.0, best_ask=0.52, ask_size=200.0)
            self.assertEqual(r0, 0.0)
            self.assertEqual(n0, 0.0)

            # 2. Subida de Bid (+liquidez compradora) y consumo/alza de Ask -> OFI fuertemente positivo
            r1, n1 = server._compute_clob_ofi(tid, best_bid=0.51, bid_size=320.0, best_ask=0.53, ask_size=150.0)
            self.assertGreater(r1, 0.0)
            self.assertGreater(n1, 0.0)
            self.assertLessEqual(n1, 1.0)

            # 3. Reset y presión vendedora (caída fuerte de Ask y retiro de Bid) -> OFI negativo
            with server._CLOB_OFI_LOCK:
                server._CLOB_OFI_STATE.pop(tid, None)
            server._compute_clob_ofi(tid, best_bid=0.52, bid_size=250.0, best_ask=0.54, ask_size=180.0)
            r2, n2 = server._compute_clob_ofi(tid, best_bid=0.51, bid_size=120.0, best_ask=0.53, ask_size=360.0)
            self.assertLess(r2, 0.0)
            self.assertLess(n2, 0.0)
            self.assertGreaterEqual(n2, -1.0)
        finally:
            with server._CLOB_OFI_LOCK:
                server._CLOB_OFI_STATE.pop(tid, None)

    def test_19_pattern_explorer_sqlite_and_cio_context(self):
        """Explorador de Patrones: detección causal, Wilson lower-bound, persistencia SQLite y contexto CIO."""
        import os
        import tempfile
        from pattern_explorer import PatternExplorer, classify_candle_pattern, evaluate_pattern_judgment, wilson_lower_bound
        from persistence_db import PolymarketSQLitePersistence

        def _mk_candle(ts, o, h, l, c, v=100.0, tb=50.0):
            return [ts, f"{o:.2f}", f"{h:.2f}", f"{l:.2f}", f"{c:.2f}", f"{v:.2f}", ts + 299_999, "0", "10", f"{tb:.2f}", "0", "0"]

        base_ts = 1700000000000
        # 1. Rechazo de mecha superior -> WICK_REJECTION_REVERSAL con sesgo DOWN
        wick_klines = [_mk_candle(base_ts + i * 300_000, 100000.0, 100120.0, 99920.0, 100020.0) for i in range(12)]
        # Vela actual: rango 500, mecha superior = 400 (80% del rango)
        wick_klines.append(_mk_candle(base_ts + 12 * 300_000, 100050.0, 100500.0, 100000.0, 100100.0, v=150.0, tb=65.0))
        pat_wick = classify_candle_pattern(wick_klines)
        self.assertEqual(pat_wick["pattern_code"], "WICK_REJECTION_REVERSAL")
        self.assertEqual(pat_wick["direction_bias"], "DOWN")

        # 2. Compresión previa + ruptura sólida -> VOLATILITY_SQUEEZE_BREAKOUT
        sq_klines = [_mk_candle(base_ts + i * 300_000, 100000.0, 100200.0, 99800.0, 100040.0) for i in range(10)]
        for j in range(4):
            sq_klines.append(_mk_candle(base_ts + (10 + j) * 300_000, 100040.0, 100090.0, 99990.0, 100050.0))
        # Ruptura alcista amplia (rango 900 >> median ~400) y cuerpo 700 (77.7% del rango)
        sq_klines.append(_mk_candle(base_ts + 14 * 300_000, 100050.0, 100850.0, 99950.0, 100750.0, v=240.0, tb=170.0))
        pat_sq = classify_candle_pattern(sq_klines)
        self.assertEqual(pat_sq["pattern_code"], "VOLATILITY_SQUEEZE_BREAKOUT")
        self.assertEqual(pat_sq["direction_bias"], "UP")

        # 3. Validación estadística Wilson lower bound contra muestras diminutas
        self.assertLess(wilson_lower_bound(2, 2), 0.50)
        j_small, wr_small, w_small = evaluate_pattern_judgment("MOMENTUM_CONTINUATION", wins=2, n_samples=2)
        self.assertEqual(j_small, "NEUTRAL")
        self.assertEqual(wr_small, 100.0)
        self.assertLess(w_small, 54.0)

        j_fav, wr_fav, w_fav = evaluate_pattern_judgment("VOLATILITY_SQUEEZE_BREAKOUT", wins=19, n_samples=25)
        self.assertEqual(j_fav, "FAVORABLE")
        self.assertGreaterEqual(w_fav, 54.0)

        j_trap, wr_trap, _ = evaluate_pattern_judgment("WICK_REJECTION_REVERSAL", wins=4, n_samples=20)
        self.assertEqual(j_trap, "TRAP_AVOID")
        self.assertLess(wr_trap, 44.0)

        # 4. Persistencia SQLite real de pattern_outcomes y fusión en PatternExplorer
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_db_path = os.path.join(tmpd, "pattern_test.db")
            tmp_db = PolymarketSQLitePersistence(db_path=tmp_db_path, initial_capital=50000.0)
            for idx in range(10):
                tmp_db.record_pattern_outcome(
                    pattern_code="VOLATILITY_SQUEEZE_BREAKOUT",
                    direction="UP",
                    vol_regime="HIGH_VOL",
                    won=(idx < 8),
                    pnl_usdc=45.0 if idx < 8 else -30.0,
                    candle_timestamp=1900000000 + idx * 300,
                )
            db_summary = tmp_db.get_pattern_summary()
            self.assertIn("VOLATILITY_SQUEEZE_BREAKOUT", db_summary)
            self.assertEqual(db_summary["VOLATILITY_SQUEEZE_BREAKOUT"]["n"], 10)
            self.assertEqual(db_summary["VOLATILITY_SQUEEZE_BREAKOUT"]["wins"], 8)
            self.assertAlmostEqual(db_summary["VOLATILITY_SQUEEZE_BREAKOUT"]["win_rate_pct"], 80.0, places=1)

            explorer = PatternExplorer()
            analysis = explorer.analyze(closed_klines=sq_klines, db_stats=db_summary)
            self.assertEqual(analysis["active_pattern"], "VOLATILITY_SQUEEZE_BREAKOUT")
            self.assertGreaterEqual(analysis["sqlite_samples"], 10)
            self.assertIn("top_patterns", analysis)

        # 5. Inyección en run_mandatory_7step_cycle y get_full_dashboard_payload
        self.engine.reset_paper_capital(clear_live_history=True)
        self.engine.set_human_control("START")
        last_close_sec = int(self.sample_klines[-2][6]) // 1000
        report = self.engine.run_mandatory_7step_cycle(
            raw_klines=self.sample_klines,
            poly_clob_prob=0.52,
            mode="TEST_PATTERN",
            now_utc_sec=last_close_sec + 10,
            remaining_window_sec=180,
        )
        self.assertTrue(report["ok"])
        self.assertIn("pattern_explorer", report)
        pe = report["pattern_explorer"]
        for req_key in ("active_pattern", "pattern_label", "direction_bias", "vol_regime", "n_samples", "win_rate_pct", "wilson_lower_pct", "judgment", "summary_note", "top_patterns"):
            self.assertIn(req_key, pe)

        dash_payload = self.engine.get_full_dashboard_payload(raw_klines=self.sample_klines, poly_clob_prob=0.52)
        self.assertIn("pattern_explorer", dash_payload)
        self.engine.reset_paper_capital(clear_live_history=True)

    def test_20_immutable_sha256_audit_chain_agent_weights_and_prompt_version(self):
        """Rúbrica Criterios 1 y 4: bitácora inmutable SHA-256, detección de alteración, pesos auditados y prompts versionados."""
        import json
        import os
        import tempfile
        import ollama_gateway
        from persistence_db import PolymarketSQLitePersistence

        self.assertEqual(ollama_gateway.CIO_PROMPT_VERSION, "2.0.0")
        with open(os.path.join(BASE_DIR, "config", "llm_config.json"), "r", encoding="utf-8") as f:
            llm_cfg = json.load(f)
        self.assertEqual(llm_cfg.get("prompt_version"), "2.0.0")

        with tempfile.TemporaryDirectory() as tmpd:
            db_path = os.path.join(tmpd, "audit_chain.db")
            pdb = PolymarketSQLitePersistence(db_path=db_path, initial_capital=50000.0)
            dec_id = pdb.record_decision(
                {
                    "cycle_num": 1,
                    "mode": "TEST_AUDIT",
                    "symbol": "POLY-BTC-5M",
                    "candle_timestamp": 1900000300,
                    "candle_iso": "2026-11-28T00:05:00Z",
                    "data_age_sec": 5.0,
                    "btc_close": 90000.0,
                    "poly_clob_prob": 0.52,
                    "model_forecast_prob": 0.61,
                    "model_forecast_btc": 90150.0,
                    "model_signal": "BUY",
                    "indicators": {"taker_buy_ratio_5m": 0.62},
                    "llm_model": "qwen3:4b",
                    "llm_version": "ollama-native",
                    "llm_hardware": "Local",
                    "llm_latency_ms": 120.0,
                    "llm_action": "BUY",
                    "llm_justification": "Laya-1 UP y Laya-2 OPTIMAL.",
                    "llm_raw_json": "{}",
                    "risk_approved": True,
                    "risk_status": "APPROVED_BUY",
                    "risk_reason": "OK",
                    "final_action": "BUY",
                    "cash_after_usdc": 47500.0,
                    "position_shares_after": 4800.0,
                    "equity_after_usdc": 50000.0,
                }
            )
            pdb.record_paper_order(
                {
                    "decision_id": dec_id,
                    "mode": "TEST_AUDIT",
                    "symbol": "POLY-BTC-5M",
                    "candle_timestamp": 1900000300,
                    "candle_iso": "2026-11-28T00:05:00Z",
                    "side": "BUY",
                    "outcome_side": "UP",
                    "status": "EXECUTED",
                    "requested_usdc": 2500.0,
                    "executed_usdc": 2500.0,
                    "exec_price_prob": 0.52,
                    "slippage_bps": 15.0,
                    "shares_delta": 4807.69,
                    "fee_rate_pct": 0.0,
                    "fee_usdc": 0.0,
                    "realized_pnl_usdc": 0.0,
                    "cash_after_usdc": 47500.0,
                    "position_shares_after": 4807.69,
                    "equity_after_usdc": 50000.0,
                    "reason": "APPROVED_BUY",
                }
            )
            pdb.record_agent_weight_audit(
                weights={"laya_1": 0.48, "laya_2": 0.34, "pattern_explorer": 0.18},
                accuracy={"laya_1": 0.68, "laya_2": 0.62, "pattern_explorer": 0.55},
                sample_size=12,
                trigger_reason="UNIT_TEST",
            )

            chain_ok = pdb.verify_audit_chain()
            self.assertTrue(chain_ok["valid"])
            self.assertEqual(chain_ok["total_entries"], 3)
            self.assertEqual(len(chain_ok["head_hash"]), 64)

            trace = pdb.reconstruct_decision_trace(decision_id=dec_id)
            self.assertTrue(trace["found"])
            self.assertEqual(len(trace["orders"]), 1)
            self.assertGreaterEqual(len(trace["audit_entries"]), 2)
            self.assertEqual(len(pdb.get_agent_weight_history(limit=5)), 1)

            # Verificar detección criptográfica de alteración (tampering)
            with pdb._connect() as conn:
                conn.execute("UPDATE immutable_audit_log SET payload_json = '{\"tampered\":true}' WHERE seq = 1")
                conn.commit()
            chain_bad = pdb.verify_audit_chain()
            self.assertFalse(chain_bad["valid"])
            self.assertEqual(chain_bad["broken_seq"], 1)
            self.assertEqual(chain_bad["reason"], "ENTRY_HASH_TAMPERED")

    def test_21_shared_strategy_rules_bracket_oco_and_financial_metrics(self):
        """Rúbrica Criterios 2 y 5: reglas compartidas Long/Short sintético, Bracket/OCO, Quarter-Kelly y métricas con costos."""
        import numpy as np
        from paper_trading_sim import run_paper_trading_simulation
        from strategy_rules import (
            build_bracket_order_plan,
            calc_polymarket_fee_usd,
            compute_financial_metrics,
            compute_quarter_kelly_size,
            evaluate_bracket_exit,
            evaluate_entry_rules,
        )

        # 1. Reglas de entrada simétricas LONG (UP) y SHORT sintético sin margen (DOWN)
        e_long = evaluate_entry_rules(model_prob_up=0.64, market_prob_up=0.52, clob_spread=0.010, remaining_window_sec=200)
        self.assertTrue(e_long["allow_entry"])
        self.assertEqual(e_long["direction"], "UP")
        self.assertEqual(e_long["exposure_mode"], "LONG_UP")

        e_short = evaluate_entry_rules(model_prob_up=0.36, market_prob_up=0.50, clob_spread=0.010, remaining_window_sec=200)
        self.assertTrue(e_short["allow_entry"])
        self.assertEqual(e_short["direction"], "DOWN")
        self.assertEqual(e_short["exposure_mode"], "SHORT_DOWN_SYNTHETIC")

        e_lock = evaluate_entry_rules(model_prob_up=0.64, market_prob_up=0.52, clob_spread=0.010, remaining_window_sec=40)
        self.assertFalse(e_lock["allow_entry"])
        self.assertIn("LAST_MINUTE_LOCKOUT", e_lock["veto_reasons"])

        # 2. Kelly fraccional (<= 0.5) + plan Bracket/OCO definido ANTES de entrar
        kelly = compute_quarter_kelly_size(bankroll_usd=1000.0, win_prob=0.65, entry_prob=0.52, kelly_mult=0.25)
        self.assertLessEqual(kelly["kelly_multiplier"], 0.50)
        self.assertGreater(kelly["stake_usd"], 0.0)

        plan = build_bracket_order_plan(direction="DOWN", entry_prob=0.50, stake_usd=50.0, stop_loss_pct=12.0, take_profit_pct=12.0, max_hold_sec=240)
        self.assertEqual(plan["order_type"], "BRACKET_OCO")
        self.assertLess(plan["sl_prob"], plan["entry_prob"])
        self.assertGreater(plan["tp_prob"], plan["entry_prob"])
        self.assertEqual(plan["max_hold_sec"], 240)
        self.assertIn("Invalidar", plan["invalidation_rule"])

        # 3. Las 4 salidas Bracket/OCO: STOP_LOSS, TAKE_PROFIT, MAX_HOLD_TIME, INVALIDATION
        self.assertEqual(evaluate_bracket_exit(0.50, 0.43, elapsed_sec=30)["exit_reason"], "STOP_LOSS")
        self.assertEqual(evaluate_bracket_exit(0.50, 0.57, elapsed_sec=30)["exit_reason"], "TAKE_PROFIT")
        self.assertEqual(evaluate_bracket_exit(0.50, 0.51, elapsed_sec=260, max_hold_sec=240)["exit_reason"], "MAX_HOLD_TIME")
        self.assertEqual(evaluate_bracket_exit(0.50, 0.50, elapsed_sec=30, model_adverse=True)["exit_reason"], "INVALIDATION")

        # 4. Costos Maker vs Taker y métricas financieras completas
        self.assertEqual(calc_polymarket_fee_usd(100.0, 0.50, is_maker=True), 0.0)
        self.assertGreater(calc_polymarket_fee_usd(100.0, 0.50, is_maker=False), 0.0)

        fin = compute_financial_metrics([12.0, -6.0, 15.0, -5.0, 10.0], [1000.0, 1012.0, 1006.0, 1021.0, 1016.0, 1026.0], 1000.0, total_fees_usd=1.25, total_slippage_usd=0.85)
        for k in ("win_rate_pct", "expectancy_usd", "profit_factor", "sharpe_ratio", "sortino_ratio", "calmar_ratio", "max_drawdown_pct", "total_fees_usd", "total_slippage_usd"):
            self.assertIn(k, fin)
        self.assertGreater(fin["expectancy_usd"], 0.0)

        # 5. run_paper_trading_simulation usa strategy_rules y expone métricas con costos
        n = len(self.sample_klines)
        sim_out = run_paper_trading_simulation(
            klines=self.sample_klines,
            poly_real=np.full(n, 0.50),
            parkinson_vol=np.linspace(0.0008, 0.0025, n),
            laya_confidence=np.full(n, 0.72),
            laya_model_curve=np.full(n, 0.62),
            optimal_threshold=0.55,
            clob_spread=0.012,
            initial_bankroll=1000.0,
        )
        for k in ("expectancy_usd", "profit_factor", "sharpe_ratio", "sortino_ratio", "calmar_ratio", "total_fees_usd", "total_slippage_usd"):
            self.assertIn(k, sim_out)

    def test_22_walk_forward_model_benchmark_calibration_and_ci_deliverables(self):
        """Rúbrica Criterio 3 y Entregables 1–5: Walk-Forward OOS sin fuga, ML vs DL vs líneas base, calibración y CI."""
        import json
        import os
        from model_evaluation import run_walk_forward_benchmark

        rep = run_walk_forward_benchmark()
        self.assertTrue(rep["no_lookahead_verified"])
        self.assertEqual(rep["split"]["scaler_fit_scope"], "TRAIN_ONLY")
        self.assertEqual(rep["split"]["calibration_fit_scope"], "VAL_ONLY")
        self.assertTrue(rep["summary_checks"]["beats_baseline_oos"])
        for m_key in ("baseline_majority", "baseline_buy_and_hold", "ml_logistic_l2", "dl_laya_mlp_lags24_xgb"):
            self.assertIn(m_key, rep["models"])
            self.assertIn("brier_after_cal", rep["models"][m_key])
            self.assertIn("ece_oos", rep["models"][m_key])
            self.assertIn("trading_oos_post_costs", rep["models"][m_key])

        # Verificar existencia de CI y todos los entregables obligatorios
        required_files = [
            ".github/workflows/ci.yml",
            ".env.example",
            "start.ps1",
            "start.sh",
            "docs/ARQUITECTURA_Y_FLUJO.md",
            "docs/INFORME_ESTRATEGIA_TRADING.md",
            "docs/REPORTE_MODELO_ML_DL.md",
            "docs/DEMO_VIVO_10MIN_TRAZABILIDAD.md",
            "notebooks/modelo_validacion_y_calibracion.ipynb",
            "evidence/model_benchmark_report.json",
            "evidence/traced_decision_e2e.json",
        ]
        for rel in required_files:
            full_p = os.path.join(BASE_DIR, rel)
            self.assertTrue(os.path.exists(full_p), f"Falta entregable requerido: {rel}")

        with open(os.path.join(BASE_DIR, "notebooks", "modelo_validacion_y_calibracion.ipynb"), "r", encoding="utf-8") as nf:
            nb = json.load(nf)
        self.assertGreaterEqual(len(nb.get("cells", [])), 4)

        with open(os.path.join(BASE_DIR, "evidence", "traced_decision_e2e.json"), "r", encoding="utf-8") as ef:
            e2e = json.load(ef)
        self.assertTrue(e2e["immutable_chain_verification"]["valid"])
        self.assertGreaterEqual(e2e["immutable_chain_verification"]["total_entries"], 4)

    def test_23_quant_strategies_black_scholes_regime_and_patterns(self):
        """Estrategias Cuantitativas v2.1: Black-Scholes digital, causalidad VWAP/RSI7, 4 playbooks, patrones y retención a expiración."""
        from quant_strategies import (
            black_scholes_binary_prob,
            compute_btc_microstructure_indicators,
            evaluate_multi_strategy_alpha,
        )
        from pattern_explorer import classify_candle_pattern
        from strategy_rules import evaluate_breakeven_trailing_exit

        # 1. Black-Scholes Digital Option monotonicity & gamma-pin
        bs_up = black_scholes_binary_prob(spot_price=90200.0, strike_price=90000.0, remaining_sec=180, sigma_5m=0.0012)
        bs_dn = black_scholes_binary_prob(spot_price=89800.0, strike_price=90000.0, remaining_sec=180, sigma_5m=0.0012)
        bs_pin = black_scholes_binary_prob(spot_price=90005.0, strike_price=90000.0, remaining_sec=50, sigma_5m=0.0012)
        self.assertGreater(bs_up["bs_prob_up"], 0.65)
        self.assertLess(bs_dn["bs_prob_up"], 0.35)
        self.assertTrue(bs_pin["gamma_risk"])

        # 2. Causalidad estricta sin look-ahead en compute_btc_microstructure_indicators
        pref_a = compute_btc_microstructure_indicators(self.sample_klines[:40])
        mutated = [list(r) for r in self.sample_klines[:60]]
        for idx in range(40, 60):
            mutated[idx][4] = str(float(mutated[idx][4]) + 1500.0)
        pref_b = compute_btc_microstructure_indicators(mutated[:40])
        self.assertEqual(pref_a, pref_b)

        # 3. Playbooks: DISLOCATION_BS_ARB, HIGH_VOL_MOMENTUM, LOW_VOL_MEAN_REVERSION, LIQUIDITY_SWEEP_REVERSAL
        base_ts = int(self.sample_klines[-1][0])
        # a) Dislocation BS Arb
        qa_disloc = evaluate_multi_strategy_alpha(
            closed_klines=self.sample_klines[-40:],
            poly_clob_prob=0.50,
            strike_price=float(self.sample_klines[-2][4]) - 220.0,
            remaining_window_sec=180,
        )
        self.assertEqual(qa_disloc["active_strategy"], "DISLOCATION_BS_ARB")
        self.assertEqual(qa_disloc["signal_direction"], "UP")
        self.assertGreater(qa_disloc["maker_edge_pct"], 0.0)

        # b) Liquidity Sweep Reversal (Bear Sweep)
        sweep_bars = []
        px = 90000.0
        for i in range(25):
            o = px
            c = px + 8.0
            h = c + 4.0
            l = o - 4.0
            sweep_bars.append([base_ts + i * 300_000, o, h, l, c, 100.0, base_ts + i * 300_000 + 299_999, 0, 10, 50.0, 0, 0])
            px = c
        prev_hi = max(b[2] for b in sweep_bars[-6:])
        # Última vela barre prev_hi con mecha superior ~44% (0.38 <= wick < 0.55) y cierra debajo de prev_hi
        sweep_bars.append([base_ts + 25 * 300_000, prev_hi - 20.0, prev_hi + 12.0, prev_hi - 22.0, prev_hi - 3.0, 140.0, base_ts + 25 * 300_000 + 299_999, 0, 10, 62.0, 0, 0])
        pat_sweep = classify_candle_pattern(sweep_bars)
        self.assertEqual(pat_sweep["pattern_code"], "LIQUIDITY_SWEEP_REVERSAL")
        self.assertEqual(pat_sweep["direction_bias"], "DOWN")
        qa_sweep = evaluate_multi_strategy_alpha(
            closed_klines=sweep_bars,
            poly_clob_prob=0.50,
            strike_price=prev_hi - 3.0,
            remaining_window_sec=180,
        )
        self.assertEqual(qa_sweep["active_strategy"], "LIQUIDITY_SWEEP_REVERSAL")
        self.assertEqual(qa_sweep["signal_direction"], "DOWN")

        # c) High Vol Momentum
        mom_bars = []
        px = 90000.0
        for i in range(30):
            step = 5.0 if i < 25 else 75.0
            o = px
            c = px + step
            h = c + (2.0 if i < 25 else 15.0)
            l = o - (2.0 if i < 25 else 5.0)
            tb = 52.0 if i < 25 else 130.0
            vol = 100.0 if i < 25 else 180.0
            mom_bars.append([base_ts + i * 300_000, o, h, l, c, vol, base_ts + i * 300_000 + 299_999, 0, 10, tb, 0, 0])
            px = c
        qa_mom = evaluate_multi_strategy_alpha(
            closed_klines=mom_bars,
            poly_clob_prob=0.50,
            strike_price=px,
            remaining_window_sec=180,
        )
        self.assertEqual(qa_mom["active_strategy"], "HIGH_VOL_MOMENTUM")
        self.assertEqual(qa_mom["signal_direction"], "UP")

        # d) Low Vol Mean Reversion (flujo calmado en sobrecompra extrema VWAP + RSI7)
        mr_bars = []
        px = 90000.0
        for i in range(28):
            step = 1.0 if i < 22 else 22.0
            o = px
            c = px + step
            mr_bars.append([base_ts + i * 300_000, o, c + 3.0, o - 3.0, c, 100.0, base_ts + i * 300_000 + 299_999, 0, 10, 50.0, 0, 0])
            px = c
        qa_mr = evaluate_multi_strategy_alpha(
            closed_klines=mr_bars,
            poly_clob_prob=0.50,
            strike_price=px,
            remaining_window_sec=180,
        )
        self.assertEqual(qa_mr["active_strategy"], "LOW_VOL_MEAN_REVERSION")
        self.assertEqual(qa_mr["signal_direction"], "DOWN")

        # e) Engulfing Flow Breakout pattern
        eng_bars = list(sweep_bars[:-1])
        # Hacer la barra previa bajista con cuerpo de 10 y la última alcista envolvente con cuerpo de 30 y flujo comprador
        po = eng_bars[-1][4]
        eng_bars.append([base_ts + 25 * 300_000, po, po + 2.0, po - 12.0, po - 10.0, 100.0, base_ts + 25 * 300_000 + 299_999, 0, 10, 46.0, 0, 0])
        eng_bars.append([base_ts + 26 * 300_000, po - 10.0, po + 22.0, po - 11.0, po + 20.0, 180.0, base_ts + 26 * 300_000 + 299_999, 0, 10, 125.0, 0, 0])
        pat_eng = classify_candle_pattern(eng_bars)
        self.assertEqual(pat_eng["pattern_code"], "ENGULFING_FLOW_BREAKOUT")
        self.assertEqual(pat_eng["direction_bias"], "UP")

        # 4. Smart Hold-to-Expiry & Breakeven Lock en strategy_rules
        hold_res = evaluate_breakeven_trailing_exit(
            entry_prob=0.50, current_mark_prob=0.58, peak_roi_pct=16.0,
            elapsed_sec=140.0, remaining_window_sec=45, bs_fair_prob=0.88,
        )
        self.assertFalse(hold_res["should_exit"])
        self.assertEqual(hold_res["exit_reason"], "HOLD_TO_EXPIRY")

        be_res = evaluate_breakeven_trailing_exit(
            entry_prob=0.50, current_mark_prob=0.504, peak_roi_pct=9.5,
            elapsed_sec=60.0, remaining_window_sec=150, bs_fair_prob=0.55,
        )
        self.assertTrue(be_res["should_exit"])
        self.assertEqual(be_res["exit_reason"], "BREAKEVEN_LOCK")

        # 5. Propagación end-to-end de quant_alpha en ciclo de 7 pasos
        self.engine.reset_paper_capital(clear_live_history=True)
        self.engine.set_human_control("START")
        last_close_sec = int(self.sample_klines[-2][6]) // 1000
        rep_qa = self.engine.run_mandatory_7step_cycle(
            raw_klines=self.sample_klines,
            poly_clob_prob=0.52,
            mode="TEST_QUANT_ALPHA",
            now_utc_sec=last_close_sec + 10,
            remaining_window_sec=180,
        )
        self.assertTrue(rep_qa["ok"])
        self.assertIn("quant_alpha", rep_qa)
        self.assertIn("active_strategy", rep_qa["quant_alpha"])
        self.assertIn("bs_fair_prob_up", rep_qa["quant_alpha"])
        self.engine.reset_paper_capital(clear_live_history=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

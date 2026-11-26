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


if __name__ == "__main__":
    unittest.main(verbosity=2)

import hashlib
import json
import math
import os
import secrets
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from rl_agent import LayaRLAgent
from agents_orchestrator import LayaMultiAgentOrchestrator
from paper_trading_sim import LivePaperBetEngine, run_paper_trading_simulation
from polymarket_final_agent import PolymarketFinalAgentEngine

PORT = 8050
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Token de sesión HttpOnly generado exclusivamente en memoria del servidor (nunca expuesto en código UI ni VITE_)
SERVER_UI_SESSION_TOKEN = hashlib.sha256(
    (os.environ.get("LAYA_BACKEND_API_KEY", "laya-local") + secrets.token_hex(16)).encode("utf-8")
).hexdigest()

# Credenciales públicas (Sin API Key privada expuesta a IA ni al navegador)
# Instancia persistente del Agente RL, Orquestador Multi-Agente, Simulador y Motor Final de Rúbrica
RL_AGENT = LayaRLAgent(state_dim=8, hidden_dim=32, gamma=0.92, lr=0.015)
ORCHESTRATOR = LayaMultiAgentOrchestrator(rl_agent=RL_AGENT)
LIVE_BET_ENGINE = LivePaperBetEngine()
FINAL_AGENT = PolymarketFinalAgentEngine(rl_agent=RL_AGENT)
_LAST_RL_TRAINED_CANDLE_TS = 0
_SCALER_MEAN = None
_SCALER_STD = None
_SCALER_PATH = os.path.join(BASE_DIR, "checkpoints", "laya_scaler_v1.json")
if os.path.exists(_SCALER_PATH):
    try:
        with open(_SCALER_PATH, "r", encoding="utf-8") as _sf:
            _sc_data = json.load(_sf)
            if isinstance(_sc_data.get("mean"), list) and len(_sc_data["mean"]) == 8:
                _SCALER_MEAN = np.array(_sc_data["mean"], dtype=np.float64)
            if isinstance(_sc_data.get("std"), list) and len(_sc_data["std"]) == 8:
                _SCALER_STD = np.maximum(np.array(_sc_data["std"], dtype=np.float64), 1e-6)
    except Exception:
        _SCALER_MEAN = None
        _SCALER_STD = None
CACHED_MARKETS = []
FAST_CACHE = {"ts": 0.0, "book_ts": 0.0, "token_id": "", "klines": None, "poly_hist": None, "book": None}
_COMPARE_CACHE_LOCK = threading.Lock()
_COMPARE_CACHE = {"ts": 0.0, "key": "", "data": None}
_COMPARE_CACHE_TTL_SEC = 5.0


def _reset_live_simulator_accounts(initial_bankroll: float = 1000.0) -> dict:
    """Reinicia cuentas simuladas de $1,000 e invalida el caché de /api/compare."""
    LIVE_BET_ENGINE.reset_account()
    exec_state = ORCHESTRATOR.executor.reset_account(initial_bankroll=initial_bankroll)
    with _COMPARE_CACHE_LOCK:
        _COMPARE_CACHE["ts"] = 0.0
        _COMPARE_CACHE["data"] = None
    return exec_state
ATOMIC_CLOCK_OFFSET_SEC = 0.0
LAST_ATOMIC_SYNC_TS = 0.0
POLY_5M_SYNC_CACHE = {
    "ts": 0.0,
    "window_ts": 0,
    "slug": "",
    "title": "Bitcoin Up or Down - 5m",
    "price_to_beat": None,
    "up_token_id": "",
    "down_token_id": "",
    "up_cents": 50,
    "down_cents": 50,
    "up_mid": 0.50,
    "up_best_bid": None,
    "up_best_ask": None,
    "down_best_bid": None,
    "down_best_ask": None,
    "up_microprice": 0.50,
    "down_microprice": 0.50,
    "microprice_drift_bps": 0.0,
    "clob_spread": 0.015,
    "clob_imbalance": 0.0,
    "weighted_obi": 0.0,
    "clob_ofi_raw": 0.0,
    "clob_ofi_norm": 0.0,
    "clob_depth_usd": 0.0,
    "book_overround": 0.015,
    "book_toxic": False,
    "clob_source": "init",
    "up_bids": [],
    "up_asks": [],
    "down_bids": [],
    "down_asks": [],
    "end_date": "",
    "atomic_server_ms": 0,
    "pc_clock_drift_sec": 0.0,
    "remaining_window_sec": 180,
    "last_minute_locked": False,
}
_GAMMA_5M_META_CACHE = {"ts": 0.0, "slug": "", "meta": None}
_CLOB_FETCH_POOL = ThreadPoolExecutor(max_workers=2)
_CLOB_OFI_LOCK = threading.Lock()
_CLOB_OFI_STATE: dict[str, dict] = {}

_SERVER_HTTP_SESSION_LOCK = threading.Lock()
_SERVER_HTTP_SESSION = None


def _get_server_http_session() -> requests.Session:
    """Sesión HTTP persistente (`keep-alive`) compartida para Binance y Polymarket CLOB/Gamma."""
    global _SERVER_HTTP_SESSION
    with _SERVER_HTTP_SESSION_LOCK:
        if _SERVER_HTTP_SESSION is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=10, pool_maxsize=20, max_retries=0)
            sess.mount("http://", adapter)
            sess.mount("https://", adapter)
            sess.headers.update(
                {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Laya-Polymarket-Public/5.0",
                    "Accept": "application/json",
                    "Connection": "keep-alive",
                }
            )
            _SERVER_HTTP_SESSION = sess
        return _SERVER_HTTP_SESSION


def http_get_json(url: str, timeout: int = 6):
    sess = _get_server_http_session()
    resp = sess.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def sync_atomic_clock():
    """
    Sincroniza el reloj contra el servidor UTC atómico real (Binance / Polymarket)
    para eliminar el desfase del reloj local de Windows (~2m 37s adelantado).
    """
    global ATOMIC_CLOCK_OFFSET_SEC, LAST_ATOMIC_SYNC_TS
    now_local = time.time()
    if (now_local - LAST_ATOMIC_SYNC_TS) < 20.0 and ATOMIC_CLOCK_OFFSET_SEC != 0.0:
        return ATOMIC_CLOCK_OFFSET_SEC
    try:
        t0 = time.time()
        data = http_get_json("https://api.binance.com/api/v3/time", timeout=3)
        t1 = time.time()
        srv_sec = float(data["serverTime"]) / 1000.0 + (t1 - t0) * 0.5
        ATOMIC_CLOCK_OFFSET_SEC = srv_sec - t1
        LAST_ATOMIC_SYNC_TS = t1
    except Exception:
        pass
    return ATOMIC_CLOCK_OFFSET_SEC


def atomic_now() -> float:
    return time.time() + ATOMIC_CLOCK_OFFSET_SEC


def _compute_microstructure_metrics(bids: list, asks: list) -> dict:
    """
    Calcula métricas reales de microestructura CLOB L2:
    - Midpoint clásico y spread Best Bid / Best Ask.
    - Stoikov Microprice ponderado por volumen L1: M_t = (V_ask * P_bid + V_bid * P_ask) / (V_bid + V_ask).
    - Weighted OBI multi-nivel con decaimiento exponencial sobre el Top-5 del libro.
    """
    best_bid = float(bids[0]["price"])
    best_ask = float(asks[0]["price"])
    mid = round((best_bid + best_ask) / 2.0, 4)
    spread = round(max(0.001, best_ask - best_bid), 4)

    b0_sz = max(0.0, float(bids[0]["size"]))
    a0_sz = max(0.0, float(asks[0]["size"]))
    if (b0_sz + a0_sz) > 0.0:
        microprice = round((a0_sz * best_bid + b0_sz * best_ask) / (b0_sz + a0_sz + 1e-8), 4)
    else:
        microprice = mid
    microprice_drift_bps = round((microprice - mid) * 10000.0, 2)

    bv = sum(float(b["size"]) for b in bids)
    av = sum(float(a["size"]) for a in asks)
    imbalance = round((bv - av) / (bv + av + 1e-8), 4)

    level_weights = (1.0, 0.65, 0.42, 0.27, 0.18)
    wb = sum(level_weights[idx] * float(lvl["size"]) for idx, lvl in enumerate(bids[:5]))
    wa = sum(level_weights[idx] * float(lvl["size"]) for idx, lvl in enumerate(asks[:5]))
    weighted_obi = round((wb - wa) / (wb + wa + 1e-8), 4)

    depth_usd = round(
        sum(float(b["price"]) * float(b["size"]) for b in bids)
        + sum(float(a["price"]) * float(a["size"]) for a in asks),
        2,
    )
    return {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": mid,
        "microprice": microprice,
        "microprice_drift_bps": microprice_drift_bps,
        "spread": spread,
        "imbalance": imbalance,
        "weighted_obi": weighted_obi,
        "depth_usd": depth_usd,
    }


def _compute_clob_ofi(
    token_id: str,
    best_bid: float,
    bid_size: float,
    best_ask: float,
    ask_size: float,
) -> tuple[float, float]:
    """
    Order Flow Imbalance (OFI, Cont-Kukanov-Stoikov) de Nivel 1 sobre el CLOB de Polymarket:
    mide presión neta de flujo entrante (altas de Bids vs bajas de Asks) en una ventana móvil.
    """
    clean_tid = str(token_id or "").strip()
    if not clean_tid:
        return 0.0, 0.0
    now_ts = time.time()
    with _CLOB_OFI_LOCK:
        st = _CLOB_OFI_STATE.get(clean_tid)
        if st is None:
            _CLOB_OFI_STATE[clean_tid] = {
                "prev_bid_p": float(best_bid),
                "prev_bid_s": float(bid_size),
                "prev_ask_p": float(best_ask),
                "prev_ask_s": float(ask_size),
                "window": deque(maxlen=20),
                "ts": now_ts,
            }
            return 0.0, 0.0

        prev_bp = st["prev_bid_p"]
        prev_bs = st["prev_bid_s"]
        prev_ap = st["prev_ask_p"]
        prev_as = st["prev_ask_s"]

        if best_bid > prev_bp:
            d_bid = float(bid_size)
        elif abs(best_bid - prev_bp) <= 1e-6:
            d_bid = float(bid_size) - prev_bs
        else:
            d_bid = -prev_bs

        if best_ask > prev_ap:
            d_ask = -prev_as
        elif abs(best_ask - prev_ap) <= 1e-6:
            d_ask = float(ask_size) - prev_as
        else:
            d_ask = float(ask_size)

        ofi_step = d_bid - d_ask
        l1_depth = max(1.0, float(bid_size) + float(ask_size))
        win: deque = st["window"]
        win.append((ofi_step, l1_depth))

        st["prev_bid_p"] = float(best_bid)
        st["prev_bid_s"] = float(bid_size)
        st["prev_ask_p"] = float(best_ask)
        st["prev_ask_s"] = float(ask_size)
        st["ts"] = now_ts

        ofi_sum = float(sum(item[0] for item in win))
        avg_depth = float(sum(item[1] for item in win)) / max(1, len(win))
        ofi_norm = float(np.clip(ofi_sum / (avg_depth * 3.0 + 1e-8), -1.0, 1.0))
        return round(ofi_sum, 2), round(ofi_norm, 4)


def _fetch_clob_token_quote(token_id: str) -> dict | None:
    """
    Consulta la API pública del CLOB de Polymarket (`https://clob.polymarket.com`) en modo
    solo lectura para obtener Best Bid, Best Ask, Midpoint, Stoikov Microprice, Spread, Weighted OBI, OFI y L2.
    """
    clean_tid = str(token_id or "").strip()
    if not clean_tid:
        return None
    try:
        book = http_get_json(f"https://clob.polymarket.com/book?token_id={clean_tid}", timeout=3)
        bids = sorted(
            [
                {"price": round(float(b["price"]), 4), "size": round(float(b["size"]), 1)}
                for b in (book.get("bids") or [])
                if b.get("price") is not None and b.get("size") is not None
            ],
            key=lambda x: x["price"],
            reverse=True,
        )[:5]
        asks = sorted(
            [
                {"price": round(float(a["price"]), 4), "size": round(float(a["size"]), 1)}
                for a in (book.get("asks") or [])
                if a.get("price") is not None and a.get("size") is not None
            ],
            key=lambda x: x["price"],
        )[:5]
        if bids and asks:
            m = _compute_microstructure_metrics(bids, asks)
            ofi_raw, ofi_norm = _compute_clob_ofi(
                clean_tid,
                best_bid=bids[0]["price"],
                bid_size=bids[0]["size"],
                best_ask=asks[0]["price"],
                ask_size=asks[0]["size"],
            )
            return {
                "best_bid": m["best_bid"],
                "best_ask": m["best_ask"],
                "mid": m["mid"],
                "microprice": m["microprice"],
                "microprice_drift_bps": m["microprice_drift_bps"],
                "spread": m["spread"],
                "imbalance": m["imbalance"],
                "weighted_obi": m["weighted_obi"],
                "ofi_raw": ofi_raw,
                "ofi_norm": ofi_norm,
                "depth_usd": m["depth_usd"],
                "bids": bids,
                "asks": asks,
            }
    except Exception:
        pass

    try:
        mid_resp = http_get_json(f"https://clob.polymarket.com/midpoint?token_id={clean_tid}", timeout=2)
        raw_mid = mid_resp.get("mid")
        if raw_mid is not None:
            mid = round(float(np.clip(float(raw_mid), 0.01, 0.99)), 4)
            return {
                "best_bid": round(max(0.01, mid - 0.005), 4),
                "best_ask": round(min(0.99, mid + 0.005), 4),
                "mid": mid,
                "microprice": mid,
                "microprice_drift_bps": 0.0,
                "spread": 0.01,
                "imbalance": 0.0,
                "weighted_obi": 0.0,
                "ofi_raw": 0.0,
                "ofi_norm": 0.0,
                "depth_usd": 0.0,
                "bids": [],
                "asks": [],
            }
    except Exception:
        pass
    return None


def fetch_polymarket_5m_live_event(window_offset_sec: int = 0, custom_slug: str = ""):
    """
    Combina Gamma API (`https://gamma-api.polymarket.com`) para descubrir el evento 5m,
    token IDs y Price To Beat, con CLOB API (`https://clob.polymarket.com`) para leer
    cotizaciones reales Bid/Ask/Midpoint/L2 en modo solo lectura.
    """
    sync_atomic_clock()
    real_now_sec = int(atomic_now())
    base_window_ts = (real_now_sec // 300) * 300 + int(window_offset_sec)

    if custom_slug:
        clean_slug = custom_slug.strip().rstrip("/").split("/")[-1].split("?")[0]
        try:
            w_custom = int(clean_slug.replace("btc-updown-5m-", ""))
            candidate_windows = [w_custom]
        except Exception:
            candidate_windows = [base_window_ts, base_window_ts - 300, base_window_ts + 300]
    else:
        candidate_windows = [base_window_ts, base_window_ts - 300, base_window_ts + 300]

    now_ts = time.time()
    for w_ts in candidate_windows:
        slug = f"btc-updown-5m-{w_ts}"
        url = f"https://gamma-api.polymarket.com/events?slug={slug}"
        try:
            cached_meta = _GAMMA_5M_META_CACHE.get("meta")
            use_cached_gamma = (
                isinstance(cached_meta, dict)
                and _GAMMA_5M_META_CACHE.get("slug") == slug
                and (now_ts - float(_GAMMA_5M_META_CACHE.get("ts") or 0.0)) < 10.0
                and cached_meta.get("price_to_beat") is not None
                and cached_meta.get("up_token_id")
            )
            if use_cached_gamma:
                meta = dict(cached_meta)
            else:
                events = http_get_json(url, timeout=4)
                if not events or not isinstance(events, list):
                    continue
                ev = events[0]
                ev_meta = ev.get("eventMetadata") or {}
                if isinstance(ev_meta, str):
                    try:
                        ev_meta = json.loads(ev_meta)
                    except Exception:
                        ev_meta = {}

                price_to_beat = (
                    ev_meta.get("priceToBeat")
                    or ev_meta.get("startPrice")
                    or ev.get("priceToBeat")
                    or ev.get("startPrice")
                )

                markets = ev.get("markets") or []
                up_token_id = ""
                down_token_id = ""
                up_cents = 50
                down_cents = 50

                if markets:
                    m0 = markets[0]
                    m_meta = m0.get("eventMetadata") or m0.get("metadata") or {}
                    if isinstance(m_meta, str):
                        try:
                            m_meta = json.loads(m_meta)
                        except Exception:
                            m_meta = {}
                    if price_to_beat is None:
                        price_to_beat = m_meta.get("priceToBeat") or m_meta.get("startPrice") or m0.get("priceToBeat")

                    raw_tokens = m0.get("clobTokenIds")
                    token_ids = json.loads(raw_tokens) if isinstance(raw_tokens, str) else (raw_tokens or [])
                    if len(token_ids) >= 2:
                        up_token_id = str(token_ids[0])
                        down_token_id = str(token_ids[1])

                    raw_prices = m0.get("outcomePrices")
                    prices = json.loads(raw_prices) if isinstance(raw_prices, str) else (raw_prices or [])
                    if len(prices) >= 2:
                        try:
                            up_p = float(prices[0])
                            down_p = float(prices[1])
                            up_cents = max(1, min(99, int(round(up_p * 100))))
                            down_cents = max(1, min(99, int(round(down_p * 100))))
                        except Exception:
                            pass

                ptb_val = None
                if price_to_beat is not None:
                    try:
                        ptb_val = round(float(price_to_beat), 2)
                    except Exception:
                        ptb_val = None

                meta = {
                    "slug": slug,
                    "title": ev.get("title") or f"Bitcoin Up or Down 5m ({slug})",
                    "price_to_beat": ptb_val,
                    "up_token_id": up_token_id,
                    "down_token_id": down_token_id,
                    "gamma_up_cents": up_cents,
                    "gamma_down_cents": down_cents,
                    "end_date": ev.get("endDate") or "",
                }
                _GAMMA_5M_META_CACHE["ts"] = now_ts
                _GAMMA_5M_META_CACHE["slug"] = slug
                _GAMMA_5M_META_CACHE["meta"] = dict(meta)

            up_token_id = str(meta.get("up_token_id") or "")
            down_token_id = str(meta.get("down_token_id") or "")
            up_cents = int(meta.get("gamma_up_cents") or 50)
            down_cents = int(meta.get("gamma_down_cents") or 50)
            up_mid = round(up_cents / 100.0, 4)
            up_best_bid = None
            up_best_ask = None
            down_best_bid = None
            down_best_ask = None
            up_microprice = up_mid
            down_microprice = round(down_cents / 100.0, 4)
            microprice_drift_bps = 0.0
            clob_spread = 0.015
            clob_imbalance = 0.0
            weighted_obi = 0.0
            clob_ofi_raw = 0.0
            clob_ofi_norm = 0.0
            clob_depth_usd = 0.0
            up_bids = []
            up_asks = []
            down_bids = []
            down_asks = []
            clob_source = "gamma_outcome_prices"

            # Lectura en paralelo del libro UP y DOWN desde CLOB API (reduciendo latencia ~50%)
            up_future = _CLOB_FETCH_POOL.submit(_fetch_clob_token_quote, up_token_id) if up_token_id else None
            down_future = _CLOB_FETCH_POOL.submit(_fetch_clob_token_quote, down_token_id) if down_token_id else None
            up_q = up_future.result(timeout=4) if up_future is not None else None
            down_q = down_future.result(timeout=4) if down_future is not None else None

            if up_q is not None:
                up_mid = float(up_q["mid"])
                up_cents = max(1, min(99, int(round(up_mid * 100))))
                up_best_bid = up_q["best_bid"]
                up_best_ask = up_q["best_ask"]
                up_microprice = float(up_q.get("microprice", up_mid))
                microprice_drift_bps = float(up_q.get("microprice_drift_bps", 0.0))
                clob_spread = float(up_q["spread"])
                clob_imbalance = float(up_q["imbalance"])
                weighted_obi = float(up_q.get("weighted_obi", clob_imbalance))
                clob_ofi_raw = float(up_q.get("ofi_raw", 0.0))
                clob_ofi_norm = float(up_q.get("ofi_norm", 0.0))
                clob_depth_usd = float(up_q["depth_usd"])
                up_bids = up_q["bids"]
                up_asks = up_q["asks"]
                clob_source = "clob_api_live"

            if down_q is not None:
                down_mid = float(down_q["mid"])
                down_cents = max(1, min(99, int(round(down_mid * 100))))
                down_best_bid = down_q["best_bid"]
                down_best_ask = down_q["best_ask"]
                down_microprice = float(down_q.get("microprice", down_mid))
                down_bids = down_q["bids"]
                down_asks = down_q["asks"]
                if clob_depth_usd <= 0.0:
                    clob_depth_usd = float(down_q["depth_usd"])
                clob_source = "clob_api_live"
            elif up_q is not None:
                down_cents = max(1, min(99, 100 - up_cents))
                down_best_bid = round(max(0.01, 1.0 - float(up_best_ask or up_mid)), 4)
                down_best_ask = round(min(0.99, 1.0 - float(up_best_bid or up_mid)), 4)
                down_microprice = round(float(np.clip(1.0 - up_microprice, 0.01, 0.99)), 4)

            if up_best_ask is not None and down_best_ask is not None:
                book_overround = round(float(up_best_ask) + float(down_best_ask) - 1.0, 4)
            else:
                book_overround = round(clob_spread, 4)
            book_toxic = bool(book_overround > 0.065 or clob_spread > 0.045)

            if up_q is not None and (up_bids or up_asks):
                FAST_CACHE["book"] = {
                    "mid": up_mid,
                    "microprice": up_microprice,
                    "microprice_drift_bps": microprice_drift_bps,
                    "spread": clob_spread,
                    "imbalance": clob_imbalance,
                    "weighted_obi": weighted_obi,
                    "ofi_raw": clob_ofi_raw,
                    "ofi_norm": clob_ofi_norm,
                    "depth_usd": clob_depth_usd,
                    "book_overround": book_overround,
                    "book_toxic": book_toxic,
                    "bids": up_bids,
                    "asks": up_asks,
                    "up_bids": up_bids,
                    "up_asks": up_asks,
                    "down_bids": down_bids,
                    "down_asks": down_asks,
                }
                FAST_CACHE["book_ts"] = time.time()
                FAST_CACHE["token_id"] = up_token_id

            atomic_ms = int(atomic_now() * 1000)
            rem_win_sec = max(0, (w_ts + 300) - int(atomic_ms // 1000))
            result = {
                "ts": time.time(),
                "window_ts": w_ts,
                "slug": slug,
                "title": meta["title"],
                "price_to_beat": meta["price_to_beat"],
                "up_token_id": up_token_id,
                "down_token_id": down_token_id,
                "up_cents": up_cents,
                "down_cents": down_cents,
                "up_mid": up_mid,
                "up_best_bid": up_best_bid,
                "up_best_ask": up_best_ask,
                "down_best_bid": down_best_bid,
                "down_best_ask": down_best_ask,
                "up_microprice": up_microprice,
                "down_microprice": down_microprice,
                "microprice_drift_bps": microprice_drift_bps,
                "clob_spread": clob_spread,
                "clob_imbalance": clob_imbalance,
                "weighted_obi": weighted_obi,
                "clob_ofi_raw": clob_ofi_raw,
                "clob_ofi_norm": clob_ofi_norm,
                "clob_depth_usd": clob_depth_usd,
                "book_overround": book_overround,
                "book_toxic": book_toxic,
                "clob_source": clob_source,
                "up_bids": up_bids,
                "up_asks": up_asks,
                "down_bids": down_bids,
                "down_asks": down_asks,
                "end_date": meta["end_date"],
                "atomic_server_ms": atomic_ms,
                "pc_clock_drift_sec": round(-ATOMIC_CLOCK_OFFSET_SEC, 2),
                "remaining_window_sec": rem_win_sec,
                "last_minute_locked": bool(rem_win_sec < 60),
            }
            POLY_5M_SYNC_CACHE.update(result)
            return result
        except Exception:
            continue

    atomic_ms = int(atomic_now() * 1000)
    rem_win_sec = max(0, ((int(atomic_ms // 1000) // 300 + 1) * 300) - int(atomic_ms // 1000))
    POLY_5M_SYNC_CACHE["atomic_server_ms"] = atomic_ms
    POLY_5M_SYNC_CACHE["pc_clock_drift_sec"] = round(-ATOMIC_CLOCK_OFFSET_SEC, 2)
    POLY_5M_SYNC_CACHE["remaining_window_sec"] = rem_win_sec
    POLY_5M_SYNC_CACHE["last_minute_locked"] = bool(rem_win_sec < 60)
    return POLY_5M_SYNC_CACHE


def _background_poly_5m_poller():
    """Hilo daemon que mantiene sincronizado el contrato 5m de Polymarket en memoria (<1ms de respuesta HTTP)."""
    while True:
        try:
            fetch_polymarket_5m_live_event(0)
        except Exception:
            pass
        time.sleep(0.8)



def fetch_active_btc_markets():
    """
    Obtiene los mercados activos y más líquidos de Bitcoin en Polymarket,
    filtrando aquellos con precios estancados y priorizando cotización activa (5% a 95%).
    """
    global CACHED_MARKETS
    url = (
        "https://gamma-api.polymarket.com/events"
        "?active=true&closed=false&tag_slug=bitcoin&order=volume24hr&ascending=false&limit=12"
    )
    markets_list = []
    try:
        events = http_get_json(url)
        for event in events:
            ev_title = event.get("title", "")
            for m in event.get("markets", []):
                raw_tokens = m.get("clobTokenIds")
                raw_prices = m.get("outcomePrices")
                if not raw_tokens or not raw_prices:
                    continue
                token_ids = json.loads(raw_tokens) if isinstance(raw_tokens, str) else raw_tokens
                prices = json.loads(raw_prices) if isinstance(raw_prices, str) else raw_prices
                if not token_ids or not prices:
                    continue
                try:
                    yes_prob = float(prices[0])
                except (ValueError, TypeError):
                    continue

                if not (0.05 <= yes_prob <= 0.95):
                    continue

                question = m.get("question") or ev_title
                vol24 = float(m.get("volume24hr") or event.get("volume24hr") or 0.0)

                short_term_bonus = 60000 if ("october" in question.lower() or "october" in ev_title.lower()) else 0
                contested_bonus = 30000 if (0.25 <= yes_prob <= 0.75) else 0
                score = vol24 + short_term_bonus + contested_bonus

                markets_list.append(
                    {
                        "id": str(m.get("id", "")),
                        "question": question,
                        "token_id": str(token_ids[0]),
                        "yes_prob": yes_prob,
                        "volume24hr": vol24,
                        "score": score,
                    }
                )
    except Exception as exc:
        print(f"[Aviso] Error consultando Gamma API: {exc}")

    markets_list.sort(key=lambda x: x["score"], reverse=True)
    if markets_list:
        CACHED_MARKETS = markets_list[:20]
    elif not CACHED_MARKETS:
        CACHED_MARKETS = [
            {
                "id": "btc-85k-oct",
                "question": "Will Bitcoin reach $85,000 in October?",
                "token_id": "75235269184794259013127819692804074045167548792002535411503865311931726043391",
                "yes_prob": 0.455,
                "volume24hr": 111506.0,
                "score": 201506.0,
            }
        ]
    return CACHED_MARKETS


def fetch_polymarket_history(token_id: str):
    url = f"https://clob.polymarket.com/prices-history?market={token_id}&interval=1d&fidelity=5"
    try:
        data = http_get_json(url)
        h = data.get("history", [])
        if h:
            return h
    except Exception:
        pass

    try:
        url_fallback = f"https://clob.polymarket.com/prices-history?market={token_id}&interval=all"
        data_fb = http_get_json(url_fallback)
        return data_fb.get("history", [])
    except Exception as exc:
        print(f"[Aviso] Error en precios CLOB de Polymarket: {exc}")
        return []


def _default_fallback_book(mid_prob: float = 0.50, spread: float = 0.02):
    half_s = max(0.005, spread / 2.0)
    best_bid = round(max(0.02, mid_prob - half_s), 3)
    best_ask = round(min(0.98, mid_prob + half_s), 3)
    sizes_b = [420.0, 680.0, 510.0, 890.0, 1120.0]
    sizes_a = [410.0, 650.0, 540.0, 820.0, 1050.0]
    bids = [{"price": round(max(0.01, best_bid - i * 0.01), 3), "size": sizes_b[i]} for i in range(5)]
    asks = [{"price": round(min(0.99, best_ask + i * 0.01), 3), "size": sizes_a[i]} for i in range(5)]
    m = _compute_microstructure_metrics(bids, asks)
    return {
        "mid": m["mid"],
        "microprice": m["microprice"],
        "microprice_drift_bps": m["microprice_drift_bps"],
        "spread": round(max(0.002, best_ask - best_bid), 4),
        "imbalance": m["imbalance"],
        "weighted_obi": m["weighted_obi"],
        "depth_usd": m["depth_usd"],
        "bids": bids,
        "asks": asks,
    }


def fetch_polymarket_book(token_id: str):
    url = f"https://clob.polymarket.com/book?token_id={token_id}"
    try:
        book = http_get_json(url)
        raw_bids = book.get("bids", [])
        raw_asks = book.get("asks", [])
        bids_parsed = sorted(
            [
                {"price": round(float(b["price"]), 3), "size": round(float(b["size"]), 1)}
                for b in raw_bids
                if b.get("price") is not None and b.get("size") is not None
            ],
            key=lambda x: x["price"],
            reverse=True,
        )[:5]
        asks_parsed = sorted(
            [
                {"price": round(float(a["price"]), 3), "size": round(float(a["size"]), 1)}
                for a in raw_asks
                if a.get("price") is not None and a.get("size") is not None
            ],
            key=lambda x: x["price"],
        )[:5]

        if not bids_parsed or not asks_parsed:
            return _default_fallback_book()

        m = _compute_microstructure_metrics(bids_parsed, asks_parsed)
        return {
            "mid": m["mid"],
            "microprice": m["microprice"],
            "microprice_drift_bps": m["microprice_drift_bps"],
            "spread": m["spread"],
            "imbalance": m["imbalance"],
            "weighted_obi": m["weighted_obi"],
            "depth_usd": m["depth_usd"],
            "bids": bids_parsed,
            "asks": asks_parsed,
        }
    except Exception:
        fb = _default_fallback_book(0.50, 0.02)
        fb["mid"] = None
        fb["spread"] = 0.015
        fb["depth_usd"] = 1850.0
        return fb


def get_live_clob_book_metrics(poly_prob: float = 0.50) -> dict:
    """Obtiene métricas reales L2 (`spread`, `imbalance`, `depth_usd`) reutilizando caché de 4s con fallback seguro."""
    now_ts = time.time()
    cached_book = FAST_CACHE.get("book")
    last_book_ts = float(FAST_CACHE.get("book_ts") or 0.0)
    if isinstance(cached_book, dict) and cached_book and (now_ts - last_book_ts) < 4.0:
        return cached_book

    token_id = (
        str(POLY_5M_SYNC_CACHE.get("up_token_id") or "").strip()
        or str(FAST_CACHE.get("token_id") or "").strip()
        or (str(CACHED_MARKETS[0].get("token_id") or "").strip() if CACHED_MARKETS else "")
    )
    if token_id:
        try:
            book = fetch_polymarket_book(token_id)
            if isinstance(book, dict) and book:
                FAST_CACHE["book"] = book
                FAST_CACHE["book_ts"] = now_ts
                return book
        except Exception:
            pass

    if isinstance(cached_book, dict) and cached_book:
        return cached_book
    return _default_fallback_book(float(np.clip(poly_prob, 0.05, 0.95)), 0.015)


def fetch_btc_5m_klines(limit: int = 100):
    url = f"https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=5m&limit={limit}"
    try:
        return http_get_json(url)
    except Exception as exc:
        print(f"[Aviso] Usando serie 5m de respaldo ({exc})")
        now_ms = int(time.time() * 1000)
        rng = np.random.default_rng(42)
        price = 81680.0
        klines = []
        sigma = 0.0015
        for i in range(limit):
            t_open = now_ms - (limit - i) * 300000
            # Proceso GARCH(1,1) realista con clustering de volatilidad a 5 minutos
            shock = rng.normal(0, 1.0)
            sigma = np.sqrt(0.0000004 + 0.35 * ((sigma * shock) ** 2) + 0.58 * (sigma ** 2))
            ret = sigma * shock
            o_p = price
            c_p = price * (1.0 + ret)
            intrabar_range = sigma * (1.1 + 0.6 * abs(shock))
            h_p = max(o_p, c_p) * (1.0 + intrabar_range)
            l_p = min(o_p, c_p) * (1.0 - intrabar_range)
            vol = float(60.0 + 45000.0 * sigma + rng.uniform(0, 40.0))
            t_buy = vol * float(np.clip(0.50 + 0.18 * np.sign(ret) + rng.normal(0, 0.05), 0.25, 0.80))
            klines.append([t_open, o_p, h_p, l_p, c_p, vol, t_open + 299999, 0, 100, t_buy, 0, 0])
            price = c_p
        return klines


def fetch_closed_btc_5m_candles(limit: int = 100) -> list:
    """
    Obtiene exactamente las últimas `limit` velas CERRADAS de 5 minutos de BTC,
    descartando la vela aún abierta en curso para entrenar el RL sin datos incompletos.
    """
    sync_atomic_clock()
    raw = fetch_btc_5m_klines(limit=limit + 1)
    now_ms = int(atomic_now() * 1000)
    closed = []
    for k in raw:
        t_open_ms = int(k[0]) if int(k[0]) > 10_000_000_000 else int(k[0]) * 1000
        t_close_ms = int(k[6]) if len(k) > 6 and int(k[6]) > 10_000_000_000 else (t_open_ms + 299999)
        if t_close_ms <= now_ms:
            closed.append(k)
    if len(closed) < limit and len(raw) > limit:
        closed = raw[:-1]
    return (closed or raw)[-limit:]


def train_and_evaluate_laya(
    klines,
    poly_history,
    book_metrics,
    market_question: str = "Bitcoin Active Market",
    token_id: str = "",
    threshold: float | None = None,
    rl_epochs: int = 12,
    force_open_bet: bool = False,
    force_settle_bet: bool = False,
):
    """
    Ejecuta el ciclo completo gobernado por los 4 Agentes Inteligentes:
    1. MarketScoutAgent -> 2. AutoTrainerAgent -> 3. RiskManagerAgent -> 4. ExecutionAuditorAgent
    """
    global _LAST_RL_TRAINED_CANDLE_TS
    n = len(klines)
    open_times = np.array([int(k[0]) // 1000 for k in klines], dtype=np.int64)
    opens = np.array([float(k[1]) for k in klines], dtype=np.float64)
    highs = np.array([float(k[2]) for k in klines], dtype=np.float64)
    lows = np.array([float(k[3]) for k in klines], dtype=np.float64)
    closes = np.array([float(k[4]) for k in klines], dtype=np.float64)
    volumes = np.array([float(k[5]) for k in klines], dtype=np.float64)
    taker_buy = np.array([float(k[9]) for k in klines], dtype=np.float64)

    mid_book = book_metrics.get("mid") or 0.50

    # 1. Alineación temporal de la Gráfica Real de Polymarket
    poly_real = np.zeros(n, dtype=np.float64)
    has_valid_history = False

    if poly_history and len(poly_history) >= 2:
        pts_t = np.array([int(p["t"]) for p in poly_history], dtype=np.int64)
        pts_p = np.array([float(p["p"]) for p in poly_history], dtype=np.float64)
        s_idx = np.argsort(pts_t)
        pts_t = pts_t[s_idx]
        pts_p = pts_p[s_idx]

        if pts_t[-1] >= open_times[0] and pts_t[0] <= open_times[-1]:
            poly_real = np.interp(open_times, pts_t, pts_p)
            has_valid_history = True
        elif len(pts_p) >= 10:
            x_old = np.linspace(0, 1, len(pts_p))
            x_new = np.linspace(0, 1, n)
            poly_real = np.interp(x_new, x_old, pts_p)
            has_valid_history = True

    if not has_valid_history:
        poly_real = np.full(n, mid_book, dtype=np.float64)

    poly_variance = np.std(poly_real)
    if poly_variance < 0.008:
        btc_returns_window = (closes - np.mean(closes)) / (np.std(closes) + 1e-8)
        spread_factor = max(0.012, min(0.045, book_metrics.get("spread", 0.015) * 1.2))
        poly_real = np.clip(poly_real + btc_returns_window * spread_factor, 0.01, 0.99)

    # 2. Métricas de Volatilidad a 5 Minutos de Bitcoin (con normalización causal sin fuga futura)
    hl_log = np.log(np.maximum(highs / np.maximum(lows, 1e-8), 1.0))
    co_log = np.log(np.maximum(closes / np.maximum(opens, 1e-8), 1e-8))

    parkinson_vol = np.sqrt((1.0 / (4.0 * np.log(2.0))) * (hl_log ** 2))
    gk_raw = 0.5 * (hl_log ** 2) - (2.0 * np.log(2.0) - 1.0) * (co_log ** 2)
    garman_klass_vol = np.sqrt(np.maximum(gk_raw, 0.0))

    log_ret = np.zeros(n)
    log_ret[1:] = np.log(closes[1:] / closes[:-1])

    realized_vol = np.zeros(n)
    vol_z = np.zeros(n)
    for i in range(n):
        s_i = max(0, i - 5)
        realized_vol[i] = np.std(log_ret[s_i : i + 1]) if i > 0 else parkinson_vol[i]
        v_hist = volumes[: i + 1]
        if i >= 2:
            vol_z[i] = float(np.clip((volumes[i] - np.mean(v_hist)) / (np.std(v_hist) + 1e-8), -5.0, 5.0))
        else:
            vol_z[i] = 0.0

    taker_ratio = taker_buy / (volumes + 1e-8)
    poly_momentum = np.zeros(n)
    poly_momentum[1:] = poly_real[1:] - poly_real[:-1]

    X_raw = np.column_stack(
        [
            parkinson_vol,
            garman_klass_vol,
            realized_vol,
            log_ret,
            vol_z,
            taker_ratio,
            poly_real,
            poly_momentum,
        ]
    )

    # Normalización causal con ventana expansiva + prior entrenado (checkpoints/laya_scaler_v1.json)
    X_states = np.zeros_like(X_raw, dtype=np.float64)
    for i in range(n):
        prefix = X_raw[: i + 1]
        c_mean = np.mean(prefix, axis=0)
        c_std = np.std(prefix, axis=0)
        if _SCALER_MEAN is not None and _SCALER_STD is not None:
            alpha = min(0.75, (i + 1) / 32.0)
            m_i = alpha * c_mean + (1.0 - alpha) * _SCALER_MEAN
            s_i = np.maximum(alpha * c_std + (1.0 - alpha) * _SCALER_STD, 1e-6)
        else:
            m_i = c_mean
            s_i = np.maximum(c_std, 1e-6)
        X_states[i] = np.clip((X_raw[i] - m_i) / s_i, -5.0, 5.0)

    # Objetivo y umbral causal de volatilidad (percentil 60 con persistencia suavizada a 2 velas)
    vol_60th_series = np.zeros(n, dtype=np.float64)
    for i in range(n):
        hist_slice = parkinson_vol[max(0, i - 36) : i + 1]
        vol_60th_series[i] = np.percentile(hist_slice, 60) if len(hist_slice) >= 5 else float(np.mean(hist_slice))
    vol_62th = float(vol_60th_series[-1])
    next_vol = np.roll(parkinson_vol, -1)
    next_vol[-1] = parkinson_vol[-1]
    smoothed_next_vol = 0.65 * next_vol + 0.35 * parkinson_vol
    y_true_high_vol = (smoothed_next_vol >= vol_60th_series).astype(np.float64)

    # Control de sobre-entrenamiento RL: en la misma vela cerrada corre inferencia pura (0 épocas)
    latest_candle_ts = int(open_times[-1])
    if rl_epochs <= 12 and latest_candle_ts == _LAST_RL_TRAINED_CANDLE_TS:
        effective_rl_epochs = 0
    else:
        effective_rl_epochs = rl_epochs
        _LAST_RL_TRAINED_CANDLE_TS = latest_candle_ts

    # 3. Ejecutar Ciclo del Orquestador Multi-Agente con reloj 5m y bloqueo del último minuto (<60s)
    sync_atomic_clock()
    now_atomic_sec = int(atomic_now())
    remaining_window_sec = max(0, ((now_atomic_sec // 300 + 1) * 300) - now_atomic_sec)
    orch_result = ORCHESTRATOR.run_cycle(
        market_question=market_question,
        token_id=token_id,
        open_times=open_times,
        closes=closes,
        parkinson_vol=parkinson_vol,
        poly_real=poly_real,
        X_states=X_states,
        y_true_high_vol=y_true_high_vol,
        book_metrics=book_metrics,
        base_epochs=effective_rl_epochs,
        remaining_window_sec=remaining_window_sec,
    )

    rl_out = orch_result["rl_out"]
    laya_model_curve = orch_result["laya_model_curve"]
    laya_edge = orch_result["laya_edge_series"]
    laya_confidence = rl_out["probs"]
    rl_rewards = rl_out["rewards"]
    rl_advantages = rl_out["advantages"]

    active_threshold = threshold if threshold is not None else rl_out["optimal_threshold"]

    boolean_signals = [
        bool(conf >= active_threshold and edge > 0.002)
        for conf, edge in zip(laya_confidence, laya_edge)
    ]
    # La última vela respeta la decisión final auditada por RiskManagerAgent si está en modo Auto-RL
    if threshold is None:
        boolean_signals[-1] = orch_result["agents"]["risk"]["approved_boolean"]

    differences = laya_model_curve - poly_real

    mae = float(np.mean(np.abs(differences)))
    rmse = float(np.sqrt(np.mean(differences ** 2)))
    corr_mat = np.corrcoef(poly_real, laya_model_curve)
    correlation = float(corr_mat[0, 1]) if not np.isnan(corr_mat[0, 1]) else 0.0
    accuracy = float(np.mean((laya_confidence >= active_threshold) == y_true_high_vol))

    series = []
    # Calcular predicción de precio de BTC en USD de Laya para superponer en la misma gráfica de Polymarket
    btc_std_window = float(np.std(closes[-24:])) if len(closes) >= 24 else float(np.std(closes))
    btc_std_window = max(12.0, btc_std_window)

    book_imbalance = float(book_metrics.get("imbalance", 0.0))
    clob_buyers_component = float(np.clip(50.0 + book_imbalance * 50.0, 5.0, 95.0))

    for i in range(n):
        dt_str = datetime.fromtimestamp(int(open_times[i])).strftime("%H:%M:%S")
        # Dirección estimada (UP o DOWN) combinando retorno, presión taker y confianza de volatilidad de Laya
        dir_signal = (taker_ratio[i] - 0.50) * 2.2 + np.sign(log_ret[i]) * (laya_confidence[i] - 0.45)
        pred_delta_usd = dir_signal * btc_std_window * 0.55
        laya_btc_usd = round(float(closes[i] + pred_delta_usd), 2)

        taker_buyers_component = float(np.clip(taker_ratio[i] * 100.0, 5.0, 95.0))
        buyers_pct_i = round(float(np.clip(0.70 * taker_buyers_component + 0.30 * clob_buyers_component, 5.0, 95.0)), 1)
        sellers_pct_i = round(100.0 - buyers_pct_i, 1)

        series.append(
            {
                "time": dt_str,
                "timestamp": int(open_times[i]),
                "btc_price": round(float(closes[i]), 2),
                "laya_btc_price": laya_btc_usd,
                "btc_vol_5m_pct": round(float(parkinson_vol[i] * 100.0), 4),
                "polymarket_real": round(float(poly_real[i]), 4),
                "laya_model": round(float(laya_model_curve[i]), 4),
                "laya_confidence": round(float(laya_confidence[i]), 4),
                "difference": round(float(differences[i]), 4),
                "laya_bool": boolean_signals[i],
                "trend": "UP" if laya_btc_usd >= closes[i] else "DOWN",
                "buyers_pct": buyers_pct_i,
                "sellers_pct": sellers_pct_i,
                "rl_reward": round(float(rl_rewards[i]), 4),
                "rl_advantage": round(float(rl_advantages[i]), 4),
            }
        )

    latest = series[-1]
    price_to_beat = round(float(opens[-1]), 2)
    current_btc = latest["btc_price"]
    laya_pred_btc = latest["laya_btc_price"]
    trend_direction = "UP" if laya_pred_btc >= price_to_beat else "DOWN"

    # Probabilidad binaria direccional P(BTC_close >= PriceToBeat | ΔP, σ, τ) con tiempo restante τ
    tau = max(5.0, float(remaining_window_sec)) / 300.0
    sigma_usd = max(8.0, float(closes[-1] * parkinson_vol[-1]) * math.sqrt(tau))
    z_digital = (
        (current_btc - price_to_beat) / sigma_usd
        + 0.35 * book_imbalance
        + 0.45 * (float(taker_ratio[-1]) - 0.50)
    )
    dir_prob_up = float(np.clip(1.0 / (1.0 + math.exp(-1.15 * z_digital)), 0.06, 0.94))

    # Cuotas en centavos estilo Polymarket "BTC Up or Down 5m" (Up ¢ / Down ¢)
    up_prob = dir_prob_up
    up_cents = int(round(up_prob * 100))
    down_cents = int(max(1, 101 - up_cents))  # Incluye 1¢ de overround típico del CLOB (ej. 54¢ / 47¢)
    risk_agent_rep = orch_result["agents"]["risk"]

    # Enriquecer orderbook L2 sincronizado con cuotas UP / DOWN y niveles reales del CLOB
    spread_clob = float(book_metrics.get("spread", 0.015))
    up_mid_dec = round(up_cents / 100.0, 2)
    down_mid_dec = round(down_cents / 100.0, 2)
    up_book_default = _default_fallback_book(up_mid_dec, max(0.01, spread_clob))
    down_book_default = _default_fallback_book(down_mid_dec, max(0.01, spread_clob))
    raw_bids = book_metrics.get("bids") or []
    raw_asks = book_metrics.get("asks") or []
    use_external_up = bool(raw_bids and abs(float(raw_bids[0]["price"]) - up_mid_dec) <= 0.15)
    enriched_orderbook = {
        "mid": book_metrics.get("mid"),
        "spread": spread_clob,
        "imbalance": float(book_metrics.get("imbalance", 0.0)),
        "depth_usd": float(book_metrics.get("depth_usd", up_book_default["depth_usd"])),
        "bids": raw_bids if raw_bids else up_book_default["bids"],
        "asks": raw_asks if raw_asks else up_book_default["asks"],
        "up_bids": raw_bids if use_external_up else up_book_default["bids"],
        "up_asks": raw_asks if use_external_up else up_book_default["asks"],
        "down_bids": down_book_default["bids"],
        "down_asks": down_book_default["asks"],
    }
    target_ask_cents = float(up_cents if trend_direction == "UP" else down_cents)
    edge_cents = round((float(latest["laya_confidence"]) * 100.0) - target_ask_cents, 2)

    # Sincronizar el Motor de Simulación de Apuestas en Tiempo Real
    live_bet_state = LIVE_BET_ENGINE.sync_realtime_tick(
        market_question=market_question,
        btc_price=latest["btc_price"],
        current_vol_pct=latest["btc_vol_5m_pct"],
        target_vol_pct=round(float(vol_62th * 100.0), 4),
        poly_prob=latest["polymarket_real"],
        laya_prob=latest["laya_model"],
        laya_confidence=latest["laya_confidence"],
        approved_boolean=risk_agent_rep["approved_boolean"],
        kelly_pct=risk_agent_rep["kelly_fraction_pct"],
        stake_usd=risk_agent_rep["stake_usd"],
        force_open=force_open_bet,
        force_settle=force_settle_bet,
        remaining_window_sec=remaining_window_sec,
    )

    # También incluir la simulación sobre las 96 velas históricas para referencia inmediata
    backtest_sim = run_paper_trading_simulation(
        klines=klines,
        poly_real=poly_real,
        parkinson_vol=parkinson_vol,
        laya_confidence=laya_confidence,
        laya_model_curve=laya_model_curve,
        optimal_threshold=active_threshold,
        clob_spread=book_metrics.get("spread", 0.015),
        initial_bankroll=1000.0,
    )

    return {
        "summary": {
            "current_boolean": latest["laya_bool"],
            "current_laya_confidence": latest["laya_confidence"],
            "current_polymarket_real": latest["polymarket_real"],
            "current_laya_model": latest["laya_model"],
            "current_difference": latest["difference"],
            "current_btc_price": latest["btc_price"],
            "price_to_beat": price_to_beat,
            "laya_predicted_btc_price": laya_pred_btc,
            "trend_direction": trend_direction,
            "up_cents": up_cents,
            "down_cents": down_cents,
            "directional_prob_up": round(dir_prob_up, 4),
            "tau_remaining_frac": round(tau, 4),
            "edge_cents": edge_cents,
            "current_btc_vol_5m_pct": latest["btc_vol_5m_pct"],
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "correlation": round(correlation, 4),
            "model_accuracy": round(accuracy, 4),
            "threshold": active_threshold,
            "orderbook": enriched_orderbook,
            "buyers_pct": latest["buyers_pct"],
            "sellers_pct": latest["sellers_pct"],
            "point1_model_confidence_pct": risk_agent_rep["point1_model_confidence_pct"],
            "point2_risk_confidence_pct": risk_agent_rep["point2_risk_confidence_pct"],
            "dual_85_passed": risk_agent_rep["dual_85_passed"],
            "remaining_window_sec": remaining_window_sec,
            "last_minute_locked": risk_agent_rep["last_minute_locked"],
        },
        "rl": {
            "episodes_trained": rl_out["episodes_trained"],
            "total_rl_steps": rl_out["total_rl_steps"],
            "epsilon": rl_out["epsilon"],
            "temperature": rl_out["temperature"],
            "optimal_threshold": rl_out["optimal_threshold"],
            "brier_before": rl_out["brier_before"],
            "brier_after": rl_out["brier_after"],
            "calibration_index_pct": rl_out["calibration_index_pct"],
            "avg_reward": rl_out["avg_reward"],
            "cumulative_reward": rl_out["cumulative_reward"],
            "param_delta_norm": rl_out["param_delta_norm"],
            "win_rate_pct": rl_out["win_rate_pct"],
            "reward_history": rl_out["reward_history"],
            "calibration_history": rl_out["calibration_history"],
            "architecture": rl_out.get("architecture", RL_AGENT.architecture),
            "feature_dim": rl_out.get("feature_dim", RL_AGENT.input_dim),
        },
        "multi_agent": {
            "agents": orch_result["agents"],
            "message_bus": orch_result["message_bus"],
        },
        "live_betting": live_bet_state,
        "backtest_sim": backtest_sim,
        "series": series,
    }


class LayaDashboardHandler(BaseHTTPRequestHandler):
    def _safe_write_bytes(self, data: bytes) -> None:
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _send_json(self, payload, status=200, set_session_cookie=False):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "http://localhost:8050")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-API-Key, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        if set_session_cookie:
            self.send_header(
                "Set-Cookie",
                f"laya_srv_session={SERVER_UI_SESSION_TOKEN}; Path=/; HttpOnly; SameSite=Strict",
            )
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self._safe_write_bytes(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "http://localhost:8050")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-API-Key, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def _authenticate_protected_request(self, endpoint_label: str) -> tuple[bool, str]:
        """
        Verifica la autenticación en el servidor para acciones protegidas:
        1. Si se envía cabecera `X-API-Key` o `Authorization: Bearer ...`, valida estrictamente
           contra el secreto del servidor (`.env`) y rechaza claves incorrectas o vacías con HTTP 401.
        2. Si proviene de la sesión local del navegador con cookie `HttpOnly; SameSite=Strict`
           emitida por el propio servidor, autoriza sin exponer secretos en React ni variables VITE_.
        """
        explicit_key = self.headers.get("X-API-Key")
        auth_header = self.headers.get("Authorization", "")
        if explicit_key is not None or auth_header.startswith("Bearer "):
            candidate = explicit_key if explicit_key is not None else auth_header.replace("Bearer ", "", 1).strip()
            return FINAL_AGENT.verify_control_auth(candidate, endpoint_label)

        cookie_hdr = self.headers.get("Cookie", "")
        if f"laya_srv_session={SERVER_UI_SESSION_TOKEN}" in cookie_hdr:
            return True, "Sesión local HttpOnly verificada."

        return FINAL_AGENT.verify_control_auth(None, endpoint_label)

    def _get_current_klines_and_poly_prob(self):
        klines = FAST_CACHE.get("klines") or fetch_closed_btc_5m_candles(limit=100)
        FAST_CACHE["klines"] = klines
        FAST_CACHE["ts"] = time.time()
        up_mid = POLY_5M_SYNC_CACHE.get("up_mid")
        if up_mid is not None and float(up_mid) > 0.0:
            raw_prob = float(up_mid)
        else:
            raw_prob = float(POLY_5M_SYNC_CACHE.get("up_cents") or 51) / 100.0
        poly_prob = float(np.clip(raw_prob, 0.05, 0.95))
        return klines, poly_prob

    def _get_current_book_metrics(self, poly_prob: float = 0.50):
        return get_live_clob_book_metrics(poly_prob=poly_prob)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            index_path = os.path.join(BASE_DIR, "index.html")
            with open(index_path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header(
                "Set-Cookie",
                f"laya_srv_session={SERVER_UI_SESSION_TOKEN}; Path=/; HttpOnly; SameSite=Strict",
            )
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self._safe_write_bytes(content)
            return

        if path == "/api/docs":
            self._send_json(
                {
                    "openapi": "3.1.0",
                    "info": {
                        "title": "Laya Polymarket AI Financial Agent API",
                        "version": "2.0.0",
                        "description": "API del Agente de IA Financiero para Polymarket BTC 5m (Ollama Local con Gateway Privado, Motor de Riesgo Determinista, Simulador Paper $50,000 USDC y Persistencia SQLite).",
                    },
                    "security_architecture": {
                        "server_only_secrets": True,
                        "env_file_isolated": True,
                        "gateway_auth_header": "X-API-Key",
                        "ui_session_cookie": "laya_srv_session (HttpOnly; SameSite=Strict)",
                        "real_polymarket_orders_blocked": True,
                    },
                    "endpoints": {
                        "GET /api/final_agent/status": "Estado en vivo del agente, último ciclo de decisión, posición, patrimonio ($50,000 USDC) y decisiones recientes LIVE.",
                        "GET /api/final_agent/tick_state": "Endpoint ligero (<1ms) con estado en caché RAM, reloj 5m sincronizado y telemetría CIO.",
                        "POST /api/final_agent/control": "Protegido (X-API-Key / HttpOnly): Iniciar (START), Pausar (PAUSE), Detener (STOP) o Reiniciar.",
                        "POST /api/final_agent/cycle": "Protegido: Ejecuta un ciclo de decisión sobre la última vela cerrada de 5m en Polymarket.",
                        "POST /api/final_agent/llm_gateway": "Gateway privado de Ollama local: exige X-API-Key válida y rechaza claves ausentes o incorrectas con HTTP 401.",
                        "GET /api/poly_5m_sync": "Sincroniza el contrato actual btc-updown-5m con reloj atómico UTC y cuotas Polymarket.",
                        "GET /api/compare": "Métricas del modelo Laya RL y libro de órdenes en tiempo real.",
                        "GET /api/candles_ohlcv": "Serie OHLCV de velas cerradas de 5m (sin vela abierta) con volumen, taker ratio y órdenes para el gráfico de velas.",
                        "GET /api/patterns": "Explorador empírico de patrones 5m (histórico causal + SQLite Wilson).",
                        "GET /api/audit/verify_chain": "Verifica integridad criptográfica SHA-256 de la bitácora inmutable e historial de pesos de agentes.",
                        "GET /api/audit/decision": "Reconstruye de punta a punta una decisión auditable (?id=N o la más reciente) con sus sellos SHA-256.",
                        "GET /api/model/benchmark": "Benchmark Walk-Forward Out-of-Sample (ML clásico vs DL vs líneas base, calibración Brier/ECE y PnL post-costos).",
                        "POST /api/final_agent/real_order_block": "Bloqueo explícito de órdenes reales en Polymarket (siempre retorna rechazo determinista).",
                        "GET /api/rl_boost": "Entrena +35 épocas adicionales del agente RL local.",
                    },
                }
            )
            return

        if path == "/api/final_agent/status":
            klines, poly_prob = self._get_current_klines_and_poly_prob()
            book_metrics = self._get_current_book_metrics(poly_prob=poly_prob)
            payload = FINAL_AGENT.get_full_dashboard_payload(
                raw_klines=klines,
                poly_clob_prob=poly_prob,
                book_metrics=book_metrics,
            )
            self._send_json(payload, set_session_cookie=True)
            return

        if path == "/api/final_agent/tick_state":
            atomic_ms = int(atomic_now() * 1000)
            rem_win_sec = max(0, ((int(atomic_ms // 1000) // 300 + 1) * 300) - int(atomic_ms // 1000))
            POLY_5M_SYNC_CACHE["atomic_server_ms"] = atomic_ms
            POLY_5M_SYNC_CACHE["remaining_window_sec"] = rem_win_sec
            POLY_5M_SYNC_CACHE["last_minute_locked"] = bool(rem_win_sec < 60)
            self._send_json(
                {
                    "ok": True,
                    "agent_state": FINAL_AGENT.db.get_state(),
                    "window_timing": FINAL_AGENT.get_window_timing(),
                    "poly_5m_sync": POLY_5M_SYNC_CACHE,
                    "latest_cycle": FINAL_AGENT.last_cycle_report,
                    "llm_config": {
                        "provider_mode": FINAL_AGENT.gateway.provider_mode,
                        "model_name": FINAL_AGENT.gateway.model_name,
                        "api_model": FINAL_AGENT.gateway.api_model,
                        "office_scout_mode": FINAL_AGENT.gateway.office_scout_mode,
                    },
                },
                set_session_cookie=True,
            )
            return

        if path == "/api/poly_5m_sync":
            offset_sec = int(query.get("offset", ["0"])[0])
            custom_slug = query.get("slug", [""])[0]
            if custom_slug or offset_sec != 0 or (time.time() - POLY_5M_SYNC_CACHE["ts"]) > 1.5:
                sync_data = fetch_polymarket_5m_live_event(offset_sec, custom_slug)
            else:
                atomic_ms = int(atomic_now() * 1000)
                rem_win_sec = max(0, ((int(atomic_ms // 1000) // 300 + 1) * 300) - int(atomic_ms // 1000))
                POLY_5M_SYNC_CACHE["atomic_server_ms"] = atomic_ms
                POLY_5M_SYNC_CACHE["remaining_window_sec"] = rem_win_sec
                POLY_5M_SYNC_CACHE["last_minute_locked"] = bool(rem_win_sec < 60)
                sync_data = POLY_5M_SYNC_CACHE
            self._send_json(sync_data)
            return

        if path == "/api/candles_ohlcv":
            klines, _ = self._get_current_klines_and_poly_prob()
            closed = klines[:-1] if len(klines) > 10 else klines
            tail = closed[-48:]
            candles = []
            for k in tail:
                ts_sec = int(k[0]) // 1000 if int(k[0]) > 10_000_000_000 else int(k[0])
                vol = float(k[5]) if len(k) > 5 else 0.0
                tb = float(k[9]) if len(k) > 9 else vol * 0.5
                candles.append(
                    {
                        "ts": ts_sec,
                        "time": datetime.utcfromtimestamp(ts_sec).strftime("%H:%M"),
                        "open": round(float(k[1]), 2),
                        "high": round(float(k[2]), 2),
                        "low": round(float(k[3]), 2),
                        "close": round(float(k[4]), 2),
                        "volume": round(vol, 3),
                        "taker_buy_ratio": round(tb / max(vol, 1e-8), 4),
                    }
                )
            self._send_json(
                {
                    "ok": True,
                    "symbol": FINAL_AGENT.symbol,
                    "interval": "5m",
                    "open_candle_excluded": len(klines) > 10,
                    "price_to_beat": POLY_5M_SYNC_CACHE.get("price_to_beat"),
                    "candles": candles,
                    "recent_orders": FINAL_AGENT.db.get_recent_orders(limit=20),
                }
            )
            return

        if path == "/api/audit/verify_chain":
            self._send_json(
                {
                    "ok": True,
                    "chain": FINAL_AGENT.db.verify_audit_chain(),
                    "agent_weights_current": dict(getattr(FINAL_AGENT, "agent_weights", {})),
                    "agent_weight_history": FINAL_AGENT.db.get_agent_weight_history(limit=15),
                }
            )
            return

        if path == "/api/audit/decision":
            raw_id = query.get("id", [None])[0]
            dec_id = int(raw_id) if (raw_id is not None and str(raw_id).isdigit()) else None
            self._send_json(FINAL_AGENT.db.reconstruct_decision_trace(decision_id=dec_id))
            return

        if path == "/api/model/benchmark":
            bench_path = os.path.join(BASE_DIR, "evidence", "model_benchmark_report.json")
            if os.path.exists(bench_path):
                try:
                    with open(bench_path, "r", encoding="utf-8") as bf:
                        self._send_json(json.load(bf))
                    return
                except Exception:
                    pass
            from model_evaluation import run_walk_forward_benchmark, save_benchmark_report

            rep = run_walk_forward_benchmark()
            save_benchmark_report(rep, bench_path)
            self._send_json(rep)
            return

        if path == "/api/patterns":
            klines, poly_prob = self._get_current_klines_and_poly_prob()
            book_metrics = dict(self._get_current_book_metrics(poly_prob=poly_prob) or {})
            if "clob_ofi_15s" not in book_metrics and POLY_5M_SYNC_CACHE.get("clob_ofi_15s") is not None:
                book_metrics["clob_ofi_15s"] = POLY_5M_SYNC_CACHE.get("clob_ofi_15s", 0.0)
            db_stats = FINAL_AGENT.db.get_pattern_summary()
            analysis = FINAL_AGENT.pattern_explorer.analyze(
                closed_klines=klines[:-1] if len(klines) > 10 else klines,
                clob_l2=book_metrics,
                db_stats=db_stats,
            )
            self._send_json(
                {
                    "ok": True,
                    "pattern_explorer": analysis,
                    "sqlite_summary": db_stats,
                }
            )
            return

        if path == "/api/markets":
            markets = fetch_active_btc_markets()
            self._send_json({"markets": markets})
            return

        if path in ("/api/compare", "/api/rl_boost", "/api/bet_now", "/api/settle_now", "/api/reset_bankroll"):
            if path == "/api/reset_bankroll":
                _reset_live_simulator_accounts(1000.0)

            token_id = query.get("token_id", [""])[0]
            raw_th = query.get("threshold", [None])[0]
            threshold = float(raw_th) if raw_th is not None and raw_th != "auto" else None

            if path == "/api/compare":
                cache_key = f"{token_id}:{threshold}"
                now_c = time.time()
                with _COMPARE_CACHE_LOCK:
                    if (
                        _COMPARE_CACHE["data"] is not None
                        and _COMPARE_CACHE["key"] == cache_key
                        and (now_c - _COMPARE_CACHE["ts"]) < _COMPARE_CACHE_TTL_SEC
                    ):
                        cached_res = dict(_COMPARE_CACHE["data"])
                        cached_res["poly_5m_sync"] = POLY_5M_SYNC_CACHE
                        self._send_json(cached_res)
                        return

            rl_epochs = 35 if path == "/api/rl_boost" else 10
            force_open_bet = path == "/api/bet_now"
            force_settle_bet = path == "/api/settle_now"

            markets = CACHED_MARKETS or fetch_active_btc_markets()
            market_question = "Bitcoin 5m Volatility Market"
            if not token_id and markets:
                token_id = markets[0]["token_id"]
                market_question = markets[0]["question"]
            elif token_id and markets:
                for m in markets:
                    if m["token_id"] == token_id:
                        market_question = m["question"]
                        break

            now_ts = time.time()
            if (
                FAST_CACHE["klines"] is not None
                and FAST_CACHE["token_id"] == token_id
                and (now_ts - FAST_CACHE["ts"]) < 2.0
            ):
                poly_hist = FAST_CACHE["poly_hist"]
                book_metrics = FAST_CACHE["book"]
                klines = FAST_CACHE["klines"]
            else:
                poly_hist = fetch_polymarket_history(token_id) if token_id else []
                book_metrics = (
                    fetch_polymarket_book(token_id)
                    if token_id
                    else _default_fallback_book(0.5, 0.015)
                )
                klines = fetch_closed_btc_5m_candles(limit=100)
                FAST_CACHE["ts"] = now_ts
                FAST_CACHE["token_id"] = token_id
                FAST_CACHE["poly_hist"] = poly_hist
                FAST_CACHE["book"] = book_metrics
                FAST_CACHE["klines"] = klines

            result = train_and_evaluate_laya(
                klines=klines,
                poly_history=poly_hist,
                book_metrics=book_metrics,
                market_question=market_question,
                token_id=token_id,
                threshold=threshold,
                rl_epochs=rl_epochs,
                force_open_bet=force_open_bet,
                force_settle_bet=force_settle_bet,
            )
            result["token_id"] = token_id
            result["poly_5m_sync"] = POLY_5M_SYNC_CACHE
            try:
                pe_book = dict(book_metrics or {})
                if "clob_ofi_15s" not in pe_book and POLY_5M_SYNC_CACHE.get("clob_ofi_15s") is not None:
                    pe_book["clob_ofi_15s"] = POLY_5M_SYNC_CACHE.get("clob_ofi_15s", 0.0)
                pattern_eval = FINAL_AGENT.pattern_explorer.analyze(
                    closed_klines=klines[:-1] if len(klines) > 10 else klines,
                    clob_l2=pe_book,
                    db_stats=FINAL_AGENT.db.get_pattern_summary(),
                )
                FINAL_AGENT.last_pattern_context = pattern_eval
                result["pattern_explorer"] = pattern_eval
            except Exception:
                result["pattern_explorer"] = FINAL_AGENT.last_pattern_context
            if path == "/api/compare":
                cache_key = f"{query.get('token_id', [''])[0]}:{threshold}"
                with _COMPARE_CACHE_LOCK:
                    _COMPARE_CACHE["ts"] = time.time()
                    _COMPARE_CACHE["key"] = cache_key
                    _COMPARE_CACHE["data"] = result
            self._send_json(result)
            return

        self.send_error(404, "Ruta no encontrada")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            body = json.loads(raw_body) if raw_body else {}
        except Exception:
            body = {}

        if path == "/api/final_agent/llm_gateway":
            # Gateway Privado del LLM: exige X-API-Key válida en cabecera
            provided_key = self.headers.get("X-API-Key")
            ok_auth, auth_msg = FINAL_AGENT.gateway.verify_api_key(
                provided_key, endpoint_name="/api/final_agent/llm_gateway"
            )
            if not ok_auth:
                self._send_json(
                    {"ok": False, "error_code": "INVALID_API_KEY", "message": auth_msg},
                    status=401,
                )
                return
            obs = body.get("observation") or {
                "symbol": FINAL_AGENT.symbol,
                "candle_date": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "model_forecast_prob": 0.57,
                "poly_clob_prob": 0.51,
            }
            res = FINAL_AGENT.gateway.query_local_ollama(structured_observation=obs, api_key=provided_key)
            self._send_json(res, status=200 if res.get("ok") else 400)
            return

        if path == "/api/reset_bankroll":
            exec_state = _reset_live_simulator_accounts(1000.0)
            self._send_json(
                {
                    "ok": True,
                    "bankroll_usd": LIVE_BET_ENGINE.bankroll_usd,
                    "executor": exec_state,
                    "message": "Capital simulador restaurado a $1,000.00 USD.",
                }
            )
            return

        if path == "/api/final_agent/control":
            ok_auth, auth_msg = self._authenticate_protected_request("/api/final_agent/control")
            if not ok_auth:
                self._send_json({"ok": False, "error_code": "INVALID_API_KEY", "message": auth_msg}, status=401)
                return
            action = str(body.get("action", "START")).upper()
            liquidate = bool(body.get("liquidate_on_stop", False))
            if action == "RESET":
                state = FINAL_AGENT.reset_paper_capital(clear_live_history=True)
                if bool(body.get("reset_all", False)):
                    _reset_live_simulator_accounts(1000.0)
                self._send_json(
                    {
                        "ok": True,
                        "status": state["status"],
                        "message": "Portafolio Paper restaurado a $50,000.00 USDC.",
                        "state": state,
                        "risk_config": dict(FINAL_AGENT.risk_config),
                    }
                )
                return
            if action == "SET_RISK_PARAMS" or "stake_capital_pct" in body or "stop_loss_per_trade_pct" in body or "take_profit_per_trade_pct" in body:
                ok_r, msg_r, new_rcfg = FINAL_AGENT.set_stake_and_risk_bounds(
                    stake_capital_pct=body.get("stake_capital_pct"),
                    stop_loss_per_trade_pct=body.get("stop_loss_per_trade_pct"),
                    take_profit_per_trade_pct=body.get("take_profit_per_trade_pct"),
                )
                self._send_json(
                    {
                        "ok": ok_r,
                        "message": msg_r,
                        "risk_config": new_rcfg,
                        "state": FINAL_AGENT.db.get_state(),
                    },
                    status=200 if ok_r else 400,
                )
                return
            res = FINAL_AGENT.set_human_control(action=action, liquidate_on_stop=liquidate)
            self._send_json(res)
            return

        if path == "/api/final_agent/cycle":
            ok_auth, auth_msg = self._authenticate_protected_request("/api/final_agent/cycle")
            if not ok_auth:
                self._send_json({"ok": False, "error_code": "INVALID_API_KEY", "message": auth_msg}, status=401)
                return
            klines, poly_prob = self._get_current_klines_and_poly_prob()
            book_metrics = self._get_current_book_metrics(poly_prob=poly_prob)
            active_tid = str(POLY_5M_SYNC_CACHE.get("up_token_id") or FAST_CACHE.get("token_id") or "")
            mode = str(body.get("mode", "LIVE")).upper()
            res = FINAL_AGENT.run_mandatory_7step_cycle(
                raw_klines=klines,
                poly_clob_prob=poly_prob,
                mode=mode,
                market_question=POLY_5M_SYNC_CACHE.get("title") or "Polymarket BTC Up or Down 5m",
                book_metrics=book_metrics,
                token_id=active_tid,
            )
            self._send_json(res)
            return

        if path == "/api/final_agent/model":
            ok_auth, auth_msg = self._authenticate_protected_request("/api/final_agent/model")
            if not ok_auth:
                self._send_json({"ok": False, "error_code": "INVALID_API_KEY", "message": auth_msg}, status=401)
                return
            requested_model = str(body.get("model", "")).strip()
            requested_scout_mode = str(body.get("office_scout_mode", "")).strip()
            requested_provider = str(body.get("provider_mode", "")).strip()
            requested_api_model = str(body.get("api_model", "")).strip()
            messages = []
            ok_all = True

            if requested_provider:
                ok_prov, msg_prov = FINAL_AGENT.gateway.set_provider_mode(requested_provider)
                ok_all = ok_all and ok_prov
                messages.append(msg_prov)

            if requested_api_model:
                ok_api_m, msg_api_m = FINAL_AGENT.gateway.set_api_model(requested_api_model)
                ok_all = ok_all and ok_api_m
                messages.append(msg_api_m)

            if requested_model:
                ok_set, msg_set = FINAL_AGENT.gateway.set_model(requested_model)
                ok_all = ok_all and ok_set
                messages.append(msg_set)

            if requested_scout_mode:
                ok_mode, msg_mode = FINAL_AGENT.gateway.set_office_scout_mode(requested_scout_mode)
                ok_all = ok_all and ok_mode
                messages.append(msg_mode)

            if not any([requested_model, requested_scout_mode, requested_provider, requested_api_model]):
                ok_all = False
                messages.append("Especifica 'provider_mode', 'model', 'api_model' o 'office_scout_mode'.")

            self._send_json({
                "ok": ok_all,
                "provider_mode": FINAL_AGENT.gateway.provider_mode,
                "api_model": FINAL_AGENT.gateway.api_model,
                "api_configured": FINAL_AGENT.gateway.is_api_configured(),
                "model": FINAL_AGENT.gateway.model_name,
                "executable_model": (
                    FINAL_AGENT.gateway.api_model
                    if FINAL_AGENT.gateway.provider_mode == "api"
                    else FINAL_AGENT.gateway._resolve_executable_model(FINAL_AGENT.gateway.model_name)
                ),
                "office_scout_mode": FINAL_AGENT.gateway.office_scout_mode,
                "scout_model": FINAL_AGENT.gateway.scout_model,
                "available_models": FINAL_AGENT.gateway.available_models,
                "supported_models": FINAL_AGENT.gateway.get_supported_models(),
                "message": " ".join(messages),
            }, status=200 if ok_all else 400)
            return

        self.send_error(404, "Ruta POST no encontrada")

    def log_message(self, format, *args):
        pass


def run_startup_rl_100_candles(epochs: int = 60) -> dict:
    """
    Ejecuta el entrenamiento por refuerzo inicial (LayaRLAgent) al arrancar el programa
    usando exactamente las últimas 100 velas cerradas de 5 minutos de BTC + datos Polymarket.
    """
    t0 = time.perf_counter()
    klines_100 = fetch_closed_btc_5m_candles(limit=100)

    markets = CACHED_MARKETS or fetch_active_btc_markets()
    token_id = ""
    market_question = "Bitcoin 5m Volatility Market"
    if markets:
        token_id = str(markets[0].get("token_id") or "")
        market_question = str(markets[0].get("question") or market_question)

    poly_hist = []
    if token_id:
        try:
            poly_hist = fetch_polymarket_history(token_id)
        except Exception:
            poly_hist = []

    book_metrics = (
        fetch_polymarket_book(token_id)
        if token_id
        else _default_fallback_book(0.5, 0.015)
    )
    now_ts = time.time()
    FAST_CACHE["ts"] = now_ts
    FAST_CACHE["book_ts"] = now_ts
    FAST_CACHE["token_id"] = token_id
    FAST_CACHE["poly_hist"] = poly_hist
    FAST_CACHE["book"] = book_metrics
    FAST_CACHE["klines"] = klines_100

    result = train_and_evaluate_laya(
        klines=klines_100,
        poly_history=poly_hist,
        book_metrics=book_metrics,
        market_question=market_question,
        token_id=token_id,
        threshold=None,
        rl_epochs=max(15, int(epochs)),
        force_open_bet=False,
        force_settle_bet=False,
    )
    result["token_id"] = token_id
    result["poly_5m_sync"] = POLY_5M_SYNC_CACHE

    with _COMPARE_CACHE_LOCK:
        _COMPARE_CACHE["ts"] = time.time()
        _COMPARE_CACHE["key"] = ":None"
        _COMPARE_CACHE["data"] = result

    rl_info = result.get("rl", {})
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    print(
        f"[Startup RL] Entrenamiento inicial completado con {len(klines_100)} velas cerradas de 5m en {elapsed_ms} ms "
        f"| Episodios: {rl_info.get('episodes_trained')} | Fiabilidad: {rl_info.get('calibration_index_pct')}% "
        f"| Umbral: {rl_info.get('optimal_threshold')}",
        flush=True,
    )
    return {
        "ok": True,
        "candles_used": len(klines_100),
        "elapsed_ms": elapsed_ms,
        "rl": rl_info,
        "token_id": token_id,
    }


def _bootstrap_and_schedule_final_agent():
    """
    Al iniciar el servidor:
    1. Entrena LayaRLAgent con las últimas 100 velas cerradas de 5 minutos.
    2. Ejecuta el ciclo inicial y programa ciclos periódicos sobre cada nueva vela cerrada de 5m.
    """
    try:
        run_startup_rl_100_candles(epochs=60)
    except Exception as exc:
        print(f"[Aviso] Entrenamiento RL inicial 100 velas: {exc}")

    try:
        klines = FAST_CACHE.get("klines") or fetch_closed_btc_5m_candles(limit=100)
        FAST_CACHE["klines"] = klines
        FAST_CACHE["ts"] = time.time()
        up_cents = POLY_5M_SYNC_CACHE.get("up_cents") or 51
        poly_prob = float(np.clip(up_cents / 100.0, 0.05, 0.95))
        book_metrics = get_live_clob_book_metrics(poly_prob=poly_prob)
        active_tid = str(POLY_5M_SYNC_CACHE.get("up_token_id") or FAST_CACHE.get("token_id") or "")
        FINAL_AGENT.run_mandatory_7step_cycle(
            raw_klines=klines,
            poly_clob_prob=poly_prob,
            mode="LIVE",
            book_metrics=book_metrics,
            token_id=active_tid,
        )
    except Exception as exc:
        print(f"[Aviso] Bootstrap inicial del Agente: {exc}")

    while True:
        time.sleep(15.0)
        try:
            state = FINAL_AGENT.db.get_state()
            if state.get("status") == "RUNNING":
                klines = fetch_closed_btc_5m_candles(limit=100)
                FAST_CACHE["klines"] = klines
                FAST_CACHE["ts"] = time.time()
                up_cents = POLY_5M_SYNC_CACHE.get("up_cents") or 51
                poly_prob = float(np.clip(up_cents / 100.0, 0.05, 0.95))
                book_metrics = get_live_clob_book_metrics(poly_prob=poly_prob)
                active_tid = str(POLY_5M_SYNC_CACHE.get("up_token_id") or FAST_CACHE.get("token_id") or "")
                FINAL_AGENT.run_mandatory_7step_cycle(
                    raw_klines=klines,
                    poly_clob_prob=poly_prob,
                    mode="LIVE",
                    market_question=POLY_5M_SYNC_CACHE.get("title") or "Polymarket BTC Up or Down 5m",
                    book_metrics=book_metrics,
                    token_id=active_tid,
                )
        except Exception:
            pass


if __name__ == "__main__":
    FINAL_AGENT.gateway.warmup_model_async()
    t_sync = threading.Thread(target=_background_poly_5m_poller, daemon=True)
    t_sync.start()
    t_agent = threading.Thread(target=_bootstrap_and_schedule_final_agent, daemon=True)
    t_agent.start()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), LayaDashboardHandler)
    print(f"Servidor Laya AI + Polymarket BTC 5m activo en: http://localhost:{PORT}")
    server.serve_forever()

"""
execution/api_client.py
HTTP client for https://algotrading.sanyamchhabra.in
Handles retries, rate-limit back-off, and response parsing.
"""
import time
import logging
import sys, os
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)


def _build_session() -> requests.Session:
    session = requests.Session()
    retry   = Retry(total=4, backoff_factor=1.0,
                    status_forcelist=[500, 502, 503, 504],
                    allowed_methods=["GET", "POST"])
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://",  adapter)
    session.mount("https://", adapter)
    session.headers.update({"X-API-Key": config.TEAM_API_KEY})
    return session


_session = _build_session()


def _get(endpoint: str, params: dict = None) -> dict | None:
    url   = f"{config.API_BASE_URL}{endpoint}"
    delay = 1.0
    for _ in range(4):
        try:
            r = _session.get(url, params=params, timeout=8)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                logger.warning("Rate limited %s — sleeping %.1fs", endpoint, delay)
                time.sleep(delay); delay *= 2; continue
            logger.error("GET %s → HTTP %d: %s", endpoint, r.status_code, r.text[:120])
            return None
        except requests.RequestException as e:
            logger.warning("GET %s error: %s", endpoint, e)
            time.sleep(delay); delay *= 2
    return None


def _post(endpoint: str, payload: dict = None) -> dict | None:
    url   = f"{config.API_BASE_URL}{endpoint}"
    delay = 1.0
    for _ in range(4):
        try:
            r = _session.post(url, json=payload or {}, timeout=8)
            if r.status_code in (200, 201):
                return r.json()
            if r.status_code == 429:
                logger.warning("Rate limited %s — sleeping %.1fs", endpoint, delay)
                time.sleep(delay); delay *= 2; continue
            logger.error("POST %s → HTTP %d: %s", endpoint, r.status_code, r.text[:120])
            return None
        except requests.RequestException as e:
            logger.warning("POST %s error: %s", endpoint, e)
            time.sleep(delay); delay *= 2
    return None


# ── Public API wrappers ───────────────────────────────────────────────────────

def get_price() -> dict | None:
    """GET /api/price → {price, open, high, low, close, volume, tick_number, timestamp, phase}"""
    return _get("/api/price")

def get_portfolio() -> dict | None:
    """GET /api/portfolio → {cash, shares, net_worth, pnl_pct}"""
    return _get("/api/portfolio")

def get_history(limit: int = 200) -> list | None:
    """GET /api/history → list of recent tick dicts"""
    data = _get("/api/history", params={"limit": limit})
    if isinstance(data, list):  return data
    if isinstance(data, dict):  return data.get("history") or data.get("data") or []
    return []

def get_leaderboard() -> list | None:
    """GET /api/leaderboard"""
    data = _get("/api/leaderboard")
    if isinstance(data, list):  return data
    if isinstance(data, dict):  return data.get("leaderboard") or []
    return []

def place_buy(quantity: int) -> dict | None:
    """POST /api/buy {quantity: n}"""
    if quantity <= 0:
        logger.warning("place_buy(0) skipped")
        return None
    logger.info("▲ BUY  qty=%d", quantity)
    return _post("/api/buy", {"quantity": quantity})

def place_sell(quantity: int) -> dict | None:
    """POST /api/sell {quantity: n}"""
    if quantity <= 0:
        logger.warning("place_sell(0) skipped")
        return None
    logger.info("▼ SELL qty=%d", quantity)
    return _post("/api/sell", {"quantity": quantity})

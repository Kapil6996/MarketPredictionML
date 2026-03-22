"""
api_client.py
Thread-safe HTTP client for the competition market API.
Handles retries, rate-limit back-off, and JSON parsing.
"""

import time
import logging
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import config

logger = logging.getLogger(__name__)


def _build_session() -> requests.Session:
    """Create a requests Session with automatic retry on transient errors."""
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"X-API-Key": config.TEAM_API_KEY})
    return session


_session = _build_session()


def _get(endpoint: str, params: dict = None, retries: int = 3) -> dict | None:
    """
    Perform a GET request, handling 429 rate-limit with exponential back-off.
    Returns parsed JSON dict or None on failure.
    """
    url = f"{config.API_BASE_URL}{endpoint}"
    delay = 1.0
    for attempt in range(retries):
        try:
            resp = _session.get(url, params=params, timeout=8)
            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code == 429:
                logger.warning("Rate limited on GET %s — sleeping %.1fs", endpoint, delay)
                time.sleep(delay)
                delay *= 2
            else:
                logger.error("GET %s returned HTTP %d: %s", endpoint, resp.status_code, resp.text[:200])
                return None
        except requests.RequestException as exc:
            logger.error("GET %s error: %s", endpoint, exc)
            time.sleep(delay)
            delay *= 2
    return None


def _post(endpoint: str, payload: dict = None, retries: int = 3) -> dict | None:
    """
    Perform a POST request with retry / back-off logic.
    Returns parsed JSON dict or None on failure.
    """
    url = f"{config.API_BASE_URL}{endpoint}"
    delay = 1.0
    for attempt in range(retries):
        try:
            resp = _session.post(url, json=payload or {}, timeout=8)
            if resp.status_code in (200, 201):
                return resp.json()
            elif resp.status_code == 429:
                logger.warning("Rate limited on POST %s — sleeping %.1fs", endpoint, delay)
                time.sleep(delay)
                delay *= 2
            else:
                logger.error("POST %s returned HTTP %d: %s", endpoint, resp.status_code, resp.text[:200])
                return None
        except requests.RequestException as exc:
            logger.error("POST %s error: %s", endpoint, exc)
            time.sleep(delay)
            delay *= 2
    return None


# ── Public API wrappers ───────────────────────────────────────────────────────

def get_price() -> dict | None:
    """
    GET /api/price
    Returns dict with keys: price, open, high, low, close, volume,
    tick_number, timestamp
    """
    return _get("/api/price")


def get_portfolio() -> dict | None:
    """
    GET /api/portfolio
    Returns dict with keys: cash, shares, net_worth (and possibly others).
    """
    return _get("/api/portfolio")


def get_history(limit: int = 200) -> list[dict] | None:
    """
    GET /api/history
    Returns list of recent tick dicts (price, volume, tick_number, …).
    """
    data = _get("/api/history", params={"limit": limit})
    # API may return a list directly or wrapped in a dict
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get("history") or data.get("data") or []
    return None


def get_leaderboard() -> list[dict] | None:
    """GET /api/leaderboard"""
    data = _get("/api/leaderboard")
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get("leaderboard") or data.get("teams") or []
    return None


def place_buy(quantity: int) -> dict | None:
    """
    POST /api/buy  { "quantity": quantity }
    Returns confirmation dict or None on failure.
    """
    if quantity <= 0:
        logger.warning("place_buy called with quantity=%d — skipped", quantity)
        return None
    logger.info("→ BUY %d shares", quantity)
    return _post("/api/buy", {"quantity": quantity})


def place_sell(quantity: int) -> dict | None:
    """
    POST /api/sell  { "quantity": quantity }
    Returns confirmation dict or None on failure.
    """
    if quantity <= 0:
        logger.warning("place_sell called with quantity=%d — skipped", quantity)
        return None
    logger.info("→ SELL %d shares", quantity)
    return _post("/api/sell", {"quantity": quantity})

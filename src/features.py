"""
features.py
Compute all ~30 trading signals from OHLCV data.

Works in two modes:
  1. Batch mode  : compute_features(df)  → enriched DataFrame (for training)
  2. Inference   : compute_features_from_lists(...)  → dict of latest values (for live agent)
"""

import numpy as np
import pandas as pd


# ── helpers ───────────────────────────────────────────────────────────────────

def _rolling_mean(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(arr).rolling(w, min_periods=w).mean().values

def _rolling_std(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(arr).rolling(w, min_periods=w).std().values

def _safe_div(a, b, fill=0.0):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(b != 0, a / b, fill)


# ── main feature computation ──────────────────────────────────────────────────

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a DataFrame with columns [Open, High, Low, Close, Volume],
    return the same DataFrame enriched with ~30 additional feature columns.
    All computations are strictly backward-looking — no look-ahead.
    """
    out = df.copy()

    c = out['Close'].values.astype(float)
    o = out['Open'].values.astype(float)
    h = out['High'].values.astype(float)
    l = out['Low'].values.astype(float)
    v = out['Volume'].values.astype(float)

    # ── Group A: Mean Reversion ───────────────────────────────────────────────

    # Z-scores at 20, 30, 60 period windows
    for w in [20, 30, 60]:
        rm = _rolling_mean(c, w)
        rs = _rolling_std(c, w)
        out[f'zscore_{w}'] = _safe_div(c - rm, rs, fill=0.0)

    # Bollinger Bands (20-period, 2σ)
    bb_mid   = _rolling_mean(c, 20)
    bb_std   = _rolling_std(c, 20)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_width = bb_upper - bb_lower
    out['bb_pct']        = _safe_div(c - bb_lower, bb_width, fill=0.5)
    out['bb_width_norm'] = _safe_div(bb_width, bb_mid, fill=0.0)

    # RSI (14-period, Wilder EMA)
    delta    = np.diff(c, prepend=c[0])
    gain     = np.where(delta > 0, delta, 0.0)
    loss     = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gain).ewm(com=13, adjust=False).mean().values
    avg_loss = pd.Series(loss).ewm(com=13, adjust=False).mean().values
    rs       = _safe_div(avg_gain, avg_loss, fill=100.0)
    out['rsi_14'] = 100.0 - (100.0 / (1.0 + rs))

    # Rolling VWAP (30-period)
    typical  = (h + l + c) / 3.0
    vwap_num = pd.Series(typical * v).rolling(30, min_periods=1).sum().values
    vwap_den = pd.Series(v).rolling(30, min_periods=1).sum().values
    vwap     = _safe_div(vwap_num, vwap_den, fill=1.0) * np.where(vwap_den == 0, typical, 1.0)
    vwap     = np.where(vwap_den > 0, vwap_num / np.maximum(vwap_den, 1e-10), typical)
    out['price_vs_vwap'] = _safe_div(c - vwap, vwap, fill=0.0)

    # ── Group B: Momentum ─────────────────────────────────────────────────────

    for lag in [5, 10, 20]:
        shifted = pd.Series(c).shift(lag).values
        out[f'roc_{lag}'] = _safe_div(c - shifted, shifted, fill=0.0)

    # MACD (12, 26, 9)
    ema12          = pd.Series(c).ewm(span=12, adjust=False).mean().values
    ema26          = pd.Series(c).ewm(span=26, adjust=False).mean().values
    macd_line      = ema12 - ema26
    macd_signal    = pd.Series(macd_line).ewm(span=9, adjust=False).mean().values
    out['macd_hist'] = macd_line - macd_signal
    out['macd_line'] = macd_line

    # SMAs for regime detection and cross signals
    for w in [5, 10, 20, 50]:
        out[f'sma_{w}'] = _rolling_mean(c, w)

    sma5  = out['sma_5'].values
    sma20 = out['sma_20'].values
    sma50 = out['sma_50'].values

    out['price_vs_sma20'] = _safe_div(c - sma20, sma20, fill=0.0)
    out['price_vs_sma50'] = _safe_div(c - sma50, sma50, fill=0.0)
    out['sma5_vs_sma20']  = _safe_div(sma5 - sma20, sma20, fill=0.0)
    out['sma20_vs_sma50'] = _safe_div(sma20 - sma50, sma50, fill=0.0)

    # ── Group C: Volatility ───────────────────────────────────────────────────

    # ATR (14-period)
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    tr     = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr14  = pd.Series(tr).ewm(span=14, adjust=False).mean().values
    out['atr_14']  = atr14
    out['atr_pct'] = _safe_div(atr14, c, fill=0.0)

    # Rolling volatility and volatility regime ratio
    vol5  = _rolling_std(c, 5)
    vol20 = _rolling_std(c, 20)
    out['rolling_vol_5']  = vol5
    out['rolling_vol_20'] = vol20
    out['vol_ratio_5_20'] = _safe_div(vol5, vol20, fill=1.0)

    # ── Group D: Volume Microstructure ────────────────────────────────────────

    v_ma10 = _rolling_mean(v, 10)
    v_ma20 = _rolling_mean(v, 20)
    out['vol_ratio_10'] = _safe_div(v, v_ma10, fill=1.0)
    out['vol_ratio_20'] = _safe_div(v, v_ma20, fill=1.0)

    # On-Balance Volume slope (5-bar)
    direction = np.sign(np.diff(c, prepend=c[0]))
    obv       = np.cumsum(v * direction)
    out['obv_slope'] = pd.Series(obv).diff(5).fillna(0.0).values

    # Volume-price divergence: high volume + flat price = accumulation
    price_chg5 = np.abs(pd.Series(c).pct_change(5).fillna(0.0).values)
    out['vol_price_div'] = _safe_div(out['vol_ratio_10'].values, 1.0 + price_chg5 * 100.0, fill=0.0)

    # ── Group E: OHLC Microstructure ──────────────────────────────────────────

    candle_range = np.maximum(h - l, 1e-10)
    candle_body  = np.abs(c - o)
    upper_wick   = h - np.maximum(o, c)
    lower_wick   = np.minimum(o, c) - l

    out['candle_body_pct'] = candle_body / candle_range
    out['upper_wick_pct']  = np.maximum(upper_wick, 0.0) / candle_range
    out['lower_wick_pct']  = np.maximum(lower_wick, 0.0) / candle_range
    out['bullish_candle']  = (c > o).astype(float)

    prev_c2      = pd.Series(c).shift(1).values
    out['gap_pct'] = _safe_div(o - prev_c2, np.where(prev_c2 > 0, prev_c2, 1.0), fill=0.0)

    # ── Group F: Regime Detection ─────────────────────────────────────────────

    # Trend regime:  1 = uptrend, -1 = downtrend, 0 = sideways
    trending_up   = ((sma5 > sma20) & (sma20 > sma50)).astype(float)
    trending_down = ((sma5 < sma20) & (sma20 < sma50)).astype(float)
    out['regime_trend'] = trending_up - trending_down

    # Chop regime: low vol_ratio + small recent price range
    out['regime_chop'] = (out['vol_ratio_5_20'].values < 0.80).astype(float)

    return out


# ── inference helper ──────────────────────────────────────────────────────────

def compute_features_from_lists(
    closes:  list,
    opens:   list = None,
    highs:   list = None,
    lows:    list = None,
    volumes: list = None,
) -> dict:
    """
    Lightweight inference wrapper for the live agent.
    Accepts plain Python lists and returns a dict of the latest feature values.
    Requires ≥60 data points for full signal coverage.
    """
    if len(closes) < 5:
        return {}

    c = np.array(closes, dtype=float)
    o = np.array(opens,   dtype=float) if opens   is not None else c.copy()
    h = np.array(highs,   dtype=float) if highs   is not None else c.copy()
    l = np.array(lows,    dtype=float) if lows    is not None else c.copy()
    v = np.array(volumes, dtype=float) if volumes is not None else np.ones(len(c))

    df = pd.DataFrame({'Open': o, 'High': h, 'Low': l, 'Close': c, 'Volume': v})
    result = compute_features(df)

    last = result.iloc[-1].to_dict()
    return {k: float(v) for k, v in last.items() if not (isinstance(v, float) and np.isnan(v))}


# ── canonical feature list (must match training) ──────────────────────────────

def get_feature_names() -> list:
    """Return the ordered list of feature column names used by the ML model."""
    return [
        # Mean reversion
        'zscore_20', 'zscore_30', 'zscore_60',
        'bb_pct', 'bb_width_norm', 'rsi_14', 'price_vs_vwap',
        # Momentum
        'roc_5', 'roc_10', 'roc_20',
        'macd_hist', 'macd_line',
        'price_vs_sma20', 'price_vs_sma50', 'sma5_vs_sma20', 'sma20_vs_sma50',
        # Volatility
        'atr_pct', 'rolling_vol_5', 'rolling_vol_20', 'vol_ratio_5_20',
        # Volume
        'vol_ratio_10', 'vol_ratio_20', 'obv_slope', 'vol_price_div',
        # OHLC microstructure
        'candle_body_pct', 'upper_wick_pct', 'lower_wick_pct',
        'bullish_candle', 'gap_pct',
        # Regime
        'regime_trend', 'regime_chop',
    ]

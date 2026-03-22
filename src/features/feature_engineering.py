"""
features/feature_engineering.py
All feature computation for the Asset Alpha trading system.

Features generated (70+ total):
  - Log returns & price acceleration
  - Lag features (1, 3, 5, 10 steps) for close, return, volume
  - Rolling mean & std (5, 10, 20, 60)
  - Rolling Z-score (20, 30, 60)
  - Momentum / Rate of Change (1, 3, 5, 10)
  - RSI (14)
  - MACD (12/26/9)
  - ATR (14) + volatility regime
  - Volume ratio, volume change
  - OBV slope
  - Volume-price divergence
  - Bollinger Bands (20-period)
  - Rolling VWAP (30)
  - SMA cross signals (5/10/20/50)
  - OHLC microstructure (body, wicks, gap)
  - Regime detection (trend / chop)
  - Stochastic %K/%D
  - Williams %R
  - CCI (Commodity Channel Index)
"""
import numpy as np
import pandas as pd
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def _safe_div(a, b, fill=0.0):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(b != 0, a / b, fill)


def _rolling_mean(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(arr).rolling(w, min_periods=w).mean().values


def _rolling_std(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(arr).rolling(w, min_periods=w).std().values


def _rolling_min(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(arr).rolling(w, min_periods=w).min().values


def _rolling_max(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(arr).rolling(w, min_periods=w).max().values


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input:  DataFrame with columns [Open, High, Low, Close, Volume]
    Output: Same DataFrame with all feature columns appended.
    All computations are strictly backward-looking (no look-ahead bias).
    """
    out = df.copy()

    c = out['Close'].values.astype(float)
    o = out['Open'].values.astype(float)
    h = out['High'].values.astype(float)
    l = out['Low'].values.astype(float)
    v = out['Volume'].values.astype(float)

    # ── 1. Log Returns & Price Acceleration ──────────────────────────────────
    log_ret = np.diff(np.log(np.maximum(c, 1e-10)), prepend=0)
    out['log_return'] = log_ret

    roc1_prev = pd.Series(log_ret).shift(1).values
    out['price_accel'] = log_ret - roc1_prev

    # ── 2. Lag Features ───────────────────────────────────────────────────────
    for lag in config.LAG_STEPS:
        out[f'close_lag_{lag}']  = pd.Series(c).shift(lag).values
        out[f'return_lag_{lag}'] = pd.Series(log_ret).shift(lag).values
        out[f'volume_lag_{lag}'] = pd.Series(v).shift(lag).values

    # ── 3. Rolling Mean & Std ─────────────────────────────────────────────────
    for w in config.ROLL_WINDOWS:
        rm = _rolling_mean(c, w)
        rs = _rolling_std(c, w)
        out[f'roll_mean_{w}']     = rm
        out[f'roll_std_{w}']      = rs
        out[f'price_vs_mean_{w}'] = _safe_div(c - rm, rm)

    # ── 4. Rolling Z-Score ────────────────────────────────────────────────────
    for w in [20, 30, 60]:
        rm = _rolling_mean(c, w)
        rs = _rolling_std(c, w)
        out[f'zscore_{w}'] = _safe_div(c - rm, rs)

    # ── 5. Momentum (Rate of Change) ──────────────────────────────────────────
    for lag in config.LAG_STEPS:
        shifted = pd.Series(c).shift(lag).values
        out[f'roc_{lag}'] = _safe_div(c - shifted, np.abs(shifted))

    # ── 6. RSI (14) ───────────────────────────────────────────────────────────
    delta    = np.diff(c, prepend=c[0])
    gain     = np.where(delta > 0, delta, 0.0)
    loss     = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gain).ewm(com=config.RSI_PERIOD - 1, adjust=False).mean().values
    avg_loss = pd.Series(loss).ewm(com=config.RSI_PERIOD - 1, adjust=False).mean().values
    rs       = _safe_div(avg_gain, avg_loss, fill=100.0)
    out['rsi_14'] = 100.0 - (100.0 / (1.0 + rs))

    # ── 7. MACD (12/26/9) ───────────────────────────────────────────────────
    ema12       = pd.Series(c).ewm(span=config.MACD_FAST,   adjust=False).mean().values
    ema26       = pd.Series(c).ewm(span=config.MACD_SLOW,   adjust=False).mean().values
    macd_line   = ema12 - ema26
    macd_sig    = pd.Series(macd_line).ewm(span=config.MACD_SIGNAL, adjust=False).mean().values
    out['macd_line']   = macd_line
    out['macd_signal'] = macd_sig
    out['macd_hist']   = macd_line - macd_sig
    out['macd_norm']   = _safe_div(macd_line - macd_sig, np.abs(ema26))  # normalised MACD hist

    # ── 8. ATR (14) + Volatility Regime ──────────────────────────────────────
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    tr     = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr14  = pd.Series(tr).ewm(span=config.ATR_PERIOD, adjust=False).mean().values
    out['atr_14']  = atr14
    out['atr_pct'] = _safe_div(atr14, c)

    vol5  = _rolling_std(c, 5)
    vol20 = _rolling_std(c, 20)
    out['rolling_vol_5']  = vol5
    out['rolling_vol_20'] = vol20
    out['vol_ratio_5_20'] = _safe_div(vol5, vol20, fill=1.0)

    # Volatility z-score (detects vol spikes)
    vol_ma10 = _rolling_mean(atr14, 10)
    vol_std10 = _rolling_std(atr14, 10)
    out['vol_zscore'] = _safe_div(atr14 - vol_ma10, vol_std10)

    # ── 9. Volume Features ────────────────────────────────────────────────────
    v_ma10 = pd.Series(v).rolling(10, min_periods=1).mean().values
    v_ma20 = pd.Series(v).rolling(20, min_periods=1).mean().values
    out['vol_ratio_10']  = _safe_div(v, v_ma10, fill=1.0)
    out['vol_ratio_20']  = _safe_div(v, v_ma20, fill=1.0)
    out['volume_change'] = pd.Series(v).pct_change(1).fillna(0).values
    out['volume_log']    = np.log1p(v)

    # OBV slope
    d_sign = np.sign(np.diff(c, prepend=c[0]))
    obv    = np.cumsum(v * d_sign)
    out['obv_slope'] = pd.Series(obv).diff(5).fillna(0.0).values
    # Normalised OBV slope
    obv_std = _rolling_std(obv, 20)
    out['obv_slope_norm'] = _safe_div(out['obv_slope'].values, np.where(obv_std > 0, obv_std, 1.0))

    # Volume-price divergence (silent accumulation signal)
    pc5 = np.abs(pd.Series(c).pct_change(5).fillna(0).values)
    out['vol_price_div'] = _safe_div(out['vol_ratio_10'].values, 1.0 + pc5 * 100.0)

    # ── 10. Bollinger Bands ───────────────────────────────────────────────────
    bb_mid   = _rolling_mean(c, 20)
    bb_std   = _rolling_std(c, 20)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_width = bb_upper - bb_lower
    out['bb_pct']        = _safe_div(c - bb_lower, bb_width, fill=0.5)
    out['bb_width_norm'] = _safe_div(bb_width, bb_mid)
    out['bb_squeeze']    = (bb_width < _rolling_mean(bb_width, 20)).astype(float)

    # ── 11. Rolling VWAP (30) ─────────────────────────────────────────────────
    typ  = (h + l + c) / 3.0
    vnum = pd.Series(typ * v).rolling(30, min_periods=1).sum().values
    vden = pd.Series(v).rolling(30, min_periods=1).sum().values
    vwap = np.where(vden > 0, vnum / np.maximum(vden, 1e-10), typ)
    out['price_vs_vwap'] = _safe_div(c - vwap, vwap)

    # ── 12. SMAs for regime + cross signals ──────────────────────────────────
    for w in [5, 10, 20, 50]:
        out[f'sma_{w}'] = _rolling_mean(c, w)

    s5   = out['sma_5'].values
    s10  = out['sma_10'].values
    s20  = out['sma_20'].values
    s50  = out['sma_50'].values
    out['price_vs_sma20'] = _safe_div(c - s20, s20)
    out['price_vs_sma50'] = _safe_div(c - s50, s50)
    out['sma5_vs_sma20']  = _safe_div(s5  - s20, s20)
    out['sma10_vs_sma20'] = _safe_div(s10 - s20, s20)
    out['sma20_vs_sma50'] = _safe_div(s20 - s50, s50)

    # ── 13. OHLC Microstructure ───────────────────────────────────────────────
    cr = np.maximum(h - l, 1e-10)
    out['candle_body_pct'] = np.abs(c - o) / cr
    out['upper_wick_pct']  = np.maximum(h - np.maximum(o, c), 0.0) / cr
    out['lower_wick_pct']  = np.maximum(np.minimum(o, c) - l, 0.0) / cr
    out['bullish_candle']  = (c > o).astype(float)
    prev_c2 = pd.Series(c).shift(1).values
    out['gap_pct'] = _safe_div(o - prev_c2, np.where(prev_c2 > 0, prev_c2, 1.0))
    # Close position within bar (0 = near low, 1 = near high)
    out['close_position'] = _safe_div(c - l, cr, fill=0.5)

    # ── 14. Regime Detection ──────────────────────────────────────────────────
    trending_up   = ((s5 > s20) & (s20 > s50)).astype(float)
    trending_down = ((s5 < s20) & (s20 < s50)).astype(float)
    out['regime_trend'] = trending_up - trending_down   # -1, 0, +1
    out['regime_chop']  = (out['vol_ratio_5_20'].values < 0.80).astype(float)

    # ── 15. Stochastic Oscillator (%K/%D) ────────────────────────────────────
    low14  = _rolling_min(l, 14)
    high14 = _rolling_max(h, 14)
    stoch_k = _safe_div(c - low14, high14 - low14, fill=0.5) * 100.0
    stoch_d = pd.Series(stoch_k).rolling(3, min_periods=3).mean().values
    out['stoch_k'] = stoch_k
    out['stoch_d'] = stoch_d
    out['stoch_diff'] = stoch_k - stoch_d

    # ── 16. Williams %R ───────────────────────────────────────────────────────
    out['williams_r'] = _safe_div(high14 - c, high14 - low14, fill=0.5) * -100.0

    # ── 17. CCI (Commodity Channel Index, 20-period) ─────────────────────────
    tp      = (h + l + c) / 3.0
    tp_ma20 = _rolling_mean(tp, 20)
    tp_mad  = pd.Series(tp).rolling(20, min_periods=20).apply(
        lambda x: np.mean(np.abs(x - np.mean(x))), raw=True
    ).values
    out['cci_20'] = _safe_div(tp - tp_ma20, 0.015 * np.maximum(tp_mad, 1e-10))

    # ── 18. Price position relative to recent high/low ────────────────────────
    for w in [10, 20]:
        hi_w = _rolling_max(h, w)
        lo_w = _rolling_min(l, w)
        out[f'pct_from_high_{w}'] = _safe_div(c - hi_w, hi_w)
        out[f'pct_from_low_{w}']  = _safe_div(c - lo_w, lo_w)

    return out


def get_feature_names() -> list:
    """
    Returns the ordered list of feature column names used for ML training.
    This MUST stay consistent between training and inference.
    """
    names = ['log_return', 'price_accel']

    for lag in config.LAG_STEPS:
        names += [f'close_lag_{lag}', f'return_lag_{lag}', f'volume_lag_{lag}']

    for w in config.ROLL_WINDOWS:
        names += [f'roll_mean_{w}', f'roll_std_{w}', f'price_vs_mean_{w}']

    for w in [20, 30, 60]:
        names.append(f'zscore_{w}')

    for lag in config.LAG_STEPS:
        names.append(f'roc_{lag}')

    names += ['rsi_14']
    names += ['macd_line', 'macd_signal', 'macd_hist', 'macd_norm']
    names += ['atr_14', 'atr_pct', 'rolling_vol_5', 'rolling_vol_20', 'vol_ratio_5_20', 'vol_zscore']
    names += ['vol_ratio_10', 'vol_ratio_20', 'volume_change', 'volume_log', 'obv_slope', 'obv_slope_norm', 'vol_price_div']
    names += ['bb_pct', 'bb_width_norm', 'bb_squeeze', 'price_vs_vwap']
    names += ['price_vs_sma20', 'price_vs_sma50', 'sma5_vs_sma20', 'sma10_vs_sma20', 'sma20_vs_sma50']
    names += ['candle_body_pct', 'upper_wick_pct', 'lower_wick_pct', 'bullish_candle', 'gap_pct', 'close_position']
    names += ['regime_trend', 'regime_chop']
    names += ['stoch_k', 'stoch_d', 'stoch_diff']
    names += ['williams_r']
    names += ['cci_20']
    names += ['pct_from_high_10', 'pct_from_low_10', 'pct_from_high_20', 'pct_from_low_20']
    return names


def engineer_features_live(closes, opens=None, highs=None, lows=None, volumes=None) -> dict:
    """
    Lightweight wrapper for live agent inference.
    Returns a dict of the latest feature values.
    Requires at least 70 data points for full coverage.
    """
    if len(closes) < 10:
        return {}
    c = np.array(closes, dtype=float)
    df = pd.DataFrame({
        'Open':   np.array(opens   or closes, dtype=float),
        'High':   np.array(highs   or closes, dtype=float),
        'Low':    np.array(lows    or closes, dtype=float),
        'Close':  c,
        'Volume': np.array(volumes or [1] * len(c), dtype=float),
    })
    out  = engineer_features(df)
    last = out.iloc[-1].to_dict()
    return {k: float(v) for k, v in last.items() if not (isinstance(v, float) and np.isnan(v))}

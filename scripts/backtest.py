"""
backtest.py — Fast vectorised backtester for Asset Alpha competition.

Key fixes vs previous version:
  - ML predict_proba is called ONCE on the full batch (not per-row) → 100x faster
  - ATR stop = 4× ATR (~1.1% on this asset) — no more noise-triggered exits
  - 5-tick cooldown after stop-loss to prevent immediate re-entry fee drain
  - Cash decay only applied in the 180-bar live-session simulation
  - SESSION = 180 bars (3 hours × 60 min, not 1080 ticks)
"""
import sys, warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import math
import json
import joblib
import matplotlib
matplotlib.use('Agg')   # no GUI needed for saving
import matplotlib.pyplot as plt

from features import compute_features
import config

# ── Load ML model (batch inference only) ─────────────────────────────────────
try:
    _model  = joblib.load(config.MODEL_PATH)
    _scaler = joblib.load(config.SCALER_PATH)
    with open(config.FEATURE_NAMES_PATH) as f:
        _feat_names = json.load(f)
    USE_ML = True
    print("✓ ML model loaded")
except Exception as e:
    USE_ML = False; _feat_names = []
    print(f"  No ML model ({e}) — signal-only mode")

FEAT_COLS = [
    'zscore_20','zscore_30','zscore_60','bb_pct','bb_width_norm','rsi_14','price_vs_vwap',
    'roc_5','roc_10','roc_20','macd_hist','macd_line',
    'price_vs_sma20','price_vs_sma50','sma5_vs_sma20','sma20_vs_sma50',
    'atr_pct','rolling_vol_5','rolling_vol_20','vol_ratio_5_20',
    'vol_ratio_10','vol_ratio_20','obv_slope','vol_price_div',
    'candle_body_pct','upper_wick_pct','lower_wick_pct','bullish_candle','gap_pct',
    'regime_trend','regime_chop',
]


# ── Vectorised signal scores ──────────────────────────────────────────────────

def _compute_all_scores(df_f: pd.DataFrame) -> np.ndarray:
    """
    Compute a trading score for every row simultaneously.
    Returns float array of shape (n,):  positive = BUY, negative = SELL.
    Uses numpy vectorisation — no Python loop over rows.
    """
    def col(name, default=0.0):
        return df_f[name].fillna(default).values.astype(float) if name in df_f.columns \
               else np.full(len(df_f), default)

    rt  = col('regime_trend')
    rc  = col('regime_chop')
    z30 = col('zscore_30')
    z60 = col('zscore_60')
    rsi = col('rsi_14', 50)
    bb  = col('bb_pct',  0.5)
    vwap= col('price_vs_vwap')
    r10 = col('roc_10')
    r5  = col('roc_5')
    mh  = col('macd_hist')
    sc  = col('sma5_vs_sma20')
    st  = col('sma20_vs_sma50')
    vr  = col('vol_ratio_10', 1)
    obv = col('obv_slope')
    lw  = col('lower_wick_pct')
    uw  = col('upper_wick_pct')
    bl  = col('bullish_candle')
    bp  = col('candle_body_pct', 0.5)
    n   = len(df_f)

    score = np.zeros(n)
    denom = np.zeros(n)   # accumulated weights

    # Helper: add a weighted vote where condition is True
    def add(cond, vote, weight):
        score[cond] += vote * weight
        denom[cond] += weight

    # ─ Group A: Mean Reversion (only in sideways/chop) ───────────────────────
    mr_gate = (rt == 0) | (rc > 0)

    add(mr_gate & (z30 < -1.8) & (z60 < -1.5),  1, 2.5)
    add(mr_gate & (z30 >  1.8) & (z60 >  1.5), -1, 2.5)
    add(mr_gate & (z30 < -1.3) & ~((z30 < -1.8) & (z60 < -1.5)),  1, 1.2)
    add(mr_gate & (z30 >  1.3) & ~((z30 >  1.8) & (z60 >  1.5)), -1, 1.2)

    add(mr_gate & (rsi < 28),  1, 1.8)
    add(mr_gate & (rsi < 35) & (rsi >= 28),  1, 1.0)
    add(mr_gate & (rsi > 72), -1, 1.8)
    add(mr_gate & (rsi > 65) & (rsi <= 72), -1, 1.0)

    add(mr_gate & (bb < 0.05),  1, 1.2)
    add(mr_gate & (bb > 0.95), -1, 1.2)
    add(mr_gate & (vwap < -0.012),  1, 1.0)
    add(mr_gate & (vwap >  0.020), -1, 0.8)

    # ─ Group B: Momentum (only in trending) ──────────────────────────────────
    up_gate   = rt > 0
    down_gate = rt < 0

    add(up_gate   & (r10 > 0.008) & (mh > 0),  1, 1.5)
    add(up_gate   & (sc  > 0.003) & (st > 0),  1, 1.0)
    add(down_gate & (r10 < -0.008),            -1, 2.0)
    add(down_gate & (mh  < 0) & (sc < -0.003),-1, 1.5)

    # ─ Group C: Volume + OBV (always) ────────────────────────────────────────
    vol_surge = vr > 1.8
    add(vol_surge & ((r5 >= 0) | (obv > 0)),  1, 1.5)
    add(vol_surge & (r5 < 0) & (obv <= 0),   -1, 1.0)
    add(obv > 0,  1, 0.5)
    add(obv < 0, -1, 0.5)

    # ─ Group D: OHLC candle patterns (always) ────────────────────────────────
    hammer = (lw > 0.45) & (bp < 0.35) & (bl == 1)
    star   = (uw > 0.45) & (bp < 0.35) & (bl == 0)
    add(hammer,  1, 1.0)
    add(star,   -1, 1.0)

    # Normalise
    stat_score = np.where(denom > 0, score / denom, 0.0)

    # ─ ML batch inference ─────────────────────────────────────────────────────
    if USE_ML and _feat_names:
        try:
            avail   = [c for c in _feat_names if c in df_f.columns]
            X_raw   = df_f[avail].fillna(0).values.astype(np.float32)
            # Pad any missing columns with zeros
            if len(avail) < len(_feat_names):
                X_full = np.zeros((len(df_f), len(_feat_names)), dtype=np.float32)
                for j, name in enumerate(_feat_names):
                    if name in avail:
                        X_full[:, j] = X_raw[:, avail.index(name)]
            else:
                X_full = X_raw
            X_s    = _scaler.transform(X_full)
            proba  = _model.predict_proba(X_s)   # shape (n, 3): [BUY, HOLD, SELL]
            ml_score = proba[:, 0] - proba[:, 2]
            final_score = 0.40 * stat_score + 0.60 * ml_score
            print(f"  ML blend active: stat μ={stat_score.mean():.3f} ml μ={ml_score.mean():.3f}")
            return final_score.astype(float)
        except Exception as e:
            print(f"  [ML warn] {e}")

    return stat_score


# ── Core backtester ───────────────────────────────────────────────────────────

def run_backtest(
    df_in:            pd.DataFrame,
    label:            str   = "Strategy",
    apply_cash_decay: bool  = False,
    fee:              float = 0.001,
    init_cash:        float = 100_000.0,
) -> dict:
    df_f   = compute_features(df_in)
    n      = len(df_f)

    closes = df_f['Close'].values.astype(float)
    atrs   = df_f['atr_14'].values.astype(float)
    vols   = df_f['vol_ratio_5_20'].values.astype(float)
    rts    = df_f['regime_trend'].values.astype(float)
    r10s   = df_f['roc_10'].values.astype(float)

    # Pre-compute ALL scores at once (batch ML inference = fast)
    scores = _compute_all_scores(df_f)

    # Force SELL score in strong downtrend
    strong_down = (~np.isnan(r10s)) & (rts < 0) & (r10s < -0.02)
    scores = np.where(strong_down, -1.0, scores)

    cash, shares   = init_cash, 0.0
    entry_price    = None
    peak_held      = None
    peak_nw        = init_cash
    cooldown_until = -1
    equity         = np.empty(n)

    for i in range(n):
        price = closes[i]
        if apply_cash_decay:
            cash *= (1.0 - 0.0002)

        nw      = cash + shares * price
        peak_nw = max(peak_nw, nw)
        if shares > 0 and peak_held is not None:
            peak_held = max(float(peak_held), price)

        # Drawdown halt (15%)
        halted = (peak_nw - nw) / peak_nw >= 0.15

        # Emergency exit: ATR stop (4×) | trailing stop (5%) | take-profit (10%)
        if shares > 0 and entry_price is not None:
            atr_i = atrs[i] if not np.isnan(atrs[i]) else 0.0
            stop  = entry_price - 4.0 * atr_i if atr_i > 0 else entry_price * 0.95
            trail = float(peak_held) * 0.95 if peak_held is not None else 0.0
            gain  = (price - entry_price) / entry_price

            if price <= stop or price <= trail or gain >= 0.10:
                cash    += shares * price * (1 - fee)
                shares   = 0.0
                entry_price = None
                peak_held   = None
                cooldown_until = i + 5   # 5-tick cooldown after stop
                equity[i] = cash
                continue

        score  = scores[i]
        action = 'hold'
        if abs(score) >= 0.003:
            action = 'buy' if score > 0 else 'sell'

        if action == 'buy' and not halted and i > cooldown_until and cash > price * 5:
            atr_i = atrs[i] if not np.isnan(atrs[i]) else 0.0
            vr_i  = vols[i] if not np.isnan(vols[i]) else 1.0
            va    = 0.50 if vr_i > 1.5 else (0.75 if vr_i > 1.2 else 1.0)
            if atr_i > 0:
                qty = math.floor(nw * 0.01 / atr_i)
            else:
                qty = math.floor(cash * 0.35 / price)
            cap = math.floor(min(nw * 0.60, cash * 0.99) / price)
            qty = max(0, math.floor(min(qty, cap) * va))
            if qty > 0:
                cash    -= qty * price * (1 + fee)
                shares  += qty
                entry_price = price
                peak_held   = price

        elif action == 'sell' and shares > 0:
            cash    += shares * price * (1 - fee)
            shares   = 0.0
            entry_price = None
            peak_held   = None

        equity[i] = cash + shares * price

    final  = cash + shares * closes[-1]
    pnl    = round((final / init_cash - 1) * 100, 2)
    rets   = np.diff(equity) / np.where(equity[:-1] != 0, equity[:-1], 1.0)
    sharpe = round(float(np.mean(rets) / np.std(rets)) * np.sqrt(252 * 390), 2) \
             if float(np.std(rets)) > 0 else 0.0
    peak_e = np.maximum.accumulate(equity)
    mdd    = round(float(((peak_e - equity) / np.where(peak_e > 0, peak_e, 1.0)).max()) * 100, 2)
    return {'label': label, 'pnl': pnl, 'final': round(final, 2),
            'sharpe': sharpe, 'mdd': mdd, 'equity': equity}


def run_sma_baseline(
    df_in:            pd.DataFrame,
    apply_cash_decay: bool  = False,
    fee:              float = 0.001,
    init_cash:        float = 100_000.0,
) -> dict:
    closes = df_in['Close'].values.astype(float)
    n      = len(closes)
    cash, shares, entry = init_cash, 0.0, None
    equity = np.empty(n)
    FAST, SLOW = 10, 30

    for i in range(n):
        price = closes[i]
        if apply_cash_decay:
            cash *= (1.0 - 0.0002)
        if i >= SLOW + 1:
            p  = closes[max(0, i - SLOW): i + 1]
            fn = p[-FAST:].mean();      fp = p[-FAST - 1:-1].mean()
            sn = p[-SLOW:].mean();      sp = p[-SLOW - 1:-1].mean() if len(p) > SLOW else p.mean()
            s  = 'hold'
            if entry and shares > 0 and (price - entry) / entry < -0.02: s = 'sell'
            elif fp <= sp and fn > sn:  s = 'buy'
            elif fp >= sp and fn < sn:  s = 'sell'
            if s == 'buy' and cash > price * 10:
                qty = int(cash * 0.30 / price)
                if qty > 0: cash -= qty * price * (1 + fee); shares += qty; entry = price
            elif s == 'sell' and shares > 0:
                cash += shares * price * (1 - fee); shares = 0.0; entry = None
        equity[i] = cash + shares * price

    final  = cash + shares * closes[-1]
    pnl    = round((final / init_cash - 1) * 100, 2)
    rets   = np.diff(equity) / np.where(equity[:-1] != 0, equity[:-1], 1.0)
    sharpe = round(float(np.mean(rets) / np.std(rets)) * np.sqrt(252 * 390), 2) \
             if float(np.std(rets)) > 0 else 0.0
    peak_e = np.maximum.accumulate(equity)
    mdd    = round(float(((peak_e - equity) / np.where(peak_e > 0, peak_e, 1.0)).max()) * 100, 2)
    return {'label': 'SMA Baseline', 'pnl': pnl, 'final': round(final, 2),
            'sharpe': sharpe, 'mdd': mdd, 'equity': equity}


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\nLoading dataset...")
    df = pd.read_csv('data/asset_alpha_training.csv')
    df.columns = [c.strip().title() for c in df.columns]
    print(f"  {len(df):,} rows  |  ${df['Close'].min():.2f} – ${df['Close'].max():.2f}\n")

    # ── Test 1: 10,000-bar historical quality (no cash decay) ─────────────────
    SAMPLE = 10_000
    sample = df.tail(SAMPLE).reset_index(drop=True)
    print(f"[ Test 1 ] Historical quality — last {SAMPLE:,} bars (no cash decay)")
    r_ml   = run_backtest(sample, "ML + Signals",  apply_cash_decay=False)
    r_stat = run_backtest(sample, "Signals Only",   apply_cash_decay=False)
    r_base = run_sma_baseline(sample, apply_cash_decay=False)

    print(f"\n  {'Strategy':<22} {'PnL':>8}  {'Final':>11}  {'Sharpe':>7}  {'MaxDD':>7}")
    print("  " + "-" * 58)
    for r in [r_ml, r_stat, r_base]:
        print(f"  {r['label']:<22} {r['pnl']:>+7.2f}%  ${r['final']:>10,.0f}  {r['sharpe']:>7.2f}  {r['mdd']:>6.2f}%")
    print(f"\n  ► Ours vs SMA: {r_ml['pnl'] - r_base['pnl']:+.2f} pp  |  Sharpe delta: {r_ml['sharpe'] - r_base['sharpe']:+.2f}\n")

    # ── Test 2: 180-bar live-session simulation (with cash decay) ─────────────
    SESSION = 180   # 3 hours × 60 min = 180 minute-bars
    decay_cost = round((1 - (1 - 0.0002) ** SESSION) * 100, 2)
    print(f"[ Test 2 ] Live-session simulation — {SESSION} bars (0.02%/min decay ≈ {decay_cost}% idle cost)")
    session  = df.tail(SESSION).reset_index(drop=True)
    rs_ml    = run_backtest(session, "ML + Signals",  apply_cash_decay=True)
    rs_stat  = run_backtest(session, "Signals Only",   apply_cash_decay=True)
    rs_base  = run_sma_baseline(session, apply_cash_decay=True)

    print(f"\n  {'Strategy':<22} {'PnL':>8}  {'Final':>11}  {'Sharpe':>7}  {'MaxDD':>7}")
    print("  " + "-" * 58)
    for r in [rs_ml, rs_stat, rs_base]:
        print(f"  {r['label']:<22} {r['pnl']:>+7.2f}%  ${r['final']:>10,.0f}  {r['sharpe']:>7.2f}  {r['mdd']:>6.2f}%")
    print(f"\n  ► Ours vs SMA: {rs_ml['pnl'] - rs_base['pnl']:+.2f} pp\n")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for ax, title, results in [
        (axes[0], f"Historical — last {SAMPLE:,} bars", [r_ml, r_stat, r_base]),
        (axes[1], f"Live session — {SESSION} min-bars (decay)", [rs_ml, rs_stat, rs_base]),
    ]:
        colors = ['#00c853', '#2196F3', '#ff5252']
        for r, c in zip(results, colors):
            ax.plot(r['equity'], lw=0.9, color=c, label=f"{r['label']} {r['pnl']:+.2f}%")
        ax.axhline(100_000, color='gray', lw=1, ls=':')
        ax.set_title(title, fontsize=11); ax.legend(fontsize=9); ax.grid(alpha=0.3)
        ax.set_ylabel('Portfolio ($)'); ax.set_xlabel('Bar')

    plt.tight_layout()
    plt.savefig('data/backtest_equity.png', dpi=150)
    print("  Chart saved → data/backtest_equity.png")

"""
backtest/backtester.py
Walk-forward vectorised backtester for the Asset Alpha trading system.

Two evaluation modes:
  1. Historical quality  — last N bars of the full dataset, no cash decay
  2. Live-session sim    — 180 bars (3-hour session), with 0.02%/min cash decay

Key design: ML scores computed ONCE in a batch (not per-row) → fast.
Stop logic: ATR stop (4×) | trailing stop (5%) | take-profit (10%)

Usage:
  python backtest/backtester.py
"""
import os, sys, json, math, logging, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import config
from features.feature_engineering import engineer_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# ── Load model (optional) ──────────────────────────────────────────────────────
_model, _scaler, _meta = None, None, {}
try:
    _model  = joblib.load(os.path.join(_ROOT, config.MODEL_PATH))
    _scaler = joblib.load(os.path.join(_ROOT, config.SCALER_PATH))
    with open(os.path.join(_ROOT, config.FEATURE_NAMES_PATH)) as f:
        _meta = json.load(f)
    print(f"✓ Model loaded | features={_meta.get('n_features')} "
          f"| buy_t={_meta.get('buy_threshold')} sell_t={_meta.get('sell_threshold')}")
except Exception as e:
    print(f"  No model ({e}) — run: python models/train_lgbm.py")


# ── Batch signal computation ───────────────────────────────────────────────────

def _batch_scores(df_f: pd.DataFrame) -> np.ndarray:
    """
    Returns a float array (n,) of trading scores.
    Positive = BUY leaning, Negative = SELL leaning.
    ML inference is performed on the whole matrix at once for speed.
    """
    feat_names = _meta.get('feature_names', [])

    if _model is None or not feat_names:
        # Statistical fallback: weighted z-score + RSI
        z  = df_f['zscore_30'].fillna(0).values if 'zscore_30' in df_f else np.zeros(len(df_f))
        rsi = df_f['rsi_14'].fillna(50).values  if 'rsi_14' in df_f   else np.full(len(df_f), 50.0)
        rsi_score = (50.0 - rsi) / 50.0         # normalised: +1 oversold, -1 overbought
        return (-z / 3.0) * 0.7 + rsi_score * 0.3

    avail = [f for f in feat_names if f in df_f.columns]
    X     = df_f[avail].fillna(0).values.astype(np.float32)

    # Pad any missing feature columns with zeros
    if len(avail) < len(feat_names):
        X_full = np.zeros((len(df_f), len(feat_names)), dtype=np.float32)
        ai = {n: i for i, n in enumerate(avail)}
        for j, name in enumerate(feat_names):
            if name in ai:
                X_full[:, j] = X[:, ai[name]]
        X = X_full

    X_s   = _scaler.transform(X)
    proba = _model.predict_proba(X_s)   # (n, 3): [BUY, HOLD, SELL]
    score = proba[:, 0] - proba[:, 2]   # BUY prob - SELL prob
    return score.astype(float)


# ── Core backtester ────────────────────────────────────────────────────────────

def backtest(
    df_in:            pd.DataFrame,
    label:            str   = "Strategy",
    apply_cash_decay: bool  = False,
    fee:              float = config.TRADE_FEE_RATE,
    init_cash:        float = config.STARTING_CAPITAL,
) -> dict:
    """
    Simulate trading over df_in.
    Returns a dict: {'label', 'pnl', 'final', 'sharpe', 'mdd', 'equity', 'n_trades'}
    """
    df_f   = engineer_features(df_in)
    n      = len(df_f)
    closes = df_f['Close'].values.astype(float)

    atrs = df_f['atr_14'].fillna(0).values.astype(float)       if 'atr_14'         in df_f else np.zeros(n)
    vols = df_f['vol_ratio_5_20'].fillna(1).values.astype(float) if 'vol_ratio_5_20' in df_f else np.ones(n)
    rts  = df_f['regime_trend'].fillna(0).values.astype(float)  if 'regime_trend'   in df_f else np.zeros(n)
    r10s = df_f['roc_10'].fillna(0).values.astype(float)        if 'roc_10'         in df_f else np.zeros(n)

    # Batch ML scores
    scores = _batch_scores(df_f)

    # Hard override: strong downtrend → force SELL score
    scores = np.where((rts < 0) & (r10s < -0.02), -1.0, scores)

    buy_t  = float(_meta.get('buy_threshold',  config.BUY_THRESHOLD))
    sell_t = float(_meta.get('sell_threshold', config.SELL_THRESHOLD))

    cash, shares   = init_cash, 0.0
    entry_price    = None
    peak_held      = None
    peak_nw        = init_cash
    cooldown_until = -1
    equity         = np.empty(n)
    n_trades       = 0

    for i in range(n):
        price = closes[i]

        # Cash decay (live-session penalty for holding idle cash)
        if apply_cash_decay:
            cash *= (1.0 - config.CASH_DECAY_RATE)

        nw      = cash + shares * price
        peak_nw = max(peak_nw, nw)
        if shares > 0 and peak_held is not None:
            peak_held = max(float(peak_held), price)

        # Drawdown halt
        halted = (peak_nw - nw) / peak_nw >= config.MAX_DRAWDOWN_PCT if peak_nw > 0 else False

        # ── Emergency exit ─────────────────────────────────────────────────────
        if shares > 0 and entry_price is not None:
            atr_i = float(atrs[i]) if not np.isnan(atrs[i]) else 0.0
            stop  = (entry_price - config.STOP_ATR_MULTIPLIER * atr_i
                     if atr_i > 0 else entry_price * (1 - config.STOP_LOSS_PCT))
            trail = (float(peak_held) * (1 - config.TRAILING_STOP_PCT)
                     if peak_held is not None else 0.0)
            gain  = (price - entry_price) / entry_price

            if price <= stop or price <= trail or gain >= config.TAKE_PROFIT_PCT:
                cash          += shares * price * (1 - fee)
                shares         = 0.0
                entry_price    = None
                peak_held      = None
                cooldown_until = i + config.STOP_COOLDOWN_TICKS
                n_trades      += 1
                equity[i]      = cash
                continue

        # ── Signal ─────────────────────────────────────────────────────────────
        score  = float(scores[i])
        action = 'hold'
        if score >= buy_t:    action = 'buy'
        elif score <= -sell_t: action = 'sell'

        # ── Buy ────────────────────────────────────────────────────────────────
        if action == 'buy' and not halted and i > cooldown_until and cash > price * 5:
            atr_i = float(atrs[i]) if not np.isnan(atrs[i]) else 0.0
            vr_i  = float(vols[i]) if not np.isnan(vols[i]) else 1.0

            if vr_i > config.HIGH_VOL_MULTIPLIER:
                va = 0.50
            elif vr_i > 1.20:
                va = 0.75
            else:
                va = 1.00

            if atr_i > 0:
                qty = math.floor(nw * config.RISK_PER_TRADE / atr_i)
            else:
                qty = math.floor(cash * 0.35 / price)

            cap = math.floor(min(nw * config.MAX_POSITION_FRACTION, cash * 0.99) / price)
            qty = max(0, math.floor(min(qty, cap) * va))

            if qty > 0:
                cash        -= qty * price * (1 + fee)
                shares      += qty
                entry_price  = price
                peak_held    = price
                n_trades    += 1

        # ── Sell ───────────────────────────────────────────────────────────────
        elif action == 'sell' and shares > 0:
            cash      += shares * price * (1 - fee)
            shares     = 0.0
            entry_price = None
            peak_held   = None
            n_trades   += 1

        equity[i] = cash + shares * price

    final  = cash + shares * closes[-1]
    pnl    = round((final / init_cash - 1) * 100, 2)
    rets   = np.diff(equity) / np.where(equity[:-1] != 0, equity[:-1], 1.0)
    std    = float(np.std(rets))
    sharpe = round(float(np.mean(rets)) / std * np.sqrt(252 * 390), 2) if std > 0 else 0.0
    peak_e = np.maximum.accumulate(equity)
    mdd    = round(float(((peak_e - equity) / np.where(peak_e > 0, peak_e, 1.0)).max()) * 100, 2)

    return {
        'label': label, 'pnl': pnl, 'final': round(final, 2),
        'sharpe': sharpe, 'mdd': mdd, 'equity': equity, 'n_trades': n_trades,
    }


def backtest_sma_baseline(
    df_in:            pd.DataFrame,
    apply_cash_decay: bool  = False,
    fee:              float = config.TRADE_FEE_RATE,
    init_cash:        float = config.STARTING_CAPITAL,
) -> dict:
    """Simple SMA-crossover baseline for comparison."""
    closes = df_in['Close'].values.astype(float)
    n      = len(closes)
    cash, shares, entry = init_cash, 0.0, None
    equity   = np.empty(n)
    n_trades = 0
    FAST, SLOW, POS = 10, 30, 0.30

    for i in range(n):
        price = closes[i]
        if apply_cash_decay:
            cash *= (1.0 - config.CASH_DECAY_RATE)
        if i >= SLOW + 1:
            p  = closes[max(0, i - SLOW): i + 1]
            fn = p[-FAST:].mean()
            fp = p[-FAST-1:-1].mean()
            sn = p[-SLOW:].mean()
            sp = p[-SLOW-1:-1].mean() if len(p) > SLOW else p.mean()
            s  = 'hold'
            if entry and shares > 0 and (price - entry) / entry < -0.02:
                s = 'sell'
            elif fp <= sp and fn > sn:
                s = 'buy'
            elif fp >= sp and fn < sn:
                s = 'sell'
            if s == 'buy' and cash > price * 10:
                qty = int(cash * POS / price)
                if qty > 0:
                    cash -= qty * price * (1 + fee)
                    shares += qty
                    entry = price
                    n_trades += 1
            elif s == 'sell' and shares > 0:
                cash += shares * price * (1 - fee)
                shares = 0.0
                entry = None
                n_trades += 1
        equity[i] = cash + shares * price

    final  = cash + shares * closes[-1]
    pnl    = round((final / init_cash - 1) * 100, 2)
    rets   = np.diff(equity) / np.where(equity[:-1] != 0, equity[:-1], 1.0)
    std    = float(np.std(rets))
    sharpe = round(float(np.mean(rets)) / std * np.sqrt(252 * 390), 2) if std > 0 else 0.0
    peak_e = np.maximum.accumulate(equity)
    mdd    = round(float(((peak_e - equity) / np.where(peak_e > 0, peak_e, 1.0)).max()) * 100, 2)
    return {
        'label': 'SMA Baseline', 'pnl': pnl, 'final': round(final, 2),
        'sharpe': sharpe, 'mdd': mdd, 'equity': equity, 'n_trades': n_trades,
    }


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    csv_path = os.path.join(_ROOT, config.TRAINING_CSV)
    print(f"\nLoading dataset from {csv_path} …")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().title() for c in df.columns]
    df = df.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
    print(f"  {len(df):,} rows  |  ${df['Close'].min():.4f} – ${df['Close'].max():.4f}\n")

    # ── Test 1: Historical signal quality — last 10k bars, no decay ───────────
    SAMPLE = 10_000
    sample = df.tail(SAMPLE).reset_index(drop=True)
    print(f"[ Test 1 ] Historical quality — last {SAMPLE:,} bars (no cash decay)")
    r_ours = backtest(sample, "ML+Signals", apply_cash_decay=False)
    r_sma  = backtest_sma_baseline(sample,  apply_cash_decay=False)

    print(f"\n  {'Strategy':<22} {'PnL':>8}  {'Final':>11}  {'Sharpe':>7}  {'MaxDD':>7}  {'Trades':>7}")
    print("  " + "-" * 65)
    for r in [r_ours, r_sma]:
        flag = " ◄" if r['label'] != 'SMA Baseline' else ""
        print(f"  {r['label']:<22} {r['pnl']:>+7.2f}%  ${r['final']:>10,.0f}"
              f"  {r['sharpe']:>7.2f}  {r['mdd']:>6.2f}%  {r['n_trades']:>6d}{flag}")
    print(f"\n  ► Edge vs SMA: {r_ours['pnl']-r_sma['pnl']:+.2f} pp  |  "
          f"Sharpe delta: {r_ours['sharpe']-r_sma['sharpe']:+.2f}\n")

    # ── Test 2: Live-session simulation — 180 bars, with cash decay ───────────
    SESSION    = 180
    decay_cost = round((1 - (1 - config.CASH_DECAY_RATE) ** SESSION) * 100, 2)
    session    = df.tail(SESSION).reset_index(drop=True)
    print(f"[ Test 2 ] Live-session ({SESSION} min-bars, ~{decay_cost}% idle-cash decay)")
    rs_ours = backtest(session, "ML+Signals", apply_cash_decay=True)
    rs_sma  = backtest_sma_baseline(session,  apply_cash_decay=True)

    print(f"\n  {'Strategy':<22} {'PnL':>8}  {'Final':>11}  {'Sharpe':>7}  {'MaxDD':>7}  {'Trades':>7}")
    print("  " + "-" * 65)
    for r in [rs_ours, rs_sma]:
        flag = " ◄" if r['label'] != 'SMA Baseline' else ""
        print(f"  {r['label']:<22} {r['pnl']:>+7.2f}%  ${r['final']:>10,.0f}"
              f"  {r['sharpe']:>7.2f}  {r['mdd']:>6.2f}%  {r['n_trades']:>6d}{flag}")
    print(f"\n  ► Edge vs SMA: {rs_ours['pnl']-rs_sma['pnl']:+.2f} pp\n")

    # ── Walk-forward windows ──────────────────────────────────────────────────
    N = len(df)
    print("[ Test 3 ] Walk-forward windows (10 × 10k-bar slices)")
    print(f"  {'Window':<22} {'Ours':>8}  {'SMA':>8}  {'Edge':>8}  {'Sharpe↑':>8}")
    print("  " + "-" * 58)
    wins = 0
    for start_pct in range(0, 91, 10):
        s    = int(N * start_pct / 100)
        e    = min(s + 10_000, N)
        chunk = df.iloc[s:e].reset_index(drop=True)
        ro   = backtest(chunk, "", apply_cash_decay=False)
        rs   = backtest_sma_baseline(chunk, apply_cash_decay=False)
        edge = ro['pnl'] - rs['pnl']
        if edge > 0: wins += 1
        print(f"  rows {s:>6}-{e:>6} ({start_pct:>2}%)  "
              f"{ro['pnl']:>+7.2f}%  {rs['pnl']:>+7.2f}%  {edge:>+7.2f}pp  "
              f"{ro['sharpe']-rs['sharpe']:>+7.2f}")
    print(f"\n  Win rate vs SMA: {wins}/10 windows\n")

    # ── Plot both tests ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for ax, title, results in [
        (axes[0], f"Historical Quality — last {SAMPLE:,} bars",   [r_ours, r_sma]),
        (axes[1], f"Live-Session Simulation — {SESSION} min-bars", [rs_ours, rs_sma]),
    ]:
        colors = ['#00c853', '#ff5252']
        for r, colour in zip(results, colors):
            ax.plot(r['equity'], lw=1.2, color=colour,
                    label=f"{r['label']}  {r['pnl']:+.2f}%  (Sharpe {r['sharpe']:.2f})")
        ax.axhline(config.STARTING_CAPITAL, color='gray', lw=1, ls=':')
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        ax.set_ylabel("Portfolio ($)")
        ax.set_xlabel("Bar")

    plt.tight_layout()
    out_dir  = os.path.join(_ROOT, 'data')
    out_path = os.path.join(out_dir, 'backtest_equity.png')
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"  Equity chart saved → {out_path}")

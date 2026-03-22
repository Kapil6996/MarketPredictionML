"""Multi-window backtest comparison: ours vs SMA baseline across the whole dataset."""
import pandas as pd, numpy as np, math, warnings, json, joblib
warnings.filterwarnings('ignore')
from features import compute_features
import config

try:
    _model = joblib.load(config.MODEL_PATH)
    _scaler = joblib.load(config.SCALER_PATH)
    with open(config.FEATURE_NAMES_PATH) as f:
        _fn = json.load(f)
    USE_ML = True
except:
    USE_ML = False; _fn = []

FEAT_COLS = [
    'zscore_20','zscore_30','zscore_60','bb_pct','bb_width_norm','rsi_14','price_vs_vwap',
    'roc_5','roc_10','roc_20','macd_hist','macd_line',
    'price_vs_sma20','price_vs_sma50','sma5_vs_sma20','sma20_vs_sma50',
    'atr_pct','rolling_vol_5','rolling_vol_20','vol_ratio_5_20',
    'vol_ratio_10','vol_ratio_20','obv_slope','vol_price_div',
    'candle_body_pct','upper_wick_pct','lower_wick_pct','bullish_candle','gap_pct',
    'regime_trend','regime_chop',
]

def vote(row):
    votes, weights = [], []
    rt, rc = float(row.get('regime_trend', 0)), float(row.get('regime_chop', 0))
    if rt == 0 or rc:
        z30, z60 = row.get('zscore_30', 0), row.get('zscore_60', 0)
        rsi = row.get('rsi_14', 50)
        bb = row.get('bb_pct', 0.5)
        if z30 < -1.8 and z60 < -1.5: votes.append(1); weights.append(2.5)
        elif z30 > 1.8 and z60 > 1.5: votes.append(-1); weights.append(2.5)
        elif z30 < -1.3: votes.append(1); weights.append(1.2)
        elif z30 > 1.3: votes.append(-1); weights.append(1.2)
        if rsi < 28: votes.append(1); weights.append(1.8)
        elif rsi < 35: votes.append(1); weights.append(1.0)
        elif rsi > 72: votes.append(-1); weights.append(1.8)
        elif rsi > 65: votes.append(-1); weights.append(1.0)
        if bb < 0.05: votes.append(1); weights.append(1.2)
        elif bb > 0.95: votes.append(-1); weights.append(1.2)
    if abs(rt) > 0:
        r10 = row.get('roc_10', 0)
        mh = row.get('macd_hist', 0)
        sc = row.get('sma5_vs_sma20', 0)
        st = row.get('sma20_vs_sma50', 0)
        if rt > 0:
            if r10 > 0.008 and mh > 0: votes.append(1); weights.append(1.5)
            if sc > 0.003 and st > 0: votes.append(1); weights.append(1.0)
        else:
            if r10 < -0.008: votes.append(-1); weights.append(2.0)
            if mh < 0 and sc < -0.003: votes.append(-1); weights.append(1.5)
    vr = row.get('vol_ratio_10', 1)
    obv = row.get('obv_slope', 0)
    r5 = row.get('roc_5', 0)
    if vr > 1.8:
        if r5 >= 0 or obv > 0: votes.append(1); weights.append(1.5)
        else: votes.append(-1); weights.append(1.0)
    if obv > 0: votes.append(1); weights.append(0.5)
    elif obv < 0: votes.append(-1); weights.append(0.5)
    if not votes: return 0.0
    return sum(v * w for v, w in zip(votes, weights)) / sum(weights)

def bt(df_in, fee=0.001, cash=100000):
    df_f = compute_features(df_in)
    n = len(df_f)
    closes = df_f['Close'].values.astype(float)
    atrs = df_f['atr_14'].values.astype(float)
    vols = df_f['vol_ratio_5_20'].values.astype(float)
    avail = [c for c in FEAT_COLS if c in df_f.columns]
    fm = df_f[avail].values.astype(float)
    ci = {c: i for i, c in enumerate(avail)}
    shares, ep, ph = 0, None, None
    for i in range(n):
        p = closes[i]
        nw = cash + shares * p
        if shares > 0 and ph: ph = max(ph, p)
        if shares > 0 and ep:
            a = atrs[i] if not np.isnan(atrs[i]) else 0
            stop = ep - 2.5 * a if a > 0 else ep * 0.96
            trail = ph * 0.97 if ph else 0
            if p <= stop or p <= trail or (p - ep) / ep >= 0.08:
                cash += shares * p * (1 - fee); shares = 0; ep = None; ph = None; continue
        rn = fm[i]
        if np.isnan(rn).any(): continue
        rd = {c: float(rn[ci[c]]) for c in avail}
        sc = vote(rd)
        if USE_ML and _fn:
            try:
                fv = np.array([rd.get(f, 0) for f in _fn], dtype=np.float32).reshape(1, -1)
                fs = _scaler.transform(fv)
                pr = _model.predict_proba(fs)[0]
                ml = float(pr[0]) - float(pr[2])
                sc = 0.4 * sc + 0.6 * ml
            except: pass
        act = 'hold'
        if abs(sc) >= 0.003: act = 'buy' if sc > 0 else 'sell'
        if act == 'buy' and cash > p * 5:
            a = atrs[i] if not np.isnan(atrs[i]) else 0
            vr = vols[i] if not np.isnan(vols[i]) else 1
            va = 0.5 if vr > 1.5 else (0.75 if vr > 1.2 else 1.0)
            qty = math.floor(nw * 0.01 / a) if a > 0 else math.floor(cash * 0.35 / p)
            cap = math.floor(min(nw * 0.6, cash * 0.99) / p)
            qty = max(0, math.floor(min(qty, cap) * va))
            if qty > 0: cash -= qty * p * (1 + fee); shares += qty; ep = p; ph = p
        elif act == 'sell' and shares > 0:
            cash += shares * p * (1 - fee); shares = 0; ep = None; ph = None
    final = cash + shares * closes[-1]
    return round((final / 100000 - 1) * 100, 2)

def bt_sma(df_in, fee=0.001, cash=100000):
    c = df_in['Close'].values.astype(float)
    shares, entry = 0, None
    for i in range(len(c)):
        p = c[i]
        if i >= 31:
            sl = c[max(0, i - 30):i + 1]
            fn = sl[-10:].mean(); fp = sl[-11:-1].mean()
            sn = sl[-30:].mean()
            sp = sl[-31:-1].mean() if len(sl) > 30 else sl.mean()
            s = 'hold'
            if entry and shares > 0 and (p - entry) / entry < -0.02: s = 'sell'
            elif fp <= sp and fn > sn: s = 'buy'
            elif fp >= sp and fn < sn: s = 'sell'
            if s == 'buy' and cash > p * 10:
                q = int(cash * 0.30 / p)
                if q > 0: cash -= q * p * (1 + fee); shares += q; entry = p
            elif s == 'sell' and shares > 0:
                cash += shares * p * (1 - fee); shares = 0; entry = None
    final = cash + shares * c[-1]
    return round((final / 100000 - 1) * 100, 2)

df = pd.read_csv('data/asset_alpha_training.csv')
df.columns = [c.strip().title() for c in df.columns]
N = len(df)
print(f"Dataset: {N:,} rows | price ${df.Close.min():.2f}-${df.Close.max():.2f}")
print()
header = "  Window                    Ours      SMA     Edge"
print(header)
print("  " + "-" * 48)
wins = 0
ours_total, sma_total = 0, 0
for start_pct in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]:
    s = int(N * start_pct / 100)
    e = min(s + 10000, N)
    chunk = df.iloc[s:e].reset_index(drop=True)
    ours = bt(chunk)
    sma = bt_sma(chunk)
    edge = ours - sma
    if edge > 0: wins += 1
    ours_total += ours
    sma_total += sma
    print(f"  rows {s:>6}-{e:>6} ({start_pct:>2}%)  {ours:>+7.2f}% {sma:>+7.2f}% {edge:>+7.2f}pp")

print()
print(f"  Win rate vs SMA: {wins}/10 windows")
print(f"  Avg PnL ours: {ours_total/10:+.2f}%  SMA: {sma_total/10:+.2f}%  Avg edge: {(ours_total-sma_total)/10:+.2f}pp")

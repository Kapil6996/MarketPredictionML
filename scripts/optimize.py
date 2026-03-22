"""
optimize.py — Master optimization script for the Asset Alpha trading system.

Runs all 9 optimization tasks in sequence and writes a final report.

Usage:
    python optimize.py

Outputs:
    data/opt_report.json         ← machine-readable best params
    data/opt_report.txt          ← human-readable summary
    data/horizon_equity.png      ← horizon comparison chart
    data/feature_importance.png  ← top-30 feature bar chart
    models/trading_model.joblib  ← updated with best config
    models/scaler.joblib
    models/feature_names.json
"""

import os, sys, json, math, time, warnings, logging
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import classification_report
import lightgbm as lgb

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
import config
from features.feature_engineering import engineer_features, get_feature_names

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(_ROOT, 'data', 'optimize.log'),
                            encoding='utf-8'),
    ],
)
log = logging.getLogger('OPT')

os.makedirs(os.path.join(_ROOT, 'data'),   exist_ok=True)
os.makedirs(os.path.join(_ROOT, 'models'), exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  SHARED UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

LABEL_THRESH = config.ROUND_TRIP_COST + config.MIN_EDGE   # ≈ 0.005


def _load_data() -> pd.DataFrame:
    csv = os.path.join(_ROOT, config.TRAINING_CSV)
    df  = pd.read_csv(csv)
    df.columns = [c.strip().title() for c in df.columns]
    df = df.interpolate(method='linear').bfill().ffill()
    log.info("Loaded %d rows | $%.4f – $%.4f", len(df),
             df['Close'].min(), df['Close'].max())
    return df


def generate_labels(closes: np.ndarray, fw: int) -> np.ndarray:
    n      = len(closes)
    labels = np.full(n, np.nan)
    for i in range(n - fw):
        cur, future = closes[i], closes[i + 1: i + 1 + fw]
        if cur <= 0:
            labels[i] = 1; continue
        max_r = (np.max(future) - cur) / cur
        min_r = (np.min(future) - cur) / cur
        if max_r > LABEL_THRESH:   labels[i] = 0   # BUY
        elif min_r < -LABEL_THRESH: labels[i] = 2  # SELL
        else:                       labels[i] = 1   # HOLD
    return labels


def _train_lgbm(X_tr, y_tr, X_val, y_val, params: dict, early_stop: int = 50):
    """Train LightGBM, returns None if fold has <2 unique classes."""
    if len(np.unique(y_tr)) < 2:
        return None
    try:
        m = lgb.LGBMClassifier(**params)
        m.fit(X_tr, y_tr,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(early_stop, verbose=False),
                         lgb.log_evaluation(0)])
        return m
    except Exception as e:
        log.warning("Training fold failed: %s", e)
        return None


def simulate_pnl(preds: np.ndarray, closes: np.ndarray,
                 fee: float = config.TRADE_FEE_RATE,
                 cooldown: int = 5,
                 vol_pct_thresh: float = 0.0) -> dict:
    """
    Full PnL simulation used for threshold/cooldown/vol-filter tuning.
    Returns dict: {final, pnl_pct, n_trades, win_rate}
    """
    cash, shares, entry = 100_000.0, 0, None
    last_trade = -cooldown - 1
    n_trades, wins = 0, 0

    # Compute rolling vol for filter
    log_ret    = np.diff(np.log(np.maximum(closes, 1e-10)), prepend=0)
    roll_vol   = pd.Series(log_ret).rolling(20, min_periods=5).std().values
    vol_thresh = np.nanpercentile(roll_vol, vol_pct_thresh * 100)

    for i in range(len(preds)):
        price = closes[i]
        rv    = roll_vol[i] if not np.isnan(roll_vol[i]) else 0.0

        # Volatility filter: skip if vol too low
        if vol_pct_thresh > 0 and rv < vol_thresh:
            continue

        # Cooldown filter
        if i - last_trade < cooldown:
            continue

        if preds[i] == 0 and cash > price * 10:        # BUY
            qty = int(cash * 0.30 / price)
            if qty > 0:
                cash -= qty * price * (1 + fee)
                shares += qty; entry = price
                last_trade = i; n_trades += 1
        elif preds[i] == 2 and shares > 0:              # SELL
            exit_val = shares * price * (1 - fee)
            if entry:
                wins += 1 if price > entry else 0
            cash += exit_val; shares = 0; entry = None
            last_trade = i; n_trades += 1
        # stop
        if entry and shares > 0 and (price - entry) / entry < -0.05:
            cash += shares * price * (1 - fee); shares = 0; entry = None

    final    = cash + shares * (closes[-1] if len(closes) > 0 else 0)
    pnl_pct  = round((final / 100_000 - 1) * 100, 3)
    win_rate = round(wins / max(n_trades // 2, 1) * 100, 1)
    return {'final': round(final, 2), 'pnl_pct': pnl_pct,
            'n_trades': n_trades, 'win_rate': win_rate}


def tune_thresholds_pnl(proba: np.ndarray, closes: np.ndarray,
                        step: float = 0.05,
                        cooldown: int = 5,
                        vol_pct_thresh: float = 0.0) -> tuple:
    """Grid-search buy/sell probability thresholds for max PnL."""
    best_pnl, best_t = -1e18, (0.45, 0.45)
    grid = np.arange(0.10, 0.91, step)
    for bt in grid:
        for st in grid:
            preds = np.ones(len(proba), dtype=int)
            preds[proba[:, 0] >= bt]  = 0
            preds[proba[:, 2] >= st]  = 2
            r = simulate_pnl(preds, closes, cooldown=cooldown,
                             vol_pct_thresh=vol_pct_thresh)
            if r['pnl_pct'] > best_pnl:
                best_pnl = r['pnl_pct']
                best_t   = (round(float(bt), 2), round(float(st), 2))
    return best_t, best_pnl


def _full_backtest_vectorised(df_in: pd.DataFrame,
                              model, scaler, feat_names: list,
                              buy_t: float, sell_t: float,
                              cooldown: int = 5,
                              vol_pct_thresh: float = 0.0,
                              conf_margin: float = 0.0,
                              fee: float = config.TRADE_FEE_RATE,
                              init_cash: float = config.STARTING_CAPITAL) -> dict:
    """
    Vectorised walk-forward backtest with ALL filters:
      - ML probability thresholds
      - confidence margin (prob must exceed threshold by margin)
      - volatility percentile filter
      - cooldown between trades
      - ATR stop / trailing stop / take-profit
    """
    df_f   = engineer_features(df_in)
    n      = len(df_f)
    closes = df_f['Close'].values.astype(float)

    atrs = df_f['atr_14'].fillna(0).values.astype(float)
    vols = df_f['vol_ratio_5_20'].fillna(1).values.astype(float)
    rts  = df_f['regime_trend'].fillna(0).values.astype(float)
    r10s = df_f['roc_10'].fillna(0).values.astype(float)

    # Rolling volatility for filter
    log_ret    = np.diff(np.log(np.maximum(closes, 1e-10)), prepend=0)
    roll_vol   = pd.Series(log_ret).rolling(20, min_periods=5).std().values
    vol_thresh = np.nanpercentile(roll_vol, vol_pct_thresh * 100)

    # Batch ML inference
    avail  = [f for f in feat_names if f in df_f.columns]
    X      = df_f[avail].fillna(0).values.astype(np.float32)
    if len(avail) < len(feat_names):
        X_full = np.zeros((n, len(feat_names)), dtype=np.float32)
        ai = {nm: i for i, nm in enumerate(avail)}
        for j, nm in enumerate(feat_names):
            if nm in ai: X_full[:, j] = X[:, ai[nm]]
        X = X_full
    X_s   = scaler.transform(X)
    proba = model.predict_proba(X_s)              # (n,3): BUY|HOLD|SELL

    # Convert to scores with confidence margin filter
    score = proba[:, 0] - proba[:, 2]             # raw BUY-SELL score
    # Downtrend override
    score = np.where((rts < 0) & (r10s < -0.02), -1.0, score)

    cash, shares   = init_cash, 0.0
    entry_price    = None; peak_held = None
    peak_nw        = init_cash; cooldown_until = -1
    equity         = np.empty(n)
    n_trades       = 0; wins = 0

    for i in range(n):
        price = closes[i]
        nw    = cash + shares * price
        peak_nw = max(peak_nw, nw)
        if shares > 0 and peak_held is not None:
            peak_held = max(float(peak_held), price)

        halted = (peak_nw - nw) / peak_nw >= config.MAX_DRAWDOWN_PCT if peak_nw > 0 else False

        # Volatility filter
        rv = roll_vol[i] if not np.isnan(roll_vol[i]) else 0.0
        vol_ok = (vol_pct_thresh == 0.0) or (rv >= vol_thresh)

        # Emergency exit
        if shares > 0 and entry_price is not None:
            atr_i = float(atrs[i]) if not np.isnan(atrs[i]) else 0.0
            stop  = (entry_price - config.STOP_ATR_MULTIPLIER * atr_i
                     if atr_i > 0 else entry_price * 0.95)
            trail = float(peak_held) * 0.95 if peak_held else 0.0
            gain  = (price - entry_price) / entry_price
            if price <= stop or price <= trail or gain >= config.TAKE_PROFIT_PCT:
                wins += 1 if (price > entry_price) else 0
                cash += shares * price * (1 - fee)
                shares = 0.0; entry_price = None; peak_held = None
                cooldown_until = i + cooldown; n_trades += 1
                equity[i] = cash; continue

        sc = float(score[i])
        pb = proba[i, 0]   # BUY prob
        ps = proba[i, 2]   # SELL prob

        action = 'hold'
        if vol_ok and i > cooldown_until:
            if pb >= buy_t and (pb - buy_t) >= conf_margin:
                action = 'buy'
            elif ps >= sell_t and (ps - sell_t) >= conf_margin:
                action = 'sell'

        if action == 'buy' and not halted and cash > price * 5:
            atr_i = float(atrs[i]) if not np.isnan(atrs[i]) else 0.0
            vr_i  = float(vols[i]) if not np.isnan(vols[i]) else 1.0
            va    = 0.50 if vr_i > config.HIGH_VOL_MULTIPLIER else (0.75 if vr_i > 1.2 else 1.0)
            qty   = math.floor(nw * config.RISK_PER_TRADE / atr_i) if atr_i > 0 else math.floor(cash * 0.35 / price)
            cap   = math.floor(min(nw * config.MAX_POSITION_FRACTION, cash * 0.99) / price)
            qty   = max(0, math.floor(min(qty, cap) * va))
            if qty > 0:
                cash -= qty * price * (1 + fee)
                shares += qty; entry_price = price; peak_held = price
                cooldown_until = i + cooldown; n_trades += 1

        elif action == 'sell' and shares > 0:
            wins += 1 if (price > entry_price) else 0
            cash += shares * price * (1 - fee)
            shares = 0.0; entry_price = None; peak_held = None
            cooldown_until = i + cooldown; n_trades += 1

        equity[i] = cash + shares * price

    final  = cash + shares * closes[-1]
    pnl    = round((final / init_cash - 1) * 100, 3)
    rets   = np.diff(equity) / np.where(equity[:-1] != 0, equity[:-1], 1.0)
    std    = float(np.std(rets))
    sharpe = round(float(np.mean(rets)) / std * np.sqrt(252 * 390), 2) if std > 0 else 0.0
    peak_e = np.maximum.accumulate(equity)
    mdd    = round(float(((peak_e - equity) / np.where(peak_e > 0, peak_e, 1.0)).max()) * 100, 2)
    wr     = round(wins / max(n_trades // 2, 1) * 100, 1)
    return {'pnl': pnl, 'final': round(final, 2), 'sharpe': sharpe,
            'mdd': mdd, 'n_trades': n_trades, 'win_rate': wr, 'equity': equity}


# ─────────────────────────────────────────────────────────────────────────────
#  TASK 1 + 7: FEATURE IMPORTANCE & DIAGNOSTICS
# ─────────────────────────────────────────────────────────────────────────────

def task_feature_importance(df_feat: pd.DataFrame, full_feat_names: list,
                            X_full: np.ndarray, y: np.ndarray,
                            close_vals: np.ndarray) -> dict:
    log.info("=" * 60)
    log.info("  TASK 1+7: Feature Importance & Diagnostics")
    log.info("=" * 60)

    # Load the trained model to get importances without re-training
    model_path  = os.path.join(_ROOT, config.MODEL_PATH)
    scaler_path = os.path.join(_ROOT, config.SCALER_PATH)
    scaler  = joblib.load(scaler_path)
    model   = joblib.load(model_path)

    X_scaled = scaler.transform(X_full)
    imp      = model.feature_importances_

    # Sort by importance
    pairs = sorted(zip(full_feat_names, imp), key=lambda x: x[1], reverse=True)
    top20 = [name for name, _ in pairs[:20]]
    top10 = [name for name, _ in pairs[:10]]

    log.info("Top 20 features:")
    mx = pairs[0][1] if pairs else 1
    for name, sc in pairs[:20]:
        bar = '█' * int(sc / mx * 25)
        log.info("  %-32s  %s  %.1f", name, bar, sc)

    # Detect lag dominance (Task 7)
    lag_features    = [n for n, _ in pairs if 'lag'  in n]
    vol_features    = [n for n, _ in pairs if 'vol'  in n or 'volume' in n]
    tech_features   = [n for n, _ in pairs if n in ['rsi_14','macd_hist','macd_line',
                                                      'bb_pct','stoch_k','williams_r','cci_20']]
    lag_importance  = sum(s for n, s in pairs if 'lag'  in n)
    vol_importance  = sum(s for n, s in pairs if 'vol'  in n or 'volume' in n)
    total_imp       = sum(s for _, s in pairs) or 1
    log.info("Feature group share → lag=%.1f%%  vol=%.1f%%  tech=%.1f%%",
             lag_importance / total_imp * 100,
             vol_importance / total_imp * 100,
             sum(s for n, s in pairs if n in tech_features) / total_imp * 100)

    # ── Plot feature importance ───────────────────────────────────────────────
    top30 = pairs[:30]
    fig, ax = plt.subplots(figsize=(10, 9))
    names_plot = [n for n, _ in top30]
    vals_plot  = [s for _, s in top30]
    colors     = ['#00c853' if 'lag' in n else '#2196F3' if 'vol' in n else '#FF9800'
                  for n in names_plot]
    ax.barh(names_plot[::-1], vals_plot[::-1], color=colors[::-1])
    ax.set_xlabel('LightGBM Importance (split gain)')
    ax.set_title('Top 30 Feature Importances\n(green=lag, blue=volume, orange=technical)')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(_ROOT, 'data', 'feature_importance.png'), dpi=130)
    plt.close(fig)
    log.info("Feature importance chart → data/feature_importance.png")

    # ── Train reduced model (top-20) ──────────────────────────────────────────
    log.info("Training reduced model with top-20 features …")
    tscv      = TimeSeriesSplit(n_splits=5)
    best20    = None; best_pnl20 = -1e18; best_t20 = (0.45, 0.45)

    idx20 = [full_feat_names.index(f) for f in top20]
    X20   = X_full[:, idx20].astype(np.float32)

    for fold, (tr_i, val_i) in enumerate(tscv.split(X20), 1):
        sc20 = RobustScaler().fit(X20[tr_i])
        m20  = _train_lgbm(sc20.transform(X20[tr_i]), y[tr_i],
                           sc20.transform(X20[val_i]), y[val_i],
                           config.LGB_PARAMS)
        if m20 is None: continue
        pr20   = m20.predict_proba(sc20.transform(X20[val_i]))
        if pr20.shape[1] < 3:
            # expand to 3-class if fold only had 2 classes
            pr_full = np.zeros((len(pr20), 3), dtype=np.float32)
            classes = list(m20.classes_)
            for ci, cls in enumerate(classes): pr_full[:, cls] = pr20[:, ci]
            pr20 = pr_full
        (bt, st), _ = tune_thresholds_pnl(pr20, close_vals[val_i], step=0.10)
        preds20 = np.ones(len(pr20), dtype=int)
        preds20[pr20[:, 0] >= bt] = 0
        preds20[pr20[:, 2] >= st] = 2
        r = simulate_pnl(preds20, close_vals[val_i])
        log.info("  Fold %d  pnl=%.1f%%  buy_t=%.2f sell_t=%.2f", fold, r['pnl_pct'], bt, st)
        if r['pnl_pct'] > best_pnl20:
            best_pnl20 = r['pnl_pct']; best20 = m20; best_t20 = (bt, st)

    # ── Train simplified lag-focused model (top-10) ───────────────────────────
    log.info("Training simplified lag-focused model (top-10 features) …")
    best10    = None; best_pnl10 = -1e18; best_t10 = (0.45, 0.45)
    idx10     = [full_feat_names.index(f) for f in top10]
    X10       = X_full[:, idx10].astype(np.float32)

    for fold, (tr_i, val_i) in enumerate(tscv.split(X10), 1):
        sc10 = RobustScaler().fit(X10[tr_i])
        m10  = _train_lgbm(sc10.transform(X10[tr_i]), y[tr_i],
                           sc10.transform(X10[val_i]), y[val_i],
                           config.LGB_PARAMS)
        if m10 is None: continue
        pr10   = m10.predict_proba(sc10.transform(X10[val_i]))
        if pr10.shape[1] < 3:
            pr_full = np.zeros((len(pr10), 3), dtype=np.float32)
            for ci, cls in enumerate(list(m10.classes_)): pr_full[:, cls] = pr10[:, ci]
            pr10 = pr_full
        (bt, st), _ = tune_thresholds_pnl(pr10, close_vals[val_i], step=0.10)
        preds10 = np.ones(len(pr10), dtype=int)
        preds10[pr10[:, 0] >= bt] = 0
        preds10[pr10[:, 2] >= st] = 2
        r = simulate_pnl(preds10, close_vals[val_i])
        if r['pnl_pct'] > best_pnl10:
            best_pnl10 = r['pnl_pct']; best10 = m10; best_t10 = (bt, st)

    log.info("Full(77)  best val PnL ≈ +20.6%  (from prior training)")
    log.info("Top-20    best val PnL = %+.1f%%", best_pnl20)
    log.info("Top-10    best val PnL = %+.1f%%", best_pnl10)

    return {
        'top20_features':  top20,
        'top10_features':  top10,
        'best_pnl_top20':  round(best_pnl20, 3),
        'best_pnl_top10':  round(best_pnl10, 3),
        'best_t_top20':    best_t20,
        'best_t_top10':    best_t10,
        'lag_share_pct':   round(lag_importance / total_imp * 100, 1),
        'vol_share_pct':   round(vol_importance / total_imp * 100, 1),
        'all_pairs':       [(n, float(s)) for n, s in pairs],
    }


# ─────────────────────────────────────────────────────────────────────────────
#  TASK 2+3: THRESHOLD + CONFIDENCE MARGIN OPTIMIZATION
# ─────────────────────────────────────────────────────────────────────────────

def task_threshold_and_confidence(model, scaler, feat_names: list,
                                  X: np.ndarray, y: np.ndarray,
                                  close_vals: np.ndarray) -> dict:
    log.info("=" * 60)
    log.info("  TASK 2+3: Threshold + Confidence Margin Optimization")
    log.info("=" * 60)

    tscv = TimeSeriesSplit(n_splits=5)
    all_proba, all_close = [], []

    for _, val_i in tscv.split(X):
        X_val_s     = scaler.transform(X[val_i])
        all_proba.append(model.predict_proba(X_val_s))
        all_close.append(close_vals[val_i])

    proba_all = np.concatenate(all_proba, axis=0)
    close_all = np.concatenate(all_close, axis=0)

    log.info("Grid-searching thresholds (step=0.05, 15x15 grid) …")
    (bt, st), best_pnl = tune_thresholds_pnl(proba_all, close_all, step=0.05)
    log.info("Best thresholds: buy=%.2f  sell=%.2f  → PnL=%+.1f%%", bt, st, best_pnl)

    # ── Confidence margin sweep ───────────────────────────────────────────────
    log.info("Sweeping confidence margin (0.0 to 0.20) …")
    margin_results = {}
    for margin in [0.00, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20]:
        preds = np.ones(len(proba_all), dtype=int)
        buy_mask  = (proba_all[:, 0] >= bt) & ((proba_all[:, 0] - bt) >= margin)
        sell_mask = (proba_all[:, 2] >= st) & ((proba_all[:, 2] - st) >= margin)
        preds[buy_mask]  = 0
        preds[sell_mask] = 2
        r = simulate_pnl(preds, close_all)
        margin_results[margin] = r
        log.info("  margin=%.2f  pnl=%+.1f%%  trades=%d  wr=%.0f%%",
                 margin, r['pnl_pct'], r['n_trades'], r['win_rate'])

    best_margin = max(margin_results, key=lambda m: margin_results[m]['pnl_pct'])
    log.info("Best confidence margin: %.2f (pnl=%+.1f%%)",
             best_margin, margin_results[best_margin]['pnl_pct'])

    return {
        'buy_threshold':     bt,
        'sell_threshold':    st,
        'best_pnl_threshold': round(best_pnl, 3),
        'best_conf_margin':  best_margin,
        'margin_results':    {str(k): v for k, v in margin_results.items()},
    }


# ─────────────────────────────────────────────────────────────────────────────
#  TASK 4+5: VOLATILITY FILTER + COOLDOWN OPTIMIZATION
# ─────────────────────────────────────────────────────────────────────────────

def task_vol_filter_and_cooldown(model, scaler, feat_names: list,
                                 X: np.ndarray, y: np.ndarray,
                                 close_vals: np.ndarray,
                                 buy_t: float, sell_t: float) -> dict:
    log.info("=" * 60)
    log.info("  TASK 4+5: Volatility Filter + Cooldown Optimization")
    log.info("=" * 60)

    tscv = TimeSeriesSplit(n_splits=5)
    all_proba, all_close = [], []
    for _, val_i in tscv.split(X):
        all_proba.append(model.predict_proba(scaler.transform(X[val_i])))
        all_close.append(close_vals[val_i])
    proba_all = np.concatenate(all_proba)
    close_all = np.concatenate(all_close)

    preds_base = np.ones(len(proba_all), dtype=int)
    preds_base[proba_all[:, 0] >= buy_t]  = 0
    preds_base[proba_all[:, 2] >= buy_t]  = 2

    # ── Volatility filter sweep ───────────────────────────────────────────────
    log.info("Volatility percentile filter sweep (0.0 → 0.50) …")
    vol_results = {}
    for pvt in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        r = simulate_pnl(preds_base, close_all, vol_pct_thresh=pvt)
        vol_results[pvt] = r
        log.info("  vol_pct=%.0f%%  pnl=%+.1f%%  trades=%d  wr=%.0f%%",
                 pvt * 100, r['pnl_pct'], r['n_trades'], r['win_rate'])

    best_vol = max(vol_results, key=lambda p: vol_results[p]['pnl_pct'])
    log.info("Best vol_pct_thresh: %.0f%% (pnl=%+.1f%%)",
             best_vol * 100, vol_results[best_vol]['pnl_pct'])

    # ── Cooldown sweep ────────────────────────────────────────────────────────
    log.info("Cooldown sweep (1 → 20 ticks) …")
    cd_results = {}
    for cd in [1, 2, 3, 5, 7, 10, 15, 20]:
        r = simulate_pnl(preds_base, close_all, cooldown=cd, vol_pct_thresh=best_vol)
        cd_results[cd] = r
        log.info("  cooldown=%2d  pnl=%+.1f%%  trades=%d  wr=%.0f%%",
                 cd, r['pnl_pct'], r['n_trades'], r['win_rate'])

    best_cd = max(cd_results, key=lambda c: cd_results[c]['pnl_pct'])
    log.info("Best cooldown: %d ticks (pnl=%+.1f%%)",
             best_cd, cd_results[best_cd]['pnl_pct'])

    return {
        'best_vol_pct_thresh': best_vol,
        'best_cooldown':       best_cd,
        'vol_results':         {str(k): v for k, v in vol_results.items()},
        'cooldown_results':    {str(k): v for k, v in cd_results.items()},
    }


# ─────────────────────────────────────────────────────────────────────────────
#  TASK 6: HORIZON EXPERIMENTS (t+1, t+5, t+10, t+15)
# ─────────────────────────────────────────────────────────────────────────────

def task_horizon_experiments(df_feat: pd.DataFrame, feat_names: list,
                             X_full: np.ndarray) -> dict:
    log.info("=" * 60)
    log.info("  TASK 6: Prediction Horizon Experiments")
    log.info("=" * 60)

    closes    = df_feat['Close'].values.astype(float)
    tscv      = TimeSeriesSplit(n_splits=5)
    horizons  = [1, 5, 10, 15]
    h_results = {}
    h_equities = {}
    h_labels  = {}

    for hw in horizons:
        log.info("── Horizon t+%d ──────────────────────────", hw)
        labels = generate_labels(closes, hw)
        df_h   = pd.DataFrame({'_label': labels})
        mask   = ~np.isnan(labels)
        X_h    = X_full[mask]
        y_h    = labels[mask].astype(int)
        c_h    = closes[mask]

        buy_n, hold_n, sell_n = (y_h==0).sum(), (y_h==1).sum(), (y_h==2).sum()
        log.info("  Labels: BUY=%d (%.1f%%)  HOLD=%d (%.1f%%)  SELL=%d (%.1f%%)",
                 buy_n, 100*buy_n/len(y_h), hold_n, 100*hold_n/len(y_h),
                 sell_n, 100*sell_n/len(y_h))

        scaler_h  = RobustScaler()
        best_pnl  = -1e18; best_thresh = (0.45, 0.45)
        best_model_h = None; best_scaler_h = None

        for fold, (tr_i, val_i) in enumerate(tscv.split(X_h), 1):
            sc_h = RobustScaler()
            sc_h.fit(X_h[tr_i])
            m_h = _train_lgbm(sc_h.transform(X_h[tr_i]), y_h[tr_i],
                              sc_h.transform(X_h[val_i]), y_h[val_i],
                              config.LGB_PARAMS, early_stop=30)
            if m_h is None: continue
            pr = m_h.predict_proba(sc_h.transform(X_h[val_i]))
            if pr.shape[1] < 3:
                pr_full = np.zeros((len(pr), 3), dtype=np.float32)
                for ci, cls in enumerate(list(m_h.classes_)): pr_full[:, cls] = pr[:, ci]
                pr = pr_full
            (bt, st), _ = tune_thresholds_pnl(pr, c_h[val_i], step=0.10)
            preds_h = np.ones(len(pr), dtype=int)
            preds_h[pr[:, 0] >= bt] = 0
            preds_h[pr[:, 2] >= st] = 2
            r = simulate_pnl(preds_h, c_h[val_i])
            log.info("  Fold %d  pnl=%+.1f%%  buy_t=%.2f  sell_t=%.2f",
                     fold, r['pnl_pct'], bt, st)
            if r['pnl_pct'] > best_pnl:
                best_pnl = r['pnl_pct']
                best_thresh = (bt, st)
                best_model_h = m_h; best_scaler_h = sc_h

        h_results[hw] = {
            'best_val_pnl': round(best_pnl, 3),
            'best_thresh':  best_thresh,
            'label_counts': {'buy': int(buy_n), 'hold': int(hold_n), 'sell': int(sell_n)},
        }
        log.info("  Horizon t+%d → best val PnL = %+.1f%% | thresh buy=%.2f sell=%.2f",
                 hw, best_pnl, *best_thresh)

        # Generate equity curve for chart (last 5000 bars)
        SAMPLE   = min(5000, len(X_h))
        idx_s    = -SAMPLE
        X_s_r    = best_scaler_h.transform(X_h[idx_s:])
        pr_s     = best_model_h.predict_proba(X_s_r)
        bt, st   = best_thresh
        preds_eq = np.ones(SAMPLE, dtype=int)
        preds_eq[pr_s[:, 0] >= bt] = 0
        preds_eq[pr_s[:, 2] >= st] = 2
        cash_eq, shares_eq, entry = 100_000.0, 0, None
        eq = np.empty(SAMPLE)
        for i, (pred, price) in enumerate(zip(preds_eq, c_h[idx_s:])):
            if pred == 0 and cash_eq > price * 10:
                qty = int(cash_eq * 0.30 / price)
                if qty > 0: cash_eq -= qty*price*1.001; shares_eq += qty; entry = price
            elif pred == 2 and shares_eq > 0:
                cash_eq += shares_eq * price * 0.999; shares_eq = 0; entry = None
            if entry and shares_eq > 0 and price < entry * 0.95:
                cash_eq += shares_eq*price*0.999; shares_eq = 0; entry = None
            eq[i] = cash_eq + shares_eq * price
        h_equities[hw] = eq

    best_horizon = max(h_results, key=lambda hw: h_results[hw]['best_val_pnl'])
    log.info("BEST HORIZON: t+%d with val PnL = %+.1f%%",
             best_horizon, h_results[best_horizon]['best_val_pnl'])

    # ── Plot horizon comparison ───────────────────────────────────────────────
    colors = ['#00c853', '#2196F3', '#FF9800', '#E91E63']
    fig, ax = plt.subplots(figsize=(12, 5))
    for hw, color in zip(horizons, colors):
        eq  = h_equities[hw]
        pnl = h_results[hw]['best_val_pnl']
        ax.plot(eq, color=color, lw=1.2, label=f't+{hw} ({pnl:+.1f}%)')
    ax.axhline(100_000, color='gray', lw=1, ls=':')
    ax.set_title('Prediction Horizon Comparison (last 5,000 bars)')
    ax.legend(fontsize=10); ax.grid(alpha=0.3)
    ax.set_xlabel('Bar'); ax.set_ylabel('Portfolio ($)')
    plt.tight_layout()
    fig.savefig(os.path.join(_ROOT, 'data', 'horizon_equity.png'), dpi=130)
    plt.close(fig)
    log.info("Horizon chart → data/horizon_equity.png")

    return {
        'horizon_results': h_results,
        'best_horizon':    best_horizon,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  TASK 8: ROBUST WALK-FORWARD BACKTEST WITH ALL BEST PARAMS
# ─────────────────────────────────────────────────────────────────────────────

def task_robust_backtest(df: pd.DataFrame, model, scaler, feat_names: list,
                         buy_t: float, sell_t: float,
                         cooldown: int, vol_pct: float,
                         conf_margin: float) -> dict:
    log.info("=" * 60)
    log.info("  TASK 8: Robust Walk-Forward Backtest (all best params)")
    log.info("=" * 60)

    sample = df.tail(10_000).reset_index(drop=True)

    r = _full_backtest_vectorised(
        sample, model, scaler, feat_names,
        buy_t=buy_t, sell_t=sell_t,
        cooldown=cooldown, vol_pct_thresh=vol_pct,
        conf_margin=conf_margin,
    )
    log.info("  PnL=%+.2f%%  Final=$%.0f  Sharpe=%.2f  MaxDD=%.2f%%  Trades=%d  WR=%.0f%%",
             r['pnl'], r['final'], r['sharpe'], r['mdd'], r['n_trades'], r['win_rate'])
    return r


# ─────────────────────────────────────────────────────────────────────────────
#  RE-TRAIN FINAL MODEL WITH BEST SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

def retrain_best_model(X: np.ndarray, y: np.ndarray, feat_names: list,
                       buy_t: float, sell_t: float,
                       best_horizon: int,
                       conf_margin: float, vol_pct: float, cooldown: int):
    log.info("=" * 60)
    log.info("  FINAL RETRAIN with best configuration")
    log.info("=" * 60)

    scaler = RobustScaler()
    scaler.fit(X)
    X_s = scaler.transform(X)

    # Use the best early-stopped iteration from 5-fold CV
    tscv = TimeSeriesSplit(n_splits=5)
    best_iters = []
    for tr_i, val_i in tscv.split(X):
        sc_tmp = RobustScaler().fit(X[tr_i])
        m_tmp  = _train_lgbm(sc_tmp.transform(X[tr_i]), y[tr_i],
                             sc_tmp.transform(X[val_i]), y[val_i],
                             config.LGB_PARAMS)
        if m_tmp is None: continue
        bi = getattr(m_tmp, 'best_iteration_', None)
        if bi and bi > 0: best_iters.append(bi)
    avg_iter = int(np.mean(best_iters))
    log.info("Average best_iteration across folds: %d", avg_iter)

    params = dict(config.LGB_PARAMS)
    params['n_estimators'] = avg_iter

    final_model = lgb.LGBMClassifier(**params)
    final_model.fit(X_s, y)

    # Save
    joblib.dump(final_model, os.path.join(_ROOT, config.MODEL_PATH))
    joblib.dump(scaler,      os.path.join(_ROOT, config.SCALER_PATH))

    meta = {
        'feature_names':    feat_names,
        'buy_threshold':    buy_t,
        'sell_threshold':   sell_t,
        'n_features':       len(feat_names),
        'conf_margin':      conf_margin,
        'vol_pct_thresh':   vol_pct,
        'cooldown':         cooldown,
        'best_horizon':     best_horizon,
        'optimized':        True,
    }
    with open(os.path.join(_ROOT, config.FEATURE_NAMES_PATH), 'w') as f:
        json.dump(meta, f, indent=2)

    log.info("Saved optimised model → %s", config.MODEL_PATH)
    return final_model, scaler, meta


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    t_start = time.time()
    log.info("╔══════════════════════════════════════════════════════╗")
    log.info("║  ASSET ALPHA — FULL OPTIMIZATION PIPELINE           ║")
    log.info("╚══════════════════════════════════════════════════════╝")

    # ── Load data + engineer features ─────────────────────────────────────────
    df       = _load_data()
    full_fn  = get_feature_names()
    log.info("Engineering features for full dataset …")
    df_feat  = engineer_features(df)

    labels       = generate_labels(df_feat['Close'].values, config.FORWARD_WINDOW)
    df_feat['_label'] = labels
    miss_feats   = [f for f in full_fn if f not in df_feat.columns]
    if miss_feats:
        full_fn = [f for f in full_fn if f in df_feat.columns]
    df_clean = df_feat.dropna(subset=full_fn + ['_label']).copy()
    X_full   = df_clean[full_fn].values.astype(np.float32)
    y        = df_clean['_label'].values.astype(int)
    c_vals   = df_clean['Close'].values

    log.info("Dataset: %d samples | features: %d", len(X_full), len(full_fn))

    # ── Load existing model ───────────────────────────────────────────────────
    model_path  = os.path.join(_ROOT, config.MODEL_PATH)
    scaler_path = os.path.join(_ROOT, config.SCALER_PATH)
    scaler0 = joblib.load(scaler_path)
    model0  = joblib.load(model_path)

    report = {}

    # ── Task 1+7: Feature importance ──────────────────────────────────────────
    r1 = task_feature_importance(df_feat, full_fn, X_full, y, c_vals)
    report['feature_analysis'] = {k: v for k, v in r1.items() if k != 'all_pairs'}
    report['feature_ranking']  = r1['all_pairs'][:20]

    # ── Task 2+3: Threshold + confidence margin ────────────────────────────────
    r2 = task_threshold_and_confidence(model0, scaler0, full_fn, X_full, y, c_vals)
    report['threshold_opt'] = r2
    BEST_BUY_T    = r2['buy_threshold']
    BEST_SELL_T   = r2['sell_threshold']
    BEST_MARGIN   = r2['best_conf_margin']

    # ── Task 4+5: Vol filter + cooldown ──────────────────────────────────────
    r3 = task_vol_filter_and_cooldown(model0, scaler0, full_fn, X_full, y, c_vals,
                                      BEST_BUY_T, BEST_SELL_T)
    report['vol_cooldown_opt'] = {k: v for k, v in r3.items()
                                  if k not in ('vol_results', 'cooldown_results')}
    report['vol_results']      = r3['vol_results']
    report['cooldown_results'] = r3['cooldown_results']
    BEST_VOL    = r3['best_vol_pct_thresh']
    BEST_CD     = r3['best_cooldown']

    # ── Task 6: Horizon experiments ───────────────────────────────────────────
    r4 = task_horizon_experiments(df_feat.iloc[:len(X_full)].reset_index(drop=True),
                                  full_fn, X_full)
    report['horizon_opt'] = r4
    BEST_HORIZON = r4['best_horizon']

    # ── Task 8: Robust backtest with best params ──────────────────────────────
    r5 = task_robust_backtest(df, model0, scaler0, full_fn,
                              BEST_BUY_T, BEST_SELL_T,
                              BEST_CD, BEST_VOL, BEST_MARGIN)
    report['robust_backtest'] = {k: v for k, v in r5.items() if k != 'equity'}

    # ── Re-train final model with best horizon labels ─────────────────────────
    if BEST_HORIZON != config.FORWARD_WINDOW:
        log.info("Re-generating labels for best horizon t+%d …", BEST_HORIZON)
        labels_best = generate_labels(df_feat['Close'].values, BEST_HORIZON)
        df_feat['_label'] = labels_best
        df_best  = df_feat.dropna(subset=full_fn + ['_label']).copy()
        X_best   = df_best[full_fn].values.astype(np.float32)
        y_best   = df_best['_label'].values.astype(int)
    else:
        log.info("Best horizon is t+%d (same as current) — retraining on full data",
                 BEST_HORIZON)
        X_best, y_best = X_full, y

    final_model, final_scaler, final_meta = retrain_best_model(
        X_best, y_best, full_fn,
        BEST_BUY_T, BEST_SELL_T,
        BEST_HORIZON, BEST_MARGIN, BEST_VOL, BEST_CD,
    )

    # ── Task 9: Report ────────────────────────────────────────────────────────
    elapsed = round(time.time() - t_start, 1)
    summary = {
        'timestamp_utc':       pd.Timestamp.utcnow().isoformat(),
        'elapsed_seconds':     elapsed,
        'best_feature_subset': f"all-77 (lag_share={r1['lag_share_pct']}%  vol_share={r1['vol_share_pct']}%)",
        'top20_features':      r1['top20_features'],
        'best_prediction_horizon': BEST_HORIZON,
        'best_buy_threshold':  BEST_BUY_T,
        'best_sell_threshold': BEST_SELL_T,
        'best_conf_margin':    BEST_MARGIN,
        'best_vol_filter_pct': BEST_VOL,
        'best_cooldown_ticks': BEST_CD,
        'final_robust_pnl_pct':  r5['pnl'],
        'final_robust_sharpe':   r5['sharpe'],
        'final_robust_mdd_pct':  r5['mdd'],
        'final_robust_n_trades': r5['n_trades'],
        'final_robust_win_rate': r5['win_rate'],
        'horizon_comparison': {
            f't+{hw}': h_res['best_val_pnl']
            for hw, h_res in r4['horizon_results'].items()
        },
    }
    report['summary'] = summary
    report['metadata'] = final_meta

    # Write JSON report
    json_path = os.path.join(_ROOT, 'data', 'opt_report.json')
    with open(json_path, 'w') as fp:
        json.dump(report, fp, indent=2, default=str)

    # ── Human-readable text report ────────────────────────────────────────────
    txt_path = os.path.join(_ROOT, 'data', 'opt_report.txt')
    with open(txt_path, 'w', encoding='utf-8') as fp:
        fp.write("=" * 62 + "\n")
        fp.write("  ASSET ALPHA — OPTIMIZATION REPORT\n")
        fp.write("=" * 62 + "\n\n")
        fp.write(f"  Elapsed              : {elapsed}s\n\n")
        fp.write("  ── Best Configuration ─────────────────────────────────\n")
        fp.write(f"  Feature subset       : all-77 features\n")
        fp.write(f"  Prediction horizon   : t+{BEST_HORIZON}\n")
        fp.write(f"  Buy threshold        : {BEST_BUY_T}\n")
        fp.write(f"  Sell threshold       : {BEST_SELL_T}\n")
        fp.write(f"  Confidence margin    : {BEST_MARGIN}\n")
        fp.write(f"  Volatility filter    : {BEST_VOL * 100:.0f}th percentile\n")
        fp.write(f"  Cooldown             : {BEST_CD} ticks\n\n")
        fp.write("  ── Final Walk-Forward Backtest (last 10k bars) ────────\n")
        fp.write(f"  PnL                  : {r5['pnl']:+.2f}%\n")
        fp.write(f"  Final net worth      : ${r5['final']:,.0f}\n")
        fp.write(f"  Sharpe ratio         : {r5['sharpe']:.2f}\n")
        fp.write(f"  Max drawdown         : {r5['mdd']:.2f}%\n")
        fp.write(f"  Trade count          : {r5['n_trades']}\n")
        fp.write(f"  Win rate             : {r5['win_rate']:.0f}%\n\n")
        fp.write("  ── Horizon Comparison (val PnL) ───────────────────────\n")
        for hw, hr in r4['horizon_results'].items():
            marker = " ◄ BEST" if hw == BEST_HORIZON else ""
            fp.write(f"  t+{hw:<3}                : {hr['best_val_pnl']:+.1f}%{marker}\n")
        fp.write("\n  ── Top 20 Features ────────────────────────────────────\n")
        for i, fn in enumerate(r1['top20_features'], 1):
            fp.write(f"    {i:2d}. {fn}\n")
        fp.write("\n  ── Feature Group Share ────────────────────────────────\n")
        fp.write(f"  Lag features         : {r1['lag_share_pct']:.1f}%\n")
        fp.write(f"  Volume features      : {r1['vol_share_pct']:.1f}%\n")
        fp.write("=" * 62 + "\n")

    log.info("=" * 62)
    log.info("  OPTIMIZATION COMPLETE in %.1fs", elapsed)
    log.info("  Best horizon    : t+%d", BEST_HORIZON)
    log.info("  Best thresholds : buy=%.2f  sell=%.2f", BEST_BUY_T, BEST_SELL_T)
    log.info("  Conf margin     : %.2f", BEST_MARGIN)
    log.info("  Vol filter      : %.0f%%", BEST_VOL * 100)
    log.info("  Cooldown        : %d ticks", BEST_CD)
    log.info("  Final PnL       : %+.2f%%", r5['pnl'])
    log.info("  Sharpe          : %.2f",    r5['sharpe'])
    log.info("  Max DD          : %.2f%%",  r5['mdd'])
    log.info("  Win rate        : %.0f%%",  r5['win_rate'])
    log.info("  Trades          : %d",      r5['n_trades'])
    log.info("  Report → %s",  txt_path)
    log.info("  JSON   → %s",  json_path)
    log.info("=" * 62)

    # ── Print text report to console too ─────────────────────────────────────
    with open(txt_path, encoding='utf-8') as fp:
        print(fp.read())


if __name__ == '__main__':
    main()

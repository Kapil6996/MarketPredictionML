"""
models/train_lgbm.py
LightGBM training pipeline for the Asset Alpha trading system.

Steps:
  1. Load and validate dataset (EDA + correlation analysis)
  2. Engineer all features
  3. Generate forward-return labels (BUY / HOLD / SELL)
  4. Walk-forward TimeSeriesSplit cross-validation
  5. PnL-based threshold tuning on validation set
  6. Refit best model on full dataset
  7. Save model + scaler + feature names + thresholds

Run:
  python models/train_lgbm.py
"""
import os, sys, json, logging
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import classification_report
import lightgbm as lgb
import joblib
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from features.feature_engineering import engineer_features, get_feature_names

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# Label encoding: 0=BUY, 1=HOLD, 2=SELL
# Threshold: >= round-trip fee + min edge (ensures profitable after costs)
LABEL_THRESH = config.ROUND_TRIP_COST + config.MIN_EDGE   # ~0.5%


def run_eda(df: pd.DataFrame):
    """Exploratory data analysis: print key statistics."""
    logger.info("=" * 60)
    logger.info("  DATASET EDA")
    logger.info("=" * 60)
    logger.info("  Shape         : %d rows × %d columns", *df.shape)
    logger.info("  Columns       : %s", list(df.columns))
    logger.info("  Price range   : $%.4f – $%.4f", df['Close'].min(), df['Close'].max())
    logger.info("  Volume range  : %.0f – %.0f", df['Volume'].min(), df['Volume'].max())
    logger.info("  Missing values:\n%s", df.isnull().sum()[df.isnull().sum() > 0])

    # Simple correlation of price change with next-bar return
    df_tmp = df.copy()
    df_tmp['next_ret'] = df_tmp['Close'].pct_change(1).shift(-1)
    df_tmp['curr_ret'] = df_tmp['Close'].pct_change(1)
    df_tmp['vol_chg']  = df_tmp['Volume'].pct_change(1)

    for lag in [1, 3, 5, 10]:
        df_tmp[f'ret_lag{lag}'] = df_tmp['curr_ret'].shift(lag)
    corr_cols = [c for c in df_tmp.columns if 'ret' in c or 'vol' in c]
    corr = df_tmp[corr_cols].corr()['next_ret'].drop('next_ret').sort_values(key=abs, ascending=False)
    logger.info("  Top correlations with next-bar return:\n%s", corr.head(10).to_string())
    logger.info("=" * 60)


def generate_labels(closes: np.ndarray, fw: int = config.FORWARD_WINDOW) -> np.ndarray:
    """
    For bar i, look forward fw bars:
      max_ret = max(close[i+1:i+fw+1]) / close[i] - 1
      min_ret = min(close[i+1:i+fw+1]) / close[i] - 1

      BUY  (0) if max_ret > LABEL_THRESH
      SELL (2) if min_ret < -LABEL_THRESH
      HOLD (1) otherwise

    Last `fw` bars are NaN (no valid future).
    """
    n      = len(closes)
    labels = np.full(n, np.nan)

    for i in range(n - fw):
        cur    = closes[i]
        future = closes[i + 1: i + 1 + fw]
        if cur <= 0:
            labels[i] = 1
            continue
        max_r = (np.max(future) - cur) / cur
        min_r = (np.min(future) - cur) / cur
        if max_r > LABEL_THRESH:
            labels[i] = 0    # BUY
        elif min_r < -LABEL_THRESH:
            labels[i] = 2    # SELL
        else:
            labels[i] = 1    # HOLD

    return labels


def simulate_pnl(y_pred: np.ndarray, closes: np.ndarray,
                 fee: float = config.TRADE_FEE_RATE) -> float:
    """Fast PnL simulation on a validation fold for threshold tuning."""
    cash, shares, entry = 100_000.0, 0, None
    for i in range(len(y_pred)):
        price = closes[i]
        if y_pred[i] == 0 and cash > price * 10:        # BUY
            qty = int(cash * 0.30 / price)
            if qty > 0:
                cash -= qty * price * (1 + fee)
                shares += qty
                entry = price
        elif y_pred[i] == 2 and shares > 0:              # SELL
            cash += shares * price * (1 - fee)
            shares = 0
            entry = None
        # Basic stop-loss guard inside sim
        if entry and shares > 0 and price > 0:
            if (price - entry) / entry < -0.05:
                cash += shares * price * (1 - fee)
                shares = 0
                entry = None
    return cash + shares * (closes[-1] if len(closes) > 0 else 0)


def tune_thresholds(proba: np.ndarray, closes: np.ndarray) -> tuple:
    """
    Grid search over BUY/SELL probability thresholds.
    Returns (buy_thresh, sell_thresh) that maximise validation PnL.
    """
    best_pnl    = -np.inf
    best_thresh = (0.45, 0.45)

    # Wider search with finer granularity
    for buy_t in np.arange(0.30, 0.75, 0.05):
        for sell_t in np.arange(0.30, 0.75, 0.05):
            preds = np.ones(len(proba), dtype=int)     # default HOLD
            preds[proba[:, 0] >= buy_t]  = 0           # BUY
            preds[proba[:, 2] >= sell_t] = 2            # SELL
            pnl = simulate_pnl(preds, closes)
            if pnl > best_pnl:
                best_pnl    = pnl
                best_thresh = (round(float(buy_t), 2), round(float(sell_t), 2))

    logger.info("Best thresholds: buy=%.2f  sell=%.2f  → val PnL=$%.0f",
                best_thresh[0], best_thresh[1], best_pnl)
    return best_thresh


def train():
    # 1. Load data
    logger.info("Loading dataset: %s", config.TRAINING_CSV)
    df = pd.read_csv(config.TRAINING_CSV)
    df.columns = [c.strip().title() for c in df.columns]

    required = {'Open', 'High', 'Low', 'Close', 'Volume'}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    logger.info("  %d rows  |  price $%.4f – $%.4f", len(df),
                df['Close'].min(), df['Close'].max())

    # Handle missing values via linear interpolation
    df = df.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')

    # EDA
    run_eda(df)

    # 2. Feature engineering
    logger.info("Engineering features …")
    df_feat       = engineer_features(df)
    feature_names = get_feature_names()
    logger.info("Feature count: %d", len(feature_names))

    # Verify all feature columns exist
    missing_feats = [f for f in feature_names if f not in df_feat.columns]
    if missing_feats:
        logger.warning("Missing expected features: %s", missing_feats)
        feature_names = [f for f in feature_names if f in df_feat.columns]

    # 3. Labels
    logger.info("Generating labels (forward_window=%d, thresh=%.4f) …",
                config.FORWARD_WINDOW, LABEL_THRESH)
    labels            = generate_labels(df_feat['Close'].values, config.FORWARD_WINDOW)
    df_feat['_label'] = labels

    # 4. Clean rows (drop NaN in features or label)
    df_clean   = df_feat.dropna(subset=feature_names + ['_label']).copy()
    X          = df_clean[feature_names].values.astype(np.float32)
    y          = df_clean['_label'].values.astype(int)
    close_vals = df_clean['Close'].values

    buy_n, hold_n, sell_n = (y==0).sum(), (y==1).sum(), (y==2).sum()
    logger.info(
        "Clean sample: %d rows | BUY=%d (%.1f%%)  HOLD=%d (%.1f%%)  SELL=%d (%.1f%%)",
        len(X),
        buy_n,  100 * buy_n  / len(X),
        hold_n, 100 * hold_n / len(X),
        sell_n, 100 * sell_n / len(X),
    )

    # 5. Walk-forward cross-validation
    tscv            = TimeSeriesSplit(n_splits=config.N_SPLITS)
    scaler          = RobustScaler()   # more robust to outliers than StandardScaler
    best_model      = None
    best_score      = -np.inf
    best_thresholds = (0.45, 0.45)

    logger.info("Walk-forward cross-validation (%d folds) …", config.N_SPLITS)

    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr,  X_val  = X[tr_idx],   X[val_idx]
        y_tr,  y_val  = y[tr_idx],   y[val_idx]
        c_val         = close_vals[val_idx]

        scaler.fit(X_tr)
        X_tr_s  = scaler.transform(X_tr)
        X_val_s = scaler.transform(X_val)

        model = lgb.LGBMClassifier(**config.LGB_PARAMS)
        model.fit(
            X_tr_s, y_tr,
            eval_set=[(X_val_s, y_val)],
            callbacks=[
                lgb.early_stopping(config.LGB_EARLY_STOP, verbose=False),
                lgb.log_evaluation(0),
            ],
        )

        proba               = model.predict_proba(X_val_s)
        buy_t, sell_t       = tune_thresholds(proba, c_val)
        preds               = np.ones(len(proba), dtype=int)
        preds[proba[:, 0] >= buy_t]  = 0
        preds[proba[:, 2] >= sell_t] = 2
        val_pnl             = simulate_pnl(preds, c_val)
        acc                 = (preds == y_val).mean()

        logger.info("Fold %d | acc=%.3f | val_PnL=$%.0f | best_iter=%d",
                    fold, acc, val_pnl, model.best_iteration_)
        print(classification_report(y_val, preds,
                                    target_names=['BUY', 'HOLD', 'SELL'],
                                    zero_division=0))

        if val_pnl > best_score:
            best_score      = val_pnl
            best_model      = model
            best_thresholds = (buy_t, sell_t)

    logger.info("Best val PnL=$%.0f | thresholds buy=%.2f sell=%.2f",
                best_score, *best_thresholds)

    # 6. Refit on full dataset with best iteration count
    logger.info("Refitting on full dataset …")
    scaler.fit(X)
    X_scaled  = scaler.transform(X)
    best_iter = getattr(best_model, 'best_iteration_', 400) or 400

    params             = dict(config.LGB_PARAMS)
    params['n_estimators'] = best_iter
    final_model        = lgb.LGBMClassifier(**params)
    final_model.fit(X_scaled, y)

    # 7. Save artifacts
    os.makedirs('models', exist_ok=True)
    joblib.dump(final_model, config.MODEL_PATH)
    joblib.dump(scaler,      config.SCALER_PATH)

    meta = {
        'feature_names':  feature_names,
        'buy_threshold':  best_thresholds[0],
        'sell_threshold': best_thresholds[1],
        'n_features':     len(feature_names),
        'best_val_pnl':   round(best_score, 2),
        'label_thresh':   round(LABEL_THRESH, 5),
        'forward_window': config.FORWARD_WINDOW,
    }
    with open(config.FEATURE_NAMES_PATH, 'w') as f:
        json.dump(meta, f, indent=2)

    logger.info("Saved → %s", config.MODEL_PATH)
    logger.info("Saved → %s", config.SCALER_PATH)
    logger.info("Saved → %s", config.FEATURE_NAMES_PATH)
    logger.info("Buy threshold=%.2f  Sell threshold=%.2f",
                best_thresholds[0], best_thresholds[1])

    # Feature importance report
    imp = sorted(zip(feature_names, final_model.feature_importances_),
                 key=lambda x: x[1], reverse=True)
    logger.info("Top 20 features by importance:")
    mx = imp[0][1] if imp else 1
    for name, score in imp[:20]:
        bar = '█' * int(score / mx * 30)
        logger.info("  %-35s %s %.1f", name, bar, score)

    return final_model, scaler, meta


if __name__ == '__main__':
    train()

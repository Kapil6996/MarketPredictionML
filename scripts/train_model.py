"""
train_model.py
Offline LightGBM training pipeline for the Asset Alpha trading competition.

Run ONCE before the live session:
    python train_model.py

Produces:
    models/trading_model.joblib
    models/scaler.joblib
    models/feature_names.json
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import joblib

import config
from features import compute_features, get_feature_names

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)s  %(message)s',
)
logger = logging.getLogger(__name__)

# ── Label generation parameters ───────────────────────────────────────────────
FORWARD_WINDOW = 15    # minutes to look forward
BUY_THRESHOLD  = config.ROUND_TRIP_COST + config.MIN_EDGE_TO_TRADE   # ≈ 0.005
SELL_THRESHOLD = -(config.ROUND_TRIP_COST + config.MIN_EDGE_TO_TRADE)

# Class encoding: 0=BUY, 1=HOLD, 2=SELL
# (must match the order assumed in strategy.py → proba[0]=BUY, proba[2]=SELL)


def generate_labels(closes: np.ndarray, forward_window: int = FORWARD_WINDOW) -> np.ndarray:
    """
    Forward-return label generation — strictly uses only future bars after each row.

    For bar i:
      max_return = max(close[i+1 : i+fw]) / close[i] - 1
      min_return = min(close[i+1 : i+fw]) / close[i] - 1

      if max_return > BUY_THRESHOLD  → label 0 (BUY opportunity)
      if min_return < SELL_THRESHOLD → label 2 (SELL / avoid)
      else                           → label 1 (HOLD)

    Last `forward_window` rows get NaN (no valid future exists).
    """
    n      = len(closes)
    labels = np.full(n, np.nan, dtype=float)

    for i in range(n - forward_window):
        current = closes[i]
        future  = closes[i + 1: i + 1 + forward_window]
        if current <= 0:
            labels[i] = 1
            continue
        max_ret = (np.max(future) - current) / current
        min_ret = (np.min(future) - current) / current

        if max_ret > BUY_THRESHOLD:
            labels[i] = 0    # BUY
        elif min_ret < SELL_THRESHOLD:
            labels[i] = 2    # SELL
        else:
            labels[i] = 1    # HOLD

    return labels


def train():
    # ── Load data ──────────────────────────────────────────────────────────────
    logger.info("Loading %s …", config.TRAINING_CSV)
    df = pd.read_csv(config.TRAINING_CSV)
    logger.info("Raw dataset: %d rows  columns: %s", len(df), list(df.columns))

    # Normalise column names (handle lower-case variants)
    df.columns = [c.strip().title() for c in df.columns]
    required = {'Open', 'High', 'Low', 'Close', 'Volume'}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"CSV must contain columns {required}. Found: {list(df.columns)}")

    # ── Compute features ───────────────────────────────────────────────────────
    logger.info("Computing features …")
    df_feat = compute_features(df)

    # ── Generate labels ────────────────────────────────────────────────────────
    logger.info("Generating labels (forward_window=%d min) …", FORWARD_WINDOW)
    labels             = generate_labels(df_feat['Close'].values, FORWARD_WINDOW)
    df_feat['_label_'] = labels

    # ── Filter clean rows ──────────────────────────────────────────────────────
    feature_names = get_feature_names()
    required_cols = feature_names + ['_label_']
    df_clean      = df_feat.dropna(subset=required_cols).copy()

    X = df_clean[feature_names].values.astype(np.float32)
    y = df_clean['_label_'].values.astype(int)

    buy_n  = (y == 0).sum()
    hold_n = (y == 1).sum()
    sell_n = (y == 2).sum()
    logger.info(
        "Clean dataset: %d rows  |  BUY=%d (%.1f%%)  HOLD=%d (%.1f%%)  SELL=%d (%.1f%%)",
        len(X),
        buy_n,  100 * buy_n  / len(X),
        hold_n, 100 * hold_n / len(X),
        sell_n, 100 * sell_n / len(X),
    )

    # ── Cross-validation (TimeSeriesSplit — no future leakage) ────────────────
    try:
        import lightgbm as lgb
        USE_LGB = True
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier
        USE_LGB = False
        logger.warning("lightgbm not installed — falling back to sklearn GBM (slower)")

    tscv       = TimeSeriesSplit(n_splits=5)
    scaler     = StandardScaler()
    best_model = None
    best_score = -np.inf

    logger.info("Cross-validating with TimeSeriesSplit(n_splits=5) …")
    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_tr,  X_val  = X[tr_idx],  X[val_idx]
        y_tr,  y_val  = y[tr_idx],  y[val_idx]

        scaler.fit(X_tr)
        X_tr_s  = scaler.transform(X_tr)
        X_val_s = scaler.transform(X_val)

        if USE_LGB:
            model = lgb.LGBMClassifier(
                n_estimators    = 500,
                learning_rate   = 0.05,
                num_leaves      = 63,
                max_depth       = 6,
                min_child_samples = 60,
                subsample       = 0.80,
                colsample_bytree = 0.80,
                class_weight    = 'balanced',
                random_state    = 42,
                n_jobs          = -1,
                verbose         = -1,
            )
            model.fit(
                X_tr_s, y_tr,
                eval_set   = [(X_val_s, y_val)],
                callbacks  = [
                    lgb.early_stopping(40, verbose=False),
                    lgb.log_evaluation(0),
                ],
            )
        else:
            from sklearn.ensemble import GradientBoostingClassifier
            model = GradientBoostingClassifier(
                n_estimators = 200, max_depth = 5, learning_rate = 0.05,
                random_state = 42,
            )
            model.fit(X_tr_s, y_tr)

        score = model.score(X_val_s, y_val)
        logger.info("Fold %d  |  val_accuracy=%.4f", fold, score)
        print(classification_report(y_val, model.predict(X_val_s),
                                    target_names=['BUY', 'HOLD', 'SELL'],
                                    zero_division=0))

        if score > best_score:
            best_score = score
            best_model = model

    # ── Final refit on full dataset ────────────────────────────────────────────
    logger.info("Refitting on full dataset (best_score=%.4f) …", best_score)
    scaler.fit(X)
    X_scaled = scaler.transform(X)

    best_iter = getattr(best_model, 'best_iteration_', 300) or 300

    if USE_LGB:
        final_model = lgb.LGBMClassifier(
            n_estimators      = best_iter,
            learning_rate     = 0.05,
            num_leaves        = 63,
            max_depth         = 6,
            min_child_samples = 60,
            subsample         = 0.80,
            colsample_bytree  = 0.80,
            class_weight      = 'balanced',
            random_state      = 42,
            n_jobs            = -1,
            verbose           = -1,
        )
    else:
        from sklearn.ensemble import GradientBoostingClassifier
        final_model = GradientBoostingClassifier(
            n_estimators = best_iter, max_depth = 5,
            learning_rate = 0.05, random_state = 42,
        )

    final_model.fit(X_scaled, y)

    # ── Save artifacts ─────────────────────────────────────────────────────────
    os.makedirs('models', exist_ok=True)
    joblib.dump(final_model, config.MODEL_PATH)
    joblib.dump(scaler,      config.SCALER_PATH)
    with open(config.FEATURE_NAMES_PATH, 'w') as fp:
        json.dump(feature_names, fp, indent=2)

    logger.info("Saved → %s", config.MODEL_PATH)
    logger.info("Saved → %s", config.SCALER_PATH)
    logger.info("Saved → %s", config.FEATURE_NAMES_PATH)

    # ── Feature importance report ──────────────────────────────────────────────
    try:
        importances = sorted(
            zip(feature_names, final_model.feature_importances_),
            key=lambda x: x[1], reverse=True,
        )
        logger.info("Top 15 features by importance:")
        for name, imp in importances[:15]:
            bar = '█' * int(imp / max(v for _, v in importances) * 30)
            logger.info("  %-28s %s %.1f", name, bar, imp)
    except AttributeError:
        pass

    return final_model, scaler


if __name__ == '__main__':
    train()

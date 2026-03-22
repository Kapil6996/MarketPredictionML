"""Minimal diagnostic to find the exact error in optimize.py top-20 training."""
import sys, os, traceback
sys.path.insert(0, '.')

import numpy as np
import joblib
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
import lightgbm as lgb

import config
from features.feature_engineering import engineer_features, get_feature_names
import pandas as pd

print("Loading data...")
df = pd.read_csv(config.TRAINING_CSV)
df.columns = [c.strip().title() for c in df.columns]
df = df.interpolate(method='linear').bfill().ffill()

full_fn = get_feature_names()
df_feat  = engineer_features(df)
LABEL_THRESH = config.ROUND_TRIP_COST + config.MIN_EDGE

def generate_labels(closes, fw):
    n = len(closes); labels = np.full(n, np.nan)
    for i in range(n - fw):
        cur, future = closes[i], closes[i+1:i+1+fw]
        if cur <= 0: labels[i] = 1; continue
        max_r = (np.max(future)-cur)/cur; min_r = (np.min(future)-cur)/cur
        if max_r > LABEL_THRESH: labels[i] = 0
        elif min_r < -LABEL_THRESH: labels[i] = 2
        else: labels[i] = 1
    return labels

labels = generate_labels(df_feat['Close'].values, config.FORWARD_WINDOW)
df_feat['_label'] = labels
full_fn = [f for f in full_fn if f in df_feat.columns]
df_clean = df_feat.dropna(subset=full_fn+['_label']).copy()
X_full   = df_clean[full_fn].values.astype(np.float32)
y        = df_clean['_label'].values.astype(int)
c_vals   = df_clean['Close'].values

print(f"X={X_full.shape} y unique={set(y)}")

# Get top20
model0 = joblib.load(config.MODEL_PATH)
scaler0 = joblib.load(config.SCALER_PATH)
imp = model0.feature_importances_
pairs = sorted(zip(full_fn, imp), key=lambda x: x[1], reverse=True)
top20 = [name for name, _ in pairs[:20]]
print("Top20:", top20[:5], "...")

idx20 = [full_fn.index(f) for f in top20]
X20   = X_full[:, idx20].astype(np.float32)
print(f"X20={X20.shape}")

# Try fold 1
tscv = TimeSeriesSplit(n_splits=5)
for fold, (tr_i, val_i) in enumerate(tscv.split(X20), 1):
    print(f"\nFold {fold}: tr={len(tr_i)} val={len(val_i)}")
    print(f"  y_tr unique: {np.unique(y[tr_i])}")
    print(f"  y_val unique: {np.unique(y[val_i])}")
    try:
        sc20 = RobustScaler().fit(X20[tr_i])
        m20  = lgb.LGBMClassifier(**config.LGB_PARAMS)
        m20.fit(sc20.transform(X20[tr_i]), y[tr_i],
                eval_set=[(sc20.transform(X20[val_i]), y[val_i])],
                callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
        pr = m20.predict_proba(sc20.transform(X20[val_i]))
        print(f"  proba shape: {pr.shape}  classes: {m20.classes_}")
        print(f"  FOLD {fold} OK")
    except Exception as e:
        print(f"  FOLD {fold} FAILED: {e}")
        traceback.print_exc()
    if fold == 1:
        break

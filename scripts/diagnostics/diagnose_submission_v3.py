import os, sys, time, json, joblib, logging, warnings
import numpy as np
import pandas as pd
import requests

# 1. FIX IMPORTS
_ROOT = os.getcwd()
sys.path.insert(0, _ROOT)

try:
    from features.feature_engineering import engineer_features
    from backtest.backtester import backtest
    import config
except ImportError as e:
    print(f"CRITICAL: Failed to import required modules: {e}")
    sys.exit(1)

logging.basicConfig(level=logging.INFO, format='%(message)s')
log = logging.getLogger("diagnostic")
warnings.filterwarnings('ignore')

# 1. MODEL CHECK
log.info("=== 1. MODEL CHECK ===")
model_ok = False
n_features = 0
feat_names = []
try:
    model_path = os.path.join(_ROOT, config.MODEL_PATH)
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        scaler = joblib.load(os.path.join(_ROOT, config.SCALER_PATH))
        with open(os.path.join(_ROOT, config.FEATURE_NAMES_PATH)) as f:
            meta = json.load(f)
        log.info("✓ Model loads successfully.")
        n_features = getattr(model, 'n_features_', len(meta.get('feature_names', [])))
        feat_names = meta.get('feature_names', [])
        log.info(f"Number of model features: {n_features}")
        model_ok = True
    else:
        log.error("✗ Model file missing.")
except Exception as e:
    log.error(f"✗ Model check error: {e}")

# 2. FEATURE PIPELINE CHECK & 3. DATA PIPELINE CHECK
log.info("\n=== 2/3. FEATURE & DATA PIPELINE CHECK ===")
feat_ok = False
df_train = None
try:
    data_path = os.path.join(_ROOT, 'data', 'asset_alpha_training.csv')
    if os.path.exists(data_path):
        df_train = pd.read_csv(data_path)
        log.info(f"✓ Dataset shape: {df_train.shape}")
        log.info(f"✓ Number of columns: {len(df_train.columns)}")
        
        # Run pipeline
        df_feat = engineer_features(df_train.tail(200))
        avail = [f for f in feat_names if f in df_feat.columns]
        log.info(f"✓ Number of engineered features produced: {len(df_feat.columns)}")
        log.info(f"✓ Whether feature count matches model requirement: {len(avail) == n_features}")
        if len(avail) == n_features: feat_ok = True
        else:
            missing = set(feat_names) - set(df_feat.columns)
            log.info(f"✗ Missing features: {list(missing)}")
    else:
        log.error("✗ Training data missing.")
except Exception as e:
    log.error(f"✗ Feature pipeline error: {e}")

# 4. BACKTEST CHECK
log.info("\n=== 4. BACKTEST CHECK ===")
try:
    if df_train is not None:
        res = backtest(df_train.tail(1000), label="Diagnostic")
        log.info(f"✓ Number of trades: {res.get('n_trades')}")
        log.info(f"✓ Total PnL: {res.get('pnl'):.2f}%")
        log.info(f"✓ Win rate: {res.get('win_rate', 0)*100:.1f}%")
        log.info("✓ Confirmation that backtest logic is functional.")
    else:
        log.error("✗ Data missing for backtest.")
except Exception as e:
    log.error(f"✗ Backtest check error: {e}")

# 5. API CONNECTIVITY & DISCOVERY
log.info("\n=== 5/6. API CONNECTIVITY & DISCOVERY ===")
api_ok = False
working_endpoint = None
candle_data = None
API_BASE = os.getenv("API_URL", "https://algotrading.sanyamchhabra.in")

# Candidates from user + verified one
CANDIDATES = ["/klines", "/candles", "/market", "/price", "/data", "/api/history", "/api/price"]

for ep in CANDIDATES:
    url = f"{API_BASE}{ep}"
    log.info(f"Probing {ep} ...")
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            data = r.json()
            # Check if it looks like candle data
            items = []
            if isinstance(data, list): items = data
            elif isinstance(data, dict): items = data.get('history') or data.get('data') or []
            
            if items and len(items) > 0:
                log.info(f"✓ HTTP status code: 200")
                log.info(f"✓ Number of candles returned: {len(items)}")
                log.info(f"✓ Example candle row: {items[0]}")
                working_endpoint = ep
                candle_data = items
                api_ok = True
                break
    except Exception: continue

if not api_ok: log.error("✗ All candidate endpoints failed.")

# 7. MODEL PREDICTION TEST
log.info("\n=== 7. MODEL PREDICTION TEST ===")
pred_ok = False
try:
    if api_ok and model_ok:
        raw_df = pd.DataFrame(candle_data)
        # Normalize
        mapping = {'open':'Open','high':'High','low':'Low','close':'Close','volume':'Volume','price':'Close'}
        for k, v in mapping.items():
            if k in raw_df.columns and v not in raw_df.columns: raw_df[v] = raw_df[k]
        if raw_df.shape[1] >= 6 and 'Close' not in raw_df.columns:
            raw_df.columns = ['Time','Open','High','Low','Close','Volume'] + list(raw_df.columns[6:])
        
        df_live = raw_df[['Open','High','Low','Close','Volume']].astype(float)
        df_f = engineer_features(df_live)
        
        X = df_f[feat_names].fillna(0).values.astype(np.float32)
        X_s = scaler.transform(X)
        probs = model.predict_proba(X_s)[-1]
        
        log.info(f"Predicted class probabilities: BUY={probs[0]:.4f} HOLD={probs[1]:.4f} SELL={probs[2]:.4f}")
        buy_t = meta.get('buy_threshold', 0.35)
        sell_t = meta.get('sell_threshold', 0.50)
        signal = "HOLD"
        if probs[0] >= buy_t: signal = "BUY"
        elif probs[2] >= sell_t: signal = "SELL"
        log.info(f"Resulting trade signal: {signal}")
        pred_ok = True
except Exception as e:
    log.error(f"✗ Prediction test failed: {e}")

# 8. AGENT LOOP SIMULATION
log.info("\n=== 8. AGENT LOOP SIMULATION (5 Iterations) ===")
loop_ok = False
try:
    if api_ok and model_ok:
        for i in range(1, 6):
            r = requests.get(f"{API_BASE}{working_endpoint}", timeout=5)
            data = r.json()
            if isinstance(data, dict): data = data.get('history') or data.get('data')
            df_iter = pd.DataFrame(data).tail(100)
            for k, v in mapping.items():
                if k in df_iter.columns and v not in df_iter.columns: df_iter[v] = df_iter[k]
            if df_iter.shape[1] >= 6 and 'Close' not in df_iter.columns:
                df_iter.columns = ['Time','Open','High','Low','Close','Volume'] + list(df_iter.columns[6:])
            
            df_f = engineer_features(df_iter)
            X = df_f[feat_names].fillna(0).values.astype(np.float32)
            X_s = scaler.transform(X)
            p = model.predict_proba(X_s)[-1]
            
            log.info(f"Iteration {i}: Price={df_iter.iloc[-1]['Close']:.2f} | Features={len(df_f.columns)} | B={p[0]:.2f} S={p[2]:.2f} | Dec={['BUY','HOLD','SELL'][np.argmax(p)]}")
            time.sleep(1)
        loop_ok = True
except Exception as e:
    log.error(f"✗ Loop simulation failed: {e}")

# 9. FINAL SUMMARY
log.info("\n" + "="*50)
log.info("=== 9. FINAL SUMMARY ===")
log.info(f"Model Load Status      : {'✓ SUCCESS' if model_ok else '✗ FAILED'}")
log.info(f"Feature Pipeline Status: {'✓ SUCCESS' if feat_ok else '✗ FAILED'}")
log.info(f"Backtest Status         : {'✓ SUCCESS' if 'res' in locals() else '✗ FAILED'}")
log.info(f"API Connectivity Status: {'✓ SUCCESS' if api_ok else '✗ FAILED'} ({working_endpoint})")
log.info(f"Prediction Status      : {'✓ SUCCESS' if pred_ok else '✗ FAILED'}")
log.info(f"Agent Loop Status      : {'✓ SUCCESS' if loop_ok else '✗ FAILED'}")
log.info("="*50)

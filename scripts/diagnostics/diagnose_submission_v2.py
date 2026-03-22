import os, sys, time, json, joblib, logging, warnings
import numpy as np
import pandas as pd
import requests
from datetime import datetime

# Resolve project root
_ROOT = os.getcwd()
sys.path.insert(0, _ROOT)

# Imports from codebase
try:
    from features.feature_engineering import engineer_features
    from backtest.backtester import backtest
    import config
except ImportError as e:
    print(f"CRITICAL: Failed to import codebase modules: {e}")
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
    scaler_path = os.path.join(_ROOT, config.SCALER_PATH)
    meta_path = os.path.join(_ROOT, config.FEATURE_NAMES_PATH)
    
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        with open(meta_path) as f:
            meta = json.load(f)
        
        log.info("✓ Model loaded successfully.")
        n_features = getattr(model, 'n_features_', 'Unknown')
        feat_names = meta.get('feature_names', [])
        log.info(f"  Model expected features: {n_features}")
        model_ok = True
    else:
        log.error(f"✗ Model file missing at {model_path}")
except Exception as e:
    log.error(f"✗ Model check error: {e}")

# 2. DATA & FEATURE PIPELINE CHECK
log.info("\n=== 2/3. DATA & FEATURE PIPELINE CHECK ===")
feat_ok = False
df_train = None
try:
    data_path = os.path.join(_ROOT, 'data', 'asset_alpha_training.csv')
    if os.path.exists(data_path):
        df_train = pd.read_csv(data_path)
        log.info(f"✓ Training data loaded: {df_train.shape[0]} rows.")
        
        # Test full pipeline
        df_feat = engineer_features(df_train.tail(200))
        
        # Filter to model features
        avail = [f for f in feat_names if f in df_feat.columns]
        gen_count = len(avail)
        log.info(f"✓ Pipeline produced {gen_count} features matching model requirements.")
        
        if model_ok and gen_count == n_features:
            log.info("✓ Feature count validation: PASSED")
            feat_ok = True
        elif model_ok:
            log.error(f"✗ Mismatch: Pipeline has {gen_count}, Model expects {n_features}")
            missing = set(feat_names) - set(df_feat.columns)
            if missing: log.error(f"  Missing features: {list(missing)[:10]}...")
    else:
        log.error("✗ Training CSV missing.")
except Exception as e:
    log.error(f"✗ Feature check error: {e}")

# 4. BACKTEST CHECK
log.info("\n=== 4. BACKTEST CHECK ===")
try:
    if df_train is not None:
        # Run backtest on a sample
        res = backtest(df_train.tail(1000), label="Diagnostic Run")
        log.info(f"✓ Backtest completed.")
        log.info(f"  Trades  : {res.get('n_trades')}")
        log.info(f"  PnL     : {res.get('pnl'):.2f}%")
        log.info(f"  Sharpe  : {res.get('sharpe'):.2f}")
    else:
        log.error("✗ Data missing for backtest.")
except Exception as e:
    log.error(f"✗ Backtest error: {e}")

# 5. API DISCOVERY & CONNECTIVITY
log.info("\n=== 5/6. API DISCOVERY & CONNECTIVITY ===")
api_ok = False
working_endpoint = None
candle_data = None

API_BASE = os.getenv("API_URL", "https://algotrading.sanyamchhabra.in")
CANDIDATES = ["/api/history", "/klines", "/candles", "/market", "/price", "/data"]

for ep in CANDIDATES:
    url = f"{API_BASE}{ep}"
    log.info(f"Probing {url} ...")
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            data = r.json()
            # Basic validation of candle structure
            # Expecting a list of objects or lists with OHLCV
            if isinstance(data, list) and len(data) > 0:
                working_endpoint = ep
                candle_data = data
                log.info(f"✓ SUCCESS: Found working endpoint {ep}")
                api_ok = True
                break
            elif isinstance(data, dict) and ('history' in data or 'data' in data):
                working_endpoint = ep
                candle_data = data.get('history') or data.get('data')
                log.info(f"✓ SUCCESS: Found working endpoint {ep}")
                api_ok = True
                break
    except Exception:
        continue

if not api_ok:
    log.error("✗ FAILED: No functional candle endpoint discovered.")

# 7. LIVE FEATURE & PREDICTION TEST
log.info("\n=== 7. LIVE PIPELINE TEST ===")
try:
    if api_ok and candle_data:
        # Normalize candle data to DataFrame
        # Standardize field names from possible variants
        raw_df = pd.DataFrame(candle_data)
        
        # Heuristic mapping
        mapping = {
            'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volume': 'Volume',
            'price': 'Close'
        }
        for k, v in mapping.items():
            if k in raw_df.columns and v not in raw_df.columns:
                raw_df[v] = raw_df[k]
        
        # If it's a list of lists (Binance style: [time, o, h, l, c, v...])
        if raw_df.shape[1] >= 6 and 'Close' not in raw_df.columns:
            raw_df.columns = ['Time', 'Open', 'High', 'Low', 'Close', 'Volume'] + list(raw_df.columns[6:])
        
        needed = ['Open', 'High', 'Low', 'Close', 'Volume']
        if all(c in raw_df.columns for c in needed):
            df_live = raw_df[needed].astype(float)
            df_live_feat = engineer_features(df_live)
            
            avail = [f for f in feat_names if f in df_live_feat.columns]
            log.info(f"✓ Live features generated: {len(df_live_feat.columns)}")
            log.info(f"✓ Feature count vs model: {'MATCH' if len(avail) == n_features else 'MISMATCH'}")
            
            if model_ok and len(df_live_feat) > 0:
                X = df_live_feat[feat_names].fillna(0).values.astype(np.float32)
                X_s = scaler.transform(X)
                probs = model.predict_proba(X_s)[-1]
                log.info(f"✓ Probabilities: BUY={probs[0]:.4f} HOLD={probs[1]:.4f} SELL={probs[2]:.4f}")
                
                # Signal logic
                buy_t = meta.get('buy_threshold', 0.35)
                sell_t = meta.get('sell_threshold', 0.50)
                if probs[0] >= buy_t: signal = "BUY"
                elif probs[2] >= sell_t: signal = "SELL"
                else: signal = "HOLD"
                log.info(f"✓ Final Signal: {signal}")
        else:
            log.error(f"✗ Candle data format invalid. Columns: {raw_df.columns.tolist()}")
except Exception as e:
    log.error(f"✗ Live pipeline test error: {e}")

# 8. AGENT LOOP SIMULATION
log.info("\n=== 8. AGENT LOOP SIMULATION (5 Iterations) ===")
try:
    if api_ok and model_ok:
        for i in range(1, 6):
            # Fetch
            r = requests.get(f"{API_BASE}{working_endpoint}", timeout=5)
            data = r.json()
            if isinstance(data, dict): data = data.get('history') or data.get('data')
            
            df_iter = pd.DataFrame(data).tail(100) # Small window
            # Standardize
            for k, v in mapping.items():
                if k in df_iter.columns and v not in df_iter.columns: df_iter[v] = df_iter[k]
            if df_iter.shape[1] >= 6 and 'Close' not in df_iter.columns:
                df_iter.columns = ['Time', 'Open', 'High', 'Low', 'Close', 'Volume'] + list(df_iter.columns[6:])
                
            df_f = engineer_features(df_iter)
            X = df_f[feat_names].fillna(0).values.astype(np.float32)
            X_s = scaler.transform(X)
            p = model.predict_proba(X_s)[-1]
            
            log.info(f"Iteration {i}: Price={df_iter.iloc[-1]['Close']:.2f} | Features={len(df_f.columns)} "
                     f"| B={p[0]:.2f} H={p[1]:.2f} S={p[2]:.2f} | Dec={['BUY','HOLD','SELL'][np.argmax(p)]}")
            time.sleep(1)
except Exception as e:
    log.error(f"✗ Loop simulation error: {e}")

# 9. FINAL REPORT
log.info("\n" + "="*50)
log.info("=== 9. FINAL SYSTEM DIAGNOSTIC REPORT ===")
log.info(f"Model Load           : {'✓ OK' if model_ok else '✗ FAILED'}")
log.info(f"Feature Pipeline     : {'✓ OK' if feat_ok else '✗ FAILED'}")
log.info(f"Backtest Logic       : {'✓ OK' if 'res' in locals() else '✗ FAILED'}")
log.info(f"API Connectivity     : {'✓ OK' if api_ok else '✗ FAILED'} ({working_endpoint})")
log.info(f"Prediction Pipeline  : {'✓ OK' if 'probs' in locals() else '✗ FAILED'}")
log.info(f"Agent Loop Stability : {'✓ OK' if i == 5 else '✗ FAILED'}")
log.info("="*50)

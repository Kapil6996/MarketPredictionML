import os
import sys
import time
import json
import math
import logging
import warnings
from collections import deque
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    import joblib
except ImportError:
    joblib = None

# --- CONFIG ---
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger("agent")

# Env Vars
API_URL = os.getenv("API_URL", "https://algotrading.sanyamchhabra.in")
TEAM_API_KEY = os.getenv("TEAM_API_KEY", "")

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "trading_model.joblib")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.joblib")
FEATURE_NAMES_PATH = os.path.join(BASE_DIR, "models", "feature_names.json")

if not TEAM_API_KEY:
    logger.error("TEAM_API_KEY environment variable is missing!")
    sys.exit(1)

# --- API CLIENT ---
def build_session():
    s = requests.Session()
    retry = Retry(total=5, backoff_factor=1, status_forcelist=[500, 502, 503, 504])
    s.mount("http://", HTTPAdapter(max_retries=retry))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"X-API-Key": TEAM_API_KEY})
    return s

_session = build_session()

def api_call(method, endpoint, params=None, json_data=None):
    url = f"{API_URL}{endpoint}"
    try:
        r = _session.request(method, url, params=params, json=json_data, timeout=10)
        if r.status_code in (200, 201): return r.json()
    except Exception as e:
        logger.error("API Error %s: %s", endpoint, e)
    return None

def get_history(limit=200):
    data = api_call("GET", "/api/history", params={"limit": limit})
    if isinstance(data, list): return data
    if isinstance(data, dict): return data.get("history") or data.get("data") or []
    return []

# --- FEATURE ENGINEERING (Inlined Logic) ---
def compute_features(df):
    out = df.copy()
    c = out['Close'].values.astype(float)
    o = out['Open'].values.astype(float)
    h = out['High'].values.astype(float)
    l = out['Low'].values.astype(float)
    v = out['Volume'].values.astype(float)
    
    def _div(a, b, fill=0.0): return np.where(b != 0, a / b, fill)
    
    lret = np.diff(np.log(np.maximum(c, 1e-10)), prepend=0)
    out['log_return'] = lret
    out['price_accel'] = lret - pd.Series(lret).shift(1).fillna(0).values
    
    for lag in [1, 3, 5, 10]:
        out[f'close_lag_{lag}'] = pd.Series(c).shift(lag).values
        out[f'return_lag_{lag}'] = pd.Series(lret).shift(lag).values
        out[f'volume_lag_{lag}'] = pd.Series(v).shift(lag).values
        out[f'roc_{lag}'] = _div(c - pd.Series(c).shift(lag).values, np.abs(pd.Series(c).shift(lag).values))
        
    for w in [5, 10, 20, 60]:
        rm, rs = pd.Series(c).rolling(w).mean().values, pd.Series(c).rolling(w).std().values
        out[f'roll_mean_{w}'], out[f'roll_std_{w}'] = rm, rs
        out[f'price_vs_mean_{w}'] = _div(c - rm, rm)

    for w in [20, 30, 60]:
        rm, rs = pd.Series(c).rolling(w).mean().values, pd.Series(c).rolling(w).std().values
        out[f'zscore_{w}'] = _div(c - rm, rs)

    delta = np.diff(c, prepend=c[0])
    g, ls = np.where(delta > 0, delta, 0.0), np.where(delta < 0, -delta, 0.0)
    ag = pd.Series(g).ewm(com=13, adjust=False).mean().values
    al = pd.Series(ls).ewm(com=13, adjust=False).mean().values
    out['rsi_14'] = 100.0 - (100.0 / (1.0 + _div(ag, al, fill=100.0)))
    
    e12, e26 = pd.Series(c).ewm(span=12).mean(), pd.Series(c).ewm(span=26).mean()
    ml = e12 - e26
    ms = ml.ewm(span=9).mean()
    out['macd_line'], out['macd_signal'], out['macd_hist'] = ml.values, ms.values, (ml - ms).values
    out['macd_norm'] = _div(ml - ms, np.abs(e26))
    
    tr = np.maximum(h - l, np.maximum(np.abs(h - pd.Series(c).shift(1).fillna(c[0]).values), np.abs(l - pd.Series(c).shift(1).fillna(c[0]).values)))
    atr = pd.Series(tr).ewm(span=14).mean().values
    out['atr_14'], out['atr_pct'] = atr, _div(atr, c)
    v5, v20 = pd.Series(c).rolling(5).std().values, pd.Series(c).rolling(20).std().values
    out['rolling_vol_5'], out['rolling_vol_20'] = v5, v20
    out['vol_ratio_5_20'] = _div(v5, v20)
    out['vol_zscore'] = _div(atr - pd.Series(atr).rolling(10).mean().values, pd.Series(atr).rolling(10).std().values)
    
    out['vol_ratio_10'] = _div(v, pd.Series(v).rolling(10).mean().values)
    out['vol_ratio_20'] = _div(v, pd.Series(v).rolling(20).mean().values)
    out['volume_change'], out['volume_log'] = pd.Series(v).pct_change().fillna(0).values, np.log1p(v)
    obv = np.cumsum(v * np.sign(np.diff(c, prepend=c[0])))
    out['obv_slope'], out['obv_slope_norm'] = pd.Series(obv).diff(5).fillna(0).values, _div(pd.Series(obv).diff(5).values, pd.Series(obv).rolling(20).std().values)
    out['vol_price_div'] = _div(out['vol_ratio_10'].values, 1.0 + np.abs(pd.Series(c).pct_change(5).fillna(0).values) * 100.0)
    
    bm, bs = pd.Series(c).rolling(20).mean().values, pd.Series(c).rolling(20).std().values
    bw = (bm + 2*bs) - (bm - 2*bs)
    out['bb_pct'], out['bb_width_norm'] = _div(c - (bm - 2*bs), bw), _div(bw, bm)
    out['bb_squeeze'] = (bw < pd.Series(bw).rolling(20).mean().values).astype(float)
    tp = (h + l + c) / 3.0
    vsum, vden = pd.Series(tp * v).rolling(30).sum().values, pd.Series(v).rolling(30).sum().values
    vwap = _div(vsum, vden)
    out['price_vs_vwap'] = _div(c - vwap, vwap)
    
    for w in [5, 10, 20, 50]: out[f'sma_{w}'] = pd.Series(c).rolling(w).mean().values
    s5, s10, s20, s50 = out['sma_5'].values, out['sma_10'].values, out['sma_20'].values, out['sma_50'].values
    out['price_vs_sma20'], out['price_vs_sma50'] = _div(c - s20, s20), _div(c - s50, s50)
    out['sma5_vs_sma20'], out['sma10_vs_sma20'], out['sma20_vs_sma50'] = _div(s5 - s20, s20), _div(s10 - s20, s20), _div(s20 - s50, s50)
    
    cr = np.maximum(h - l, 1e-10)
    out['candle_body_pct'], out['upper_wick_pct'], out['lower_wick_pct'] = np.abs(c-o)/cr, (h - np.maximum(o,c))/cr, (np.minimum(o,c)-l)/cr
    out['bullish_candle'], out['gap_pct'], out['close_position'] = (c>o).astype(float), _div(o - pd.Series(c).shift(1).fillna(c[0]).values, pd.Series(c).shift(1).fillna(c[0]).values), _div(c-l, cr)
    out['regime_trend'] = ((s5>s20)&(s20>s50)).astype(float) - ((s5<s20)&(s20<s50)).astype(float)
    out['regime_chop'] = (out['vol_ratio_5_20'] < 0.8).astype(float)

    l14, h14 = pd.Series(l).rolling(14).min().values, pd.Series(h).rolling(14).max().values
    sk = _div(c-l14, h14-l14) * 100.0
    out['stoch_k'], out['stoch_d'], out['stoch_diff'] = sk, pd.Series(sk).rolling(3).mean().values, sk - pd.Series(sk).rolling(3).mean().values
    out['williams_r'] = _div(h14-c, h14-l14) * -100.0
    tp_ma20 = pd.Series(tp).rolling(20).mean().values
    tp_mad = pd.Series(tp).rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True).values
    out['cci_20'] = _div(tp - tp_ma20, 0.015 * tp_mad)
    for w in [10, 20]:
        out[f'pct_from_high_{w}'] = _div(c - pd.Series(h).rolling(w).max().values, pd.Series(h).rolling(w).max().values)
        out[f'pct_from_low_{w}'] = _div(c - pd.Series(l).rolling(w).min().values, pd.Series(l).rolling(w).min().values)
    
    return out

# --- AGENT CORE ---
class TradingAgent:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feat_names = []
        self.edge_buffer = deque(maxlen=5)
        self.price_buffer = deque(maxlen=5)
        self.last_trade_tick = -99
        self.tick_n = 0
        self._load_brain()

    def _load_brain(self):
        try:
            if not joblib: return
            self.model = joblib.load(MODEL_PATH)
            self.scaler = joblib.load(SCALER_PATH)
            with open(FEATURE_NAMES_PATH) as f:
                data = json.load(f)
                self.feat_names = data.get('feature_names', [])
            logger.info("Submission Brain Loaded: %d Features Ready", len(self.feat_names))
        except Exception as e:
            logger.error("Brain Failed: %s", e)

    def run(self):
        logger.info("Agent starting execution loop...")
        while True:
            try:
                start = time.time()
                self.tick_n += 1
                
                # 1. Fetch market data
                price_data = api_call("GET", "/api/price")
                portfolio = api_call("GET", "/api/portfolio")
                history = get_history(200)
                
                if not (price_data and portfolio and history):
                    time.sleep(5)
                    continue

                # 2. Convert to pandas DataFrame
                df = pd.DataFrame(history)
                # Standardize columns
                mapping = {'open':'Open','high':'High','low':'Low','close':'Close','volume':'Volume','price':'Close'}
                for k, v in mapping.items():
                    if k in df.columns and v not in df.columns: df[v] = df[k]
                
                if len(df) < 100:
                    pad = pd.concat([df.iloc[[0]]]*100, ignore_index=True)
                    df = pd.concat([pad, df], ignore_index=True)
                
                # 3. Compute features inline
                df_f = compute_features(df)
                last_row = df_f.tail(1)
                
                price = float(price_data.get('close', price_data.get('price', 0)))
                shares = int(portfolio.get('shares', 0))
                cash = float(portfolio.get('cash', 0))
                net_worth = float(portfolio.get('net_worth', cash))
                
                signal = "HOLD"
                if self.model and self.feat_names:
                    # 4 & 5. Align with feature_names and Scale
                    X = last_row[self.feat_names].fillna(0).values.astype(np.float32)
                    X_scaled = self.scaler.transform(X)
                    
                    # 6. Run predict_proba
                    probs = self.model.predict_proba(X_scaled)[0] # [Buy, Hold, Sell]
                    
                    # 7. Generate signal based on simplified logic
                    buy_prob, sell_prob = probs[0], probs[2]
                    edge = buy_prob - sell_prob
                    
                    self.edge_buffer.append(edge)
                    self.price_buffer.append(price)
                    
                    edge_avg = sum(self.edge_buffer) / len(self.edge_buffer)
                    burst = price - self.price_buffer[0] if len(self.price_buffer) == 5 else 0
                    
                    # Signaling
                    if burst > 0.035: signal = "BUY"
                    elif burst < -0.035: signal = "SELL"
                    elif edge_avg > 0.01: signal = "BUY"
                    elif edge_avg < -0.01: signal = "SELL"
                    
                    # Position control & Cooldown (anti-whipsaw)
                    if signal == "BUY" and (shares > 0 or self.tick_n - self.last_trade_tick < 5):
                        signal = "HOLD"
                    if signal == "SELL" and (shares == 0 or self.tick_n - self.last_trade_tick < 5):
                        signal = "HOLD"

                # 8. Execute trade via API
                if signal == "BUY" and cash > 100:
                    qty = math.floor((net_worth * 0.20) / price)
                    if qty > 0:
                        res = api_call("POST", "/api/buy", json_data={"quantity": int(qty)})
                        if res: 
                            self.last_trade_tick = self.tick_n
                            logger.info("▲ BUY %d @ %.2f", qty, price)
                elif signal == "SELL" and shares > 0:
                    res = api_call("POST", "/api/sell", json_data={"quantity": int(shares)})
                    if res: 
                        self.last_trade_tick = self.tick_n
                        logger.info("▼ SELL %d @ %.2f", shares, price)
                
                logger.info("Tick %d | Price %.2f | Sig %s | NW %.0f", self.tick_n, price, signal, net_worth)
                
                # 9. Loop (Poll interval 10s)
                elapsed = time.time() - start
                time.sleep(max(1, 10 - elapsed))
                
            except KeyboardInterrupt: break
            except Exception as e:
                logger.error("Tick Cycle Error: %s", e)
                time.sleep(5)

if __name__ == "__main__":
    TradingAgent().run()

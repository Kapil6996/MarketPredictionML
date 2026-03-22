"""
config.py — Central configuration for the Asset Alpha trading system.
API: https://algotrading.sanyamchhabra.in
"""
import os

# ── API ───────────────────────────────────────────────────────────────────────
API_BASE_URL = os.getenv("API_URL",      "https://algotrading.sanyamchhabra.in")
TEAM_API_KEY = os.getenv("TEAM_API_KEY", "YOUR_TEAM_API_KEY")
POLL_INTERVAL = 10   # seconds between ticks

# ── Capital Rules ─────────────────────────────────────────────────────────────
STARTING_CAPITAL      = 100_000.0
MAX_POSITION_FRACTION = 0.60
TRADE_FEE_RATE        = 0.001    # 0.1% per trade (one-way)
ROUND_TRIP_COST       = 2 * TRADE_FEE_RATE   # 0.2% total round-trip fee cost
CASH_DECAY_RATE       = 0.0002   # 0.02% per minute (live session only)

# ── Risk Management ───────────────────────────────────────────────────────────
STOP_LOSS_PCT         = 0.05     # 5% fixed fallback stop
TAKE_PROFIT_PCT       = 0.10     # 10% take-profit
MAX_DRAWDOWN_PCT      = 0.15     # 15% portfolio drawdown halt
TRAILING_STOP_PCT     = 0.05     # 5% trailing stop
STOP_ATR_MULTIPLIER   = 4.0      # ATR-based stop: entry - 4×ATR
STOP_COOLDOWN_TICKS   = 5        # Ticks to wait after stop-loss before re-buying
RISK_PER_TRADE        = 0.01     # Risk 1% of portfolio per trade
MIN_EDGE              = 0.003    # Minimum return edge needed after fees
MIN_EDGE_TO_TRADE     = 0.30     # Minimum score magnitude to act (filters noise)
HIGH_VOL_MULTIPLIER   = 1.50     # Vol ratio above this triggers 50% size reduction

# ── Signal Thresholds ─────────────────────────────────────────────────────────
BUY_THRESHOLD  =  0.15   # BUY  if model probability score > this
SELL_THRESHOLD = -0.15   # SELL if model probability score < this

# ── Paths ──────────────────────────────────────────────────────────────────────
TRAINING_CSV        = "data/asset_alpha_training.csv"
MODEL_PATH          = "models/trading_model.joblib"
SCALER_PATH         = "models/scaler.joblib"
FEATURE_NAMES_PATH  = "models/feature_names.json"
TRADE_LOG_PATH      = "data/trade_log.csv"
LOG_FILE            = "data/trade_log.csv"   # alias used by agent.py
LOG_LEVEL           = "INFO"

# ── Feature Windows ───────────────────────────────────────────────────────────
LAG_STEPS     = [1, 3, 5, 10]
ROLL_WINDOWS  = [5, 10, 20, 60]
RSI_PERIOD    = 14
MACD_FAST     = 12
MACD_SLOW     = 26
MACD_SIGNAL   = 9
ATR_PERIOD    = 14
ZSCORE_WINDOW = 30

# ── LightGBM hyperparameters ──────────────────────────────────────────────────
LGB_PARAMS = {
    "n_estimators":      800,
    "learning_rate":     0.03,
    "num_leaves":        127,
    "max_depth":         7,
    "min_child_samples": 40,
    "subsample":         0.80,
    "colsample_bytree":  0.75,   # feature_fraction
    "reg_alpha":         0.1,
    "reg_lambda":        0.1,
    "class_weight":      "balanced",
    "random_state":      42,
    "n_jobs":            -1,
    "verbose":           -1,
}
LGB_EARLY_STOP = 50

# ── Walk-forward validation ───────────────────────────────────────────────────
N_SPLITS       = 5
FORWARD_WINDOW = 15   # minutes ahead for label generation

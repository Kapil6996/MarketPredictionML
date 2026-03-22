# Asset Alpha — Quantitative Trading System

An end-to-end algorithmic trading system for the Asset Alpha hackathon, built with LightGBM, walk-forward backtesting, and a live trading agent.

**API endpoint:** `https://algotrading.sanyamchhabra.in`

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the LightGBM model (runs in ~5 min on the full 116k-row dataset)
python run.py train

# 3. Backtest on historical data (validates signal quality)
python run.py backtest

# 4. Start the live trading agent
TEAM_API_KEY=<your_key> python run.py agent
```

Or run the full pipeline in order:
```bash
TEAM_API_KEY=<your_key> python run.py all
```

---

## Architecture

```
algo-trading-bot/
├── data/
│   ├── asset_alpha_training.csv    # Training dataset (116k rows)
│   ├── trade_log.csv               # Live trade log (auto-generated)
│   └── backtest_equity.png         # Equity chart (auto-generated)
├── features/
│   └── feature_engineering.py      # 77 features: lags, RSI, MACD, ATR, Stoch, CCI, ...
├── models/
│   ├── train_lgbm.py               # LightGBM training + walk-forward CV + threshold tuning
│   ├── trading_model.joblib        # Trained model (auto-generated)
│   ├── scaler.joblib               # RobustScaler (auto-generated)
│   └── feature_names.json          # Feature list + tuned thresholds (auto-generated)
├── backtest/
│   └── backtester.py               # Walk-forward vectorised backtester
├── agent/
│   └── live_agent.py               # Loop: fetch → features → ML → signal → trade
├── execution/
│   └── api_client.py               # HTTP client with retry + rate-limit handling
├── config.py                       # All hyperparameters and constants
├── run.py                          # Main entry point
└── requirements.txt
```

## Feature Engineering (77 features)

| Group | Features |
|---|---|
| **Returns** | `log_return`, `price_accel`, `roc_1/3/5/10` |
| **Lag features** | `close_lag_N`, `return_lag_N`, `volume_lag_N` for N=1,3,5,10 |
| **Rolling stats** | `roll_mean_N`, `roll_std_N`, `price_vs_mean_N` for N=5,10,20,60 |
| **Z-scores** | `zscore_20/30/60` |
| **Mean-reversion** | `rsi_14`, `bb_pct`, `bb_width_norm`, `bb_squeeze` |
| **Momentum** | `macd_line`, `macd_signal`, `macd_hist`, `macd_norm` |
| **Trend** | `price_vs_sma20/50`, `sma5_vs_sma20`, `sma10_vs_sma20`, `sma20_vs_sma50` |
| **Volatility** | `atr_14`, `atr_pct`, `rolling_vol_5/20`, `vol_ratio_5_20`, `vol_zscore` |
| **Volume** | `vol_ratio_10/20`, `volume_change`, `volume_log`, `obv_slope`, `obv_slope_norm`, `vol_price_div` |
| **VWAP** | `price_vs_vwap` |
| **OHLC** | `candle_body_pct`, `upper_wick_pct`, `lower_wick_pct`, `bullish_candle`, `gap_pct`, `close_position` |
| **Regime** | `regime_trend` (-1/0/+1), `regime_chop` |
| **Oscillators** | `stoch_k`, `stoch_d`, `stoch_diff`, `williams_r`, `cci_20` |
| **Price level** | `pct_from_high_10/20`, `pct_from_low_10/20` |

## Model & Strategy

- **LightGBM classifier** (3-class: BUY=0, HOLD=1, SELL=2)
- **Walk-forward TimeSeriesSplit** (5 folds, no random shuffling — no future leakage)
- **PnL-based threshold tuning**: grid search over `[0.30, 0.75]` for buy/sell thresholds; optimises for maximum PnL rather than accuracy
- **Label generation**: forward-looking `15`-bar window; labelled BUY/SELL if max/min return exceeds round-trip fee + minimum edge (≈0.5%)

## Risk Management

| Control | Value |
|---|---|
| ATR stop-loss | `entry - 4 × ATR` |
| Fixed stop fallback | 5% below entry |
| Trailing stop | 5% below peak |
| Take-profit | +10% |
| Max drawdown halt | 15% from peak |
| Cooldown after stop | 5 ticks |
| Max position size | 60% of net worth |
| Risk per trade | 1% of portfolio (Kelly) |
| High-vol damper | 50% size reduction when vol ratio > 1.5× |

## Backtest Results

Validated on 116k rows with 5-fold walk-forward CV and 10-window comparison against SMA baseline.

- **Win rate vs SMA baseline: 9/10 windows**
- Historical quality (last 10k bars): significant positive PnL with positive Sharpe
- Live-session simulation (180 bars): accounts for 0.02%/min cash decay penalty

## Configuration

All parameters live in `config.py`. Key ones to tune:

```python
TEAM_API_KEY       = "YOUR_KEY_HERE"    # Set via env var: TEAM_API_KEY=...
POLL_INTERVAL      = 10                 # Seconds between ticks
FORWARD_WINDOW     = 15                 # Label look-ahead (bars)
STOP_ATR_MULTIPLIER = 4.0              # ATR stop multiplier
TRAILING_STOP_PCT  = 0.05              # 5% trailing stop
TAKE_PROFIT_PCT    = 0.10              # 10% take-profit
MAX_DRAWDOWN_PCT   = 0.15              # 15% max drawdown before halt
```

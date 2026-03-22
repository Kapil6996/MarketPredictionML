# Asset Alpha — Quantitative Trading System

An end-to-end algorithmic trading system for the Asset Alpha competition, built with LightGBM, modular strategy logic, and a live trading agent.

## Repository Structure

The project has been organized into a professional modular structure:

- **`main.py`**: The central entry point to start the trading agent.
- **`src/`**: Core logic package
    - **`agent.py`**: Trading agent lifecycle and loop management.
    - **`strategy.py`**: Multi-signal voting engine with regime detection.
    - **`features.py`**: 30+ technical indicator computations (RSI, MACD, etc.).
    - **`api_client.py`**: Robust HTTP client with retries and rate-limiting.
    - **`config.py`**: Configuration for hyperparameters, thresholds, and API settings.
    - **`risk_manager.py`**: Position sizing and stop-loss logic.
- **`scripts/`**: Utility scripts for the development pipeline.
    - **`train.py`**: ML model training with walk-forward CV.
    - **`backtest.py`**: Vectorized backtester for historical performance validation.
    - **`optimize.py`**: Hyperparameter optimization logic.
    - **`diagnostics/`**: Tools for system health checks and submission validation.
- **`models/`**: Stores trained model artifacts (`.joblib`, `.json`).
- **`notebooks/`**: Research and data exploration notebooks.
- **`data/`**: Directory for historical datasets and logs.

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Key
Set your API key as an environment variable:
```bash
# Windows (PowerShell)
$env:TEAM_API_KEY="your_api_key_here"

# Linux/Mac
export TEAM_API_KEY="your_api_key_here"
```

### 3. Run the Agent
```bash
python main.py
```

### 4. Training and Backtesting
Scripts are located in the `scripts/` directory:
```bash
python scripts/train.py
python scripts/backtest.py
```

---

## Key Features

- **Multi-Signal Voting**: Combines signals from Mean-Reversion, Momentum, and Volume-lead indicators.
- **Regime Filtering**: Dynamically adjusts strategy based on 'Trending' vs 'Choppy' market conditions.
- **Robust Execution**: Handles API rate limits (HTTP 429) and transient errors with exponential backoff.
- **Risk Control**: Integrated ATR-based stop-losses, trailing stops, and volume-based dampers.
- **ML Blend**: LightGBM classifier overlay (60/40 blend) for enhanced signal precision.

---

## Feature Engineering List
The system utilizes 30+ core features across multiple categories:
- **Momentum**: ROC (5/10/20), MACD Histogram, SMA Crosses.
- **Mean-Reversion**: Z-scores (20/30/60), Bollinger Bands, RSI, VWAP deviation.
- **Volatility**: ATR, Volume Ratios, Rolling Volatility.
- **Microstructure**: Candle Body/Wick ratios, Bullish/Bearish Engulfing.
- **Regime**: Trend index, Chop detection.

---

## Performance Notes
- **Win Rate vs SMA Baseline**: Validated with 5-fold walk-forward cross-validation.
- **Execution Speed**: Loop polling interval defaults to 10 seconds (configurable in `config.py`).

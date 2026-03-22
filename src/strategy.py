"""
strategy.py
Multi-signal voting layer with regime filter and optional ML model overlay.

Signal flow:
  raw features
    → Group A: Mean-Reversion votes  (active in sideways/choppy regimes)
    → Group B: Momentum votes         (active in trending regimes)
    → Group C: Volume-lead votes      (always active)
    → Group D: OHLC Microstructure    (always active)
    → weighted score aggregation
    → [optional] LightGBM blend
    → minimum edge filter (score < 0.3 → HOLD to avoid fee-losing trades)
    → (action, confidence)
"""

import os
import json
import logging
import numpy as np

import config

logger = logging.getLogger(__name__)

# ── Model loading (optional — falls back to signal-only if not trained yet) ───
_model         = None
_scaler        = None
_feature_names = None


def _load_model():
    global _model, _scaler, _feature_names
    try:
        import joblib
        if os.path.exists(config.MODEL_PATH) and os.path.exists(config.SCALER_PATH):
            _model  = joblib.load(config.MODEL_PATH)
            _scaler = joblib.load(config.SCALER_PATH)
            with open(config.FEATURE_NAMES_PATH) as f:
                _feature_names = json.load(f)
            logger.info("ML model loaded (%s)", config.MODEL_PATH)
    except Exception as exc:
        logger.warning("ML model not loaded: %s — running signal-only mode", exc)


_load_model()


# ── Signal engine ─────────────────────────────────────────────────────────────

class SignalEngine:
    """
    Each signal appends a vote (+1 BUY, -1 SELL) and a weight to two lists.
    The final score = weighted_mean(votes).
    """

    def evaluate(self, features: dict) -> tuple:
        """
        Returns (action: str, confidence: float).
        action ∈ {'buy', 'sell', 'hold'}, confidence ∈ [0, 1].
        """
        if not features:
            return 'hold', 0.0

        votes   = []
        weights = []

        regime_trend = features.get('regime_trend', 0)   # -1 / 0 / 1
        regime_chop  = features.get('regime_chop', 0)    # 0 / 1

        # ── Group A: Mean-Reversion ───────────────────────────────────────────
        # Only activate in sideways / choppy regimes; suppress in strong trends
        if regime_trend == 0 or regime_chop:

            z30  = features.get('zscore_30', 0.0)
            z60  = features.get('zscore_60', 0.0)
            rsi  = features.get('rsi_14', 50.0)
            bb   = features.get('bb_pct', 0.5)
            vwap = features.get('price_vs_vwap', 0.0)

            # Z-score extremes (strongest mean-reversion signal)
            if z30 < -1.8 and z60 < -1.5:
                votes.append(1);  weights.append(2.5)
            elif z30 > 1.8 and z60 > 1.5:
                votes.append(-1); weights.append(2.5)
            elif z30 < -1.3:
                votes.append(1);  weights.append(1.2)
            elif z30 > 1.3:
                votes.append(-1); weights.append(1.2)

            # RSI overbought / oversold
            if rsi < 28:
                votes.append(1);  weights.append(1.8)
            elif rsi < 35:
                votes.append(1);  weights.append(1.0)
            elif rsi > 72:
                votes.append(-1); weights.append(1.8)
            elif rsi > 65:
                votes.append(-1); weights.append(1.0)

            # Bollinger Band touch
            if bb < 0.05:
                votes.append(1);  weights.append(1.2)
            elif bb > 0.95:
                votes.append(-1); weights.append(1.2)

            # VWAP deviation
            if vwap < -0.012:
                votes.append(1);  weights.append(1.0)
            elif vwap > 0.020:
                votes.append(-1); weights.append(0.8)

        # ── Group B: Momentum ─────────────────────────────────────────────────
        # Only activate in trending regimes to avoid SMA whipsaws in chop
        if abs(regime_trend) > 0:

            roc10     = features.get('roc_10', 0.0)
            roc5      = features.get('roc_5', 0.0)
            macd_hist = features.get('macd_hist', 0.0)
            sma_cross = features.get('sma5_vs_sma20', 0.0)
            sma_trend = features.get('sma20_vs_sma50', 0.0)

            if regime_trend > 0:   # Uptrend: buy pullbacks and continuations
                if roc10 > 0.008 and macd_hist > 0:
                    votes.append(1);  weights.append(1.5)
                if sma_cross > 0.003 and sma_trend > 0:
                    votes.append(1);  weights.append(1.0)
                if roc5 > 0.005:
                    votes.append(1);  weights.append(0.8)

            else:                   # Downtrend: sell signals are stronger
                if roc10 < -0.008:
                    votes.append(-1); weights.append(2.0)
                if macd_hist < 0 and sma_cross < -0.003:
                    votes.append(-1); weights.append(1.5)
                if roc5 < -0.005:
                    votes.append(-1); weights.append(1.0)

        # ── Group C: Volume-lead signals (always active) ──────────────────────
        vol_ratio = features.get('vol_ratio_10', 1.0)
        roc5      = features.get('roc_5', 0.0)
        obv_slope = features.get('obv_slope', 0.0)
        vol_div   = features.get('vol_price_div', 0.0)

        if vol_ratio > 1.8:
            if roc5 >= 0 or obv_slope > 0:
                votes.append(1);  weights.append(1.5)  # surge + up = accumulation
            else:
                votes.append(-1); weights.append(1.0)  # surge + down = distribution
        elif vol_ratio > 1.4:
            if obv_slope > 0:
                votes.append(1);  weights.append(0.8)
            elif obv_slope < 0:
                votes.append(-1); weights.append(0.8)

        # OBV directional drift (slow but reliable)
        if obv_slope > 0:
            votes.append(1);  weights.append(0.5)
        elif obv_slope < 0:
            votes.append(-1); weights.append(0.5)

        # Volume-price divergence: silent accumulation signal
        if vol_div > 1.5 and roc5 <= 0.002:
            votes.append(1);  weights.append(0.7)

        # ── Group D: OHLC Microstructure (always active) ──────────────────────
        lower_wick = features.get('lower_wick_pct', 0.0)
        upper_wick = features.get('upper_wick_pct', 0.0)
        bullish    = features.get('bullish_candle', 0.0)
        body_pct   = features.get('candle_body_pct', 0.5)

        # Hammer candle: long lower wick + small body + bullish close
        if lower_wick > 0.45 and body_pct < 0.35 and bullish == 1:
            votes.append(1);  weights.append(1.0)

        # Shooting star: long upper wick + small body + bearish close
        if upper_wick > 0.45 and body_pct < 0.35 and bullish == 0:
            votes.append(-1); weights.append(1.0)

        # Strong bullish engulfing proxy
        if bullish == 1 and body_pct > 0.70:
            votes.append(1);  weights.append(0.6)
        elif bullish == 0 and body_pct > 0.70:
            votes.append(-1); weights.append(0.6)

        # ── Aggregate weighted score ──────────────────────────────────────────
        if not votes:
            return 'hold', 0.0

        total_weight = sum(weights)
        score = sum(v * w for v, w in zip(votes, weights)) / total_weight

        # ── ML model blend (60% ML / 40% statistical if model available) ──────
        if _model is not None and _feature_names is not None:
            try:
                feat_vec = np.array(
                    [features.get(f, 0.0) for f in _feature_names], dtype=np.float32
                ).reshape(1, -1)
                if _scaler is not None:
                    feat_vec = _scaler.transform(feat_vec)

                proba    = _model.predict_proba(feat_vec)[0]   # [BUY, HOLD, SELL]
                ml_score = float(proba[0]) - float(proba[2])   # BUY prob - SELL prob

                # Blend: keep 40% statistical weight, 60% ML weight
                score = 0.40 * score + 0.60 * ml_score

            except Exception as exc:
                logger.debug("ML inference error: %s", exc)

        # ── Minimum edge filter — must beat 0.3 score to avoid trivial trades ─
        abs_score = abs(score)
        if abs_score < config.MIN_EDGE_TO_TRADE:
            return 'hold', abs_score

        action     = 'buy' if score > 0 else 'sell'
        confidence = min(abs_score, 1.0)
        return action, confidence


# ── Singleton ─────────────────────────────────────────────────────────────────
_engine = SignalEngine()


def decide(features: dict, portfolio: dict) -> tuple:
    """
    Public interface called by agent.py every tick.

    Returns (action: str, confidence: float)
      action ∈ {'buy', 'sell', 'hold'}
      confidence ∈ [0.0, 1.0]
    """
    shares = int(portfolio.get('shares', 0))
    cash   = float(portfolio.get('cash', 0.0))

    # Hard safety: cannot trade without data
    if not features:
        return 'hold', 0.0

    # Downtrend + holding position + sharp drop → force exit
    regime_trend = features.get('regime_trend', 0)
    if shares > 0 and regime_trend < 0:
        roc10 = features.get('roc_10', 0.0)
        if roc10 < -0.02:
            logger.debug("Forced sell: downtrend + roc10=%.3f", roc10)
            return 'sell', 0.95

    action, confidence = _engine.evaluate(features)

    # Guard: cannot sell what we don't own
    if action == 'sell' and shares == 0:
        return 'hold', 0.0

    # Guard: cannot buy without meaningful cash
    if action == 'buy' and cash < 100:
        return 'hold', 0.0

    return action, confidence

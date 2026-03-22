"""
risk_manager.py
Position sizing and portfolio protection for the live trading agent.

Key design decisions:
  - ATR-based (not fixed %) stop-loss  → avoids noise-triggered exits
  - Volatility-adjusted Kelly sizing    → smaller bets in choppy markets
  - Trailing stop                       → locks in gains on momentum moves
  - Max-drawdown kill switch            → prevents catastrophic loss
  - Cash-decay urgency                  → never idle >3 ticks
"""

import math
import logging
import config

logger = logging.getLogger(__name__)


class RiskManager:
    def __init__(self):
        self.peak_net_worth  = config.STARTING_CAPITAL
        self.entry_price     = None       # price when current position was opened
        self.entry_atr       = None       # ATR at time of entry (for dynamic stop)
        self.peak_price_held = None       # highest price seen since entry (trailing stop)
        self.ticks_idle      = 0          # ticks elapsed without a position
        self.trading_halted  = False      # True when drawdown kill switch is active
        self.cooldown_until  = 0          # tick number until which buying is blocked
        self.current_tick    = 0          # monotonic tick counter

    # ── State updates ──────────────────────────────────────────────────────────

    def update(self, net_worth: float, shares: int, current_price: float):
        """Call once per tick before any decisions are made."""
        self.peak_net_worth = max(self.peak_net_worth, net_worth)
        self.current_tick += 1

        if shares > 0:
            self.ticks_idle = 0
            if self.peak_price_held is None:
                self.peak_price_held = current_price
            else:
                self.peak_price_held = max(self.peak_price_held, current_price)
        else:
            self.ticks_idle     += 1
            self.peak_price_held = None
            self.entry_price     = None
            self.entry_atr       = None

        # Portfolio-level drawdown check
        drawdown = (self.peak_net_worth - net_worth) / self.peak_net_worth
        if drawdown >= config.MAX_DRAWDOWN_PCT:
            if not self.trading_halted:
                logger.warning(
                    "MAX DRAWDOWN %.1f%% reached — halting new buys", drawdown * 100
                )
            self.trading_halted = True
        elif self.trading_halted and drawdown < config.MAX_DRAWDOWN_PCT * 0.75:
            # Resume trading only after partial recovery
            logger.info("Drawdown recovered to %.1f%% — resuming trading", drawdown * 100)
            self.trading_halted = False

    # ── Exit logic ────────────────────────────────────────────────────────────

    def check_exit_signals(
        self,
        shares: int,
        current_price: float,
        atr: float = None,
    ) -> bool:
        """
        Returns True if the position should be exited immediately.
        Checks (in order): stop-loss → trailing stop → take-profit.
        """
        if shares == 0 or self.entry_price is None:
            return False

        entry = self.entry_price

        # 1. ATR-based stop-loss (preferred) or fixed-pct fallback
        if atr and atr > 0:
            stop_price = entry - config.STOP_ATR_MULTIPLIER * atr
        else:
            stop_price = entry * (1.0 - config.STOP_LOSS_PCT)

        if current_price <= stop_price:
            logger.info(
                "STOP-LOSS @ %.4f  (entry=%.4f  stop=%.4f)",
                current_price, entry, stop_price,
            )
            return True

        # 2. Trailing stop — 3% below highest price since entry
        if self.peak_price_held is not None:
            trail_price = self.peak_price_held * (1.0 - config.TRAILING_STOP_PCT)
            if current_price <= trail_price:
                logger.info(
                    "TRAILING STOP @ %.4f  (peak=%.4f  trail=%.4f)",
                    current_price, self.peak_price_held, trail_price,
                )
                return True

        # 3. Take-profit
        gain = (current_price - entry) / entry
        if gain >= config.TAKE_PROFIT_PCT:
            logger.info("TAKE-PROFIT @ %.4f  (+%.2f%%)", current_price, gain * 100)
            return True

        return False

    # ── Sizing ────────────────────────────────────────────────────────────────

    def size_buy(
        self,
        price:       float,
        net_worth:   float,
        cash:        float,
        atr:         float = None,
        vol_ratio:   float = 1.0,
        confidence:  float = 1.0,
    ) -> int:
        """
        Returns the number of whole shares to buy.

        Sizing logic:
          risk_budget  = 1% of net_worth × confidence × urgency
          atr_qty      = floor(risk_budget / atr)        (how many shares risks 1%)
          hard_cap_qty = floor(60% of net_worth / price) (competition max position)
          final        = min(atr_qty, hard_cap_qty) × vol_adjustment
        """
        if self.trading_halted or cash < price or self.current_tick < self.cooldown_until:
            return 0

        # Hard position cap (competition rule: max 60% of net worth)
        max_dollars = min(net_worth * config.MAX_POSITION_FRACTION, cash * 0.99)

        # Volatility adjustment — reduce size when vol is spiking
        if vol_ratio > config.HIGH_VOL_MULTIPLIER:
            vol_adj = 0.50
        elif vol_ratio > 1.20:
            vol_adj = 0.75
        else:
            vol_adj = 1.00

        # Cash-decay urgency: more aggressive after 3 idle ticks
        urgency = min(1.0 + self.ticks_idle * 0.06, 1.40) if self.ticks_idle > 3 else 1.0

        # ATR-based Kelly sizing
        if atr and atr > 0:
            risk_budget = net_worth * 0.01 * confidence * urgency
            atr_qty     = math.floor(risk_budget / atr)
        else:
            # Fallback: deploy 35% of available cash
            atr_qty = math.floor((cash * 0.35) / price)

        max_qty   = math.floor(max_dollars / price)
        final_qty = math.floor(min(atr_qty, max_qty) * vol_adj)

        return max(0, final_qty)

    def size_sell(self, shares: int, partial: bool = False) -> int:
        """Full exit by default; 50% partial exit if requested."""
        if shares <= 0:
            return 0
        return max(1, shares // 2) if partial else shares

    # ── Position lifecycle ────────────────────────────────────────────────────

    def set_entry(self, price: float, atr: float = None):
        """Record entry price and ATR when a buy is executed."""
        self.entry_price     = price
        self.entry_atr       = atr
        self.peak_price_held = price

    def clear_entry(self):
        """Reset position tracking after a full sell."""
        self.entry_price     = None
        self.entry_atr       = None
        self.peak_price_held = None

    def trigger_cooldown(self):
        """Block buying for STOP_COOLDOWN_TICKS after a stop-loss exit."""
        self.cooldown_until = self.current_tick + config.STOP_COOLDOWN_TICKS
        self.clear_entry()

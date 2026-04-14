"""
pnl_analyzer.py
===============
Post-simulation analytics: P&L decomposition and adverse selection detection.

THE FUNDAMENTAL P&L IDENTITY FOR MARKET MAKERS
================================================
A market maker's total P&L = Spread Capture − Adverse Selection Loss + Inventory PnL

1. SPREAD CAPTURE
   Every time the MM's resting bid is hit or ask is lifted, they earn
   approximately half the spread (the "realized half-spread"):
     - Resting ask hit: price - mid > 0 (sold above mid)
     - Resting bid hit: mid - price > 0 (bought below mid)

2. ADVERSE SELECTION LOSS
   After a trade, if the price moves against the MM's inventory:
     - MM just bought → price falls → inventory loses value
     - MM just sold → price rises → MM missed gains, position is short
   This loss is UNAVOIDABLE if informed trading is sufficiently intense.
   The GM (Glosten-Milgrom) model proves the optimal spread is exactly
   the adverse selection cost per trade.

3. INVENTORY P&L
   If the MM accumulates inventory due to one-sided flow, and the price
   drifts, the mark-to-market value of that inventory fluctuates.

KEY INSIGHT: MM PROFITABILITY CONDITION
-----------------------------------------
The MM is profitable when:
  Expected spread capture per trade > Expected adverse selection per trade

In the Glosten-Milgrom model, informed traders cause the mid-price to move
by exactly the amount needed to make the MM break-even. The market maker
learns: every informed trade reveals information, so the expected price move
equals exactly the MM's spread.

When informed trading intensity (λ_informed) is high relative to noise
(λ_noise), the expected adverse selection exceeds spread capture, and the
MM will lose money — eventually exiting the market.

This is why markets become illiquid when uncertainty is high: rational
market makers widen spreads or stop quoting entirely.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional

from src.simulation_runner import SimulationResults


class PnLAnalyzer:
    """
    Analyzes market maker P&L from simulation results.

    Parameters
    ----------
    results : SimulationResults
        Output from SimulationRunner.run().
    """

    def __init__(self, results: SimulationResults):
        self.results = results
        self.df = results.to_dataframe()

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------

    def summary_stats(self) -> Dict:
        """
        Compute key statistics about the simulation.

        Returns dict with:
          - final_pnl: Mark-to-market PnL at end of simulation
          - peak_pnl, trough_pnl: Max and min PnL reached
          - max_inventory: Largest absolute inventory position
          - avg_spread: Time-averaged bid-ask spread
          - spread_capture: Total gross spread earned on MM trades
          - adverse_selection: Total adverse selection loss
          - info_ratio: Fraction of total flow that was informed
          - sharpe_pnl: Sharpe ratio of PnL changes (PnL "returns")
        """
        pnl = self.df["pnl"].values
        inv = self.df["inventory"].values
        spr = self.df["spread"].values

        pnl_changes = np.diff(pnl)
        sharpe = (pnl_changes.mean() / pnl_changes.std() * np.sqrt(252)
                  if pnl_changes.std() > 0 else 0.0)

        attr = self.results.pnl_attribution or {}

        n_noise    = self.results.n_noise_orders
        n_informed = self.results.n_informed_orders
        total_flow = n_noise + n_informed
        info_ratio = n_informed / total_flow if total_flow > 0 else 0.0

        return {
            "final_pnl"         : round(float(pnl[-1]), 2),
            "peak_pnl"          : round(float(pnl.max()), 2),
            "trough_pnl"        : round(float(pnl.min()), 2),
            "max_inventory"     : int(np.abs(inv).max()),
            "avg_spread"        : round(float(spr.mean()), 4),
            "spread_capture"    : attr.get("total_spread_capture", 0),
            "adverse_selection" : attr.get("total_adverse_selection", 0),
            "n_mm_trades"       : attr.get("n_mm_trades", 0),
            "n_noise_orders"    : n_noise,
            "n_informed_orders" : n_informed,
            "info_ratio"        : round(info_ratio, 3),
            "sharpe_pnl"        : round(sharpe, 3),
            "profitable"        : bool(pnl[-1] > 0),
        }

    # ------------------------------------------------------------------
    # Adverse selection detection
    # ------------------------------------------------------------------

    def identify_adverse_selection_events(
        self,
        lookahead: int = 5,
        threshold: float = 0.02,
    ) -> pd.DataFrame:
        """
        Identify individual trades where the MM suffered significant adverse
        selection (large price move against MM's position after the trade).

        A trade is flagged as an adverse selection event if:
          |mid_price_move_in_next_lookahead_steps| > threshold * trade_price

        Parameters
        ----------
        lookahead : int
            Steps forward to measure price impact.
        threshold : float
            Fraction of trade price: 0.02 = 2% adverse move required to flag.

        Returns
        -------
        pd.DataFrame of flagged events with columns:
          timestamp, trade_price, mid_at_trade, future_mid,
          price_impact_pct, quantity, mm_side, informed_counterparty
        """
        if not self.results.mm_trades:
            return pd.DataFrame()

        mid_prices = self.results.mid_price_history
        rows = []

        for trade in self.results.mm_trades:
            t = trade.timestamp
            if t >= len(mid_prices):
                continue

            t_future = min(t + lookahead, len(mid_prices) - 1)
            mid_now  = mid_prices[t]
            mid_then = mid_prices[t_future]
            move     = mid_then - mid_now

            # Determine if move was adverse to MM
            if trade.mm_was_buyer():
                adverse_move = -move   # adverse if price fell
                mm_side = "BOUGHT"
            elif trade.mm_was_seller():
                adverse_move = move    # adverse if price rose
                mm_side = "SOLD"
            else:
                continue

            impact_pct = abs(move) / trade.price if trade.price > 0 else 0

            if adverse_move > 0 and impact_pct >= threshold:
                rows.append({
                    "timestamp"            : t,
                    "trade_price"          : round(trade.price, 4),
                    "mid_at_trade"         : round(mid_now, 4),
                    "future_mid"           : round(mid_then, 4),
                    "price_impact_pct"     : round(impact_pct * 100, 3),
                    "quantity"             : trade.quantity,
                    "mm_side"              : mm_side,
                    "informed_counterparty": (trade.aggressor_type.value == "INFORMED"),
                    "adverse_loss_est"     : round(adverse_move * trade.quantity, 4),
                })

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Rolling profitability
    # ------------------------------------------------------------------

    def compute_rolling_profitability(self, window: int = 50) -> pd.Series:
        """
        Rolling window P&L change: how much was earned in each window.

        Useful for detecting when the MM started losing (e.g., informed
        traders arrived in a cluster and overwhelmed spread capture).
        """
        pnl = self.df["pnl"]
        return pnl.diff(window).fillna(0)

    def print_summary(self) -> None:
        """Print a formatted summary of simulation analytics."""
        stats = self.summary_stats()
        print(f"\n  P&L Summary:")
        print(f"  {'Final P&L':.<35} ${stats['final_pnl']:+.2f}")
        print(f"  {'Peak P&L':.<35} ${stats['peak_pnl']:+.2f}")
        print(f"  {'Trough P&L':.<35} ${stats['trough_pnl']:+.2f}")
        print(f"  {'Spread Capture':.<35} ${stats['spread_capture']:+.2f}")
        print(f"  {'Adverse Selection Loss':.<35} ${stats['adverse_selection']:+.2f}")
        print(f"  {'Max Abs Inventory':.<35} {stats['max_inventory']} units")
        print(f"  {'Avg Bid-Ask Spread':.<35} ${stats['avg_spread']:.4f}")
        print(f"  {'Informed Order Fraction':.<35} {stats['info_ratio']:.1%}")
        print(f"  {'P&L Sharpe (annualized)':.<35} {stats['sharpe_pnl']:.3f}")
        print(f"  {'MM Profitable?':.<35} {'YES' if stats['profitable'] else 'NO'}")

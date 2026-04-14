"""
visualizer/plots.py
===================
All charts for the LOB simulator.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Dict, List, Optional

warnings.filterwarnings("ignore")


class LOBVisualizer:
    """Static plotting methods for limit order book simulation results."""

    # Consistent color palette
    COLORS = {
        "mid"      : "#2196F3",
        "true"     : "#F44336",
        "pnl"      : "#4CAF50",
        "pnl_neg"  : "#F44336",
        "spread"   : "#FF9800",
        "inv_pos"  : "#4CAF50",
        "inv_neg"  : "#F44336",
        "spread_cap": "#2196F3",
        "adv_sel"  : "#F44336",
        "noise"    : "#9C27B0",
        "informed" : "#FF5722",
    }

    # ------------------------------------------------------------------
    # Chart 1: Price history with true value
    # ------------------------------------------------------------------

    @staticmethod
    def plot_price_and_true_value(
        results,
        save_path: str,
    ) -> None:
        """
        Plot mid-price vs true value over time.

        The gap between mid and true value is what informed traders exploit.
        When the lines converge, information has been incorporated into prices
        — this is 'price discovery.'
        """
        df = results.to_dataframe()
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        fig.suptitle("Price Discovery: Mid-Price vs True Value", fontsize=14, fontweight="bold")

        # Panel 1: Price vs true value
        ax1 = axes[0]
        ax1.plot(df["step"], df["mid_price"],  color=LOBVisualizer.COLORS["mid"],  lw=1.5, label="Mid-Price (observed)")
        ax1.plot(df["step"], df["true_price"], color=LOBVisualizer.COLORS["true"], lw=1.5, label="True Value V_t", alpha=0.8, ls="--")
        ax1.fill_between(df["step"], df["mid_price"], df["true_price"],
                          alpha=0.15, color=LOBVisualizer.COLORS["informed"],
                          label="Information gap (adverse selection zone)")
        ax1.set_ylabel("Price ($)")
        ax1.set_title("Mid-price vs. True Fundamental Value")
        ax1.legend(loc="best", fontsize=9)
        ax1.grid(alpha=0.3)

        # Panel 2: Spread over time
        ax2 = axes[1]
        ax2.plot(df["step"], df["spread"], color=LOBVisualizer.COLORS["spread"], lw=1.0)
        ax2.axhline(df["spread"].mean(), color="black", ls="--", lw=1, label=f"Avg spread ${df['spread'].mean():.4f}")
        ax2.set_xlabel("Simulation Step")
        ax2.set_ylabel("Bid-Ask Spread ($)")
        ax2.set_title("Bid-Ask Spread Over Time")
        ax2.legend(fontsize=9)
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")

    # ------------------------------------------------------------------
    # Chart 2: MM inventory and P&L
    # ------------------------------------------------------------------

    @staticmethod
    def plot_mm_inventory_and_pnl(
        results,
        save_path: str,
    ) -> None:
        """
        Three-panel chart: inventory, cumulative P&L, and P&L decomposition.
        """
        df = results.to_dataframe()
        attr = results.pnl_attribution or {}
        cfg  = results.config

        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        title_suffix = f"(informed_rate={cfg.informed_arrival_rate:.1f})" if cfg else ""
        fig.suptitle(f"Market Maker Performance {title_suffix}", fontsize=14, fontweight="bold")

        # Panel 1: Inventory
        ax1 = axes[0]
        inv = df["inventory"].values
        colors = [LOBVisualizer.COLORS["inv_pos"] if v >= 0 else LOBVisualizer.COLORS["inv_neg"] for v in inv]
        ax1.bar(df["step"], inv, color=colors, alpha=0.7, width=1.0)
        ax1.axhline(0, color="black", lw=0.8)
        if cfg:
            ax1.axhline( cfg.max_inventory, color="red",   ls="--", lw=1, alpha=0.5, label=f"Max inventory ±{cfg.max_inventory}")
            ax1.axhline(-cfg.max_inventory, color="red",   ls="--", lw=1, alpha=0.5)
        ax1.set_ylabel("Inventory (units)")
        ax1.set_title("Market Maker Inventory")
        ax1.legend(fontsize=9)
        ax1.grid(alpha=0.3, axis="y")

        # Panel 2: Cumulative P&L
        ax2 = axes[1]
        pnl = df["pnl"].values
        pnl_color = LOBVisualizer.COLORS["pnl"] if pnl[-1] >= 0 else LOBVisualizer.COLORS["pnl_neg"]
        ax2.plot(df["step"], pnl, color=pnl_color, lw=2)
        ax2.fill_between(df["step"], 0, pnl, alpha=0.2, color=pnl_color)
        ax2.axhline(0, color="black", lw=1)
        ax2.set_ylabel("Mark-to-Market P&L ($)")
        ax2.set_title(f"Cumulative P&L (Final: ${pnl[-1]:+.2f})")
        ax2.grid(alpha=0.3)

        # Panel 3: P&L decomposition (cumulative spread vs adv sel)
        ax3 = axes[2]
        # Build cumulative versions per-trade
        if results.mm_trades:
            mid_px   = results.mid_price_history
            cum_spread = []
            cum_adv   = []
            ts_list   = []
            running_spread = 0.0
            running_adv    = 0.0
            for t in results.mm_trades:
                spread_val = t.spread_captured()
                running_spread += spread_val

                t_idx = t.timestamp
                t_future = min(t_idx + 5, len(mid_px) - 1)
                if t_idx < len(mid_px) and t_future < len(mid_px):
                    move = mid_px[t_future] - mid_px[t_idx]
                    if t.mm_was_buyer():
                        running_adv += move * t.quantity
                    elif t.mm_was_seller():
                        running_adv -= move * t.quantity

                ts_list.append(t_idx)
                cum_spread.append(running_spread)
                cum_adv.append(running_adv)

            if ts_list:
                ax3.plot(ts_list, cum_spread, color=LOBVisualizer.COLORS["spread_cap"], lw=2, label="Cumulative spread capture")
                ax3.plot(ts_list, cum_adv,    color=LOBVisualizer.COLORS["adv_sel"],   lw=2, label="Adverse selection P&L impact", ls="--")
                ax3.axhline(0, color="black", lw=0.8)
                ax3.legend(fontsize=9)
                ax3.grid(alpha=0.3)

        ax3.set_xlabel("Simulation Step")
        ax3.set_ylabel("Cumulative ($)")
        sc  = attr.get("total_spread_capture", 0)
        adv = attr.get("total_adverse_selection", 0)
        ax3.set_title(f"Spread Capture vs Adverse Selection  |  SC=${sc:+.2f}  AS=${adv:+.2f}")

        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")

    # ------------------------------------------------------------------
    # Chart 3: P&L decomposition waterfall
    # ------------------------------------------------------------------

    @staticmethod
    def plot_pnl_decomposition(
        results,
        save_path: str,
    ) -> None:
        """
        Waterfall chart: spread capture → adverse selection → net P&L.
        Visualizes how much gross spread was earned and how much was consumed
        by adverse selection.
        """
        attr = results.pnl_attribution or {}
        cfg  = results.config

        spread_val = attr.get("total_spread_capture", 0)
        adv_val    = attr.get("total_adverse_selection", 0)  # positive = loss
        net_val    = results.final_pnl

        categories  = ["Spread\nCapture", "Adverse\nSelection\nLoss", "Net P&L\n(Mark-to-Market)"]
        values      = [spread_val, -abs(adv_val), net_val]
        colors      = [
            LOBVisualizer.COLORS["spread_cap"],
            LOBVisualizer.COLORS["adv_sel"],
            LOBVisualizer.COLORS["pnl"] if net_val >= 0 else LOBVisualizer.COLORS["pnl_neg"],
        ]

        fig, ax = plt.subplots(figsize=(8, 6))
        info_rate = cfg.informed_arrival_rate if cfg else "?"
        ax.set_title(
            f"P&L Decomposition: Spread Capture vs Adverse Selection\n"
            f"(informed_rate={info_rate})",
            fontsize=13, fontweight="bold"
        )

        bars = ax.bar(categories, values, color=colors, alpha=0.85, edgecolor="white", linewidth=1.5)

        # Annotate bars
        for bar, val in zip(bars, values):
            y_pos = bar.get_height() + (0.5 if val >= 0 else -1.5)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"${val:+.2f}",
                ha="center", va="bottom" if val >= 0 else "top",
                fontsize=12, fontweight="bold"
            )

        ax.axhline(0, color="black", lw=1)
        ax.set_ylabel("Dollar P&L ($)")
        ax.grid(axis="y", alpha=0.3)

        # Add annotation
        if abs(spread_val) > 0:
            pct_retained = net_val / spread_val * 100 if spread_val > 0 else 0
            ax.annotate(
                f"Net = {pct_retained:.0f}% of spread captured",
                xy=(0.5, 0.02), xycoords="axes fraction",
                ha="center", fontsize=10, style="italic",
                color="gray"
            )

        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")

    # ------------------------------------------------------------------
    # Chart 4: Spread over time
    # ------------------------------------------------------------------

    @staticmethod
    def plot_spread_over_time(
        results_list: list,
        labels:       list,
        save_path:    str,
    ) -> None:
        """
        Compare bid-ask spread evolution across multiple simulation runs.
        Used to show how informed trading affects spread dynamics.
        """
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.set_title("Bid-Ask Spread: Low vs High Informed Trading", fontsize=13, fontweight="bold")

        palette = ["#2196F3", "#F44336", "#4CAF50", "#FF9800"]
        for results, label, color in zip(results_list, labels, palette):
            df = results.to_dataframe()
            # Smooth spread with rolling mean
            smooth = pd.Series(df["spread"].values).rolling(10, min_periods=1).mean()
            ax.plot(df["step"], smooth, color=color, lw=2, label=label)

        ax.set_xlabel("Simulation Step")
        ax.set_ylabel("Bid-Ask Spread ($)")
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")

    # ------------------------------------------------------------------
    # Chart 5: Order book snapshot
    # ------------------------------------------------------------------

    @staticmethod
    def plot_order_book_snapshot(
        bid_depth: list,
        ask_depth: list,
        mid_price: float,
        title:     str,
        save_path: str,
    ) -> None:
        """
        Visualize the order book depth at a single point in time.

        Bid side (blue bars pointing left), ask side (red bars pointing right).
        Bar length = quantity at that price level.
        """
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.set_title(title, fontsize=13, fontweight="bold")

        if bid_depth:
            bid_prices = [p for p, _ in bid_depth]
            bid_qtys   = [q for _, q in bid_depth]
            ax.barh(bid_prices, [-q for q in bid_qtys],
                    color=LOBVisualizer.COLORS["spread_cap"], alpha=0.7,
                    label="Bids (buy orders)")

        if ask_depth:
            ask_prices = [p for p, _ in ask_depth]
            ask_qtys   = [q for _, q in ask_depth]
            ax.barh(ask_prices, ask_qtys,
                    color=LOBVisualizer.COLORS["adv_sel"], alpha=0.7,
                    label="Asks (sell orders)")

        ax.axhline(mid_price, color="black", ls="--", lw=1.5, label=f"Mid: ${mid_price:.2f}")
        ax.axvline(0, color="black", lw=1)
        ax.set_xlabel("← Bid Quantity   |   Ask Quantity →")
        ax.set_ylabel("Price ($)")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")

    # ------------------------------------------------------------------
    # Chart 6: Sensitivity analysis
    # ------------------------------------------------------------------

    @staticmethod
    def plot_sensitivity_analysis(
        sensitivity_df: pd.DataFrame,
        save_path:      str,
    ) -> None:
        """
        Plot MM final P&L and P&L components as a function of informed
        trading intensity. Shows the break-even point clearly.
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(
            "Market Maker Profitability vs Informed Trading Intensity",
            fontsize=13, fontweight="bold"
        )

        x = sensitivity_df["param_value"].values

        # Panel 1: Final P&L
        ax1 = axes[0]
        pnl = sensitivity_df["final_pnl"].values
        colors = [LOBVisualizer.COLORS["pnl"] if p >= 0 else LOBVisualizer.COLORS["pnl_neg"] for p in pnl]
        ax1.bar(range(len(x)), pnl, color=colors, alpha=0.85)
        ax1.axhline(0, color="black", lw=1.5, ls="--")
        ax1.set_xticks(range(len(x)))
        ax1.set_xticklabels([f"{v:.1f}" for v in x], fontsize=9)
        ax1.set_xlabel("Informed Arrival Rate (λ_informed)")
        ax1.set_ylabel("Final Mark-to-Market P&L ($)")
        ax1.set_title("Final P&L by Informed Trading Rate")
        ax1.grid(axis="y", alpha=0.3)

        # Find break-even
        if len(pnl) > 1:
            for i in range(len(pnl) - 1):
                if pnl[i] * pnl[i+1] < 0:  # sign change
                    breakeven = x[i] + (x[i+1] - x[i]) * abs(pnl[i]) / (abs(pnl[i]) + abs(pnl[i+1]))
                    ax1.axvline(
                        i + abs(pnl[i]) / (abs(pnl[i]) + abs(pnl[i+1])),
                        color="orange", lw=2, ls=":", label=f"Break-even ≈ {breakeven:.2f}"
                    )
                    ax1.legend(fontsize=9)
                    break

        # Panel 2: Spread capture vs adverse selection
        ax2 = axes[1]
        sc  = sensitivity_df["spread_capture"].values
        adv = sensitivity_df["adverse_selection"].values

        ax2.plot(x, sc,   color=LOBVisualizer.COLORS["spread_cap"], lw=2, marker="o", ms=5, label="Spread Capture")
        ax2.plot(x, -adv, color=LOBVisualizer.COLORS["adv_sel"],   lw=2, marker="s", ms=5, label="Adverse Selection Loss")
        ax2.axhline(0, color="black", lw=0.8)

        # Fill region where MM profits
        ax2.fill_between(x, sc, -adv, where=(sc > -adv),
                          alpha=0.15, color=LOBVisualizer.COLORS["pnl"], label="MM Profitable zone")
        ax2.fill_between(x, sc, -adv, where=(sc <= -adv),
                          alpha=0.15, color=LOBVisualizer.COLORS["pnl_neg"], label="MM Unprofitable zone")

        ax2.set_xlabel("Informed Arrival Rate (λ_informed)")
        ax2.set_ylabel("Cumulative Dollar Amount ($)")
        ax2.set_title("Spread Capture vs Adverse Selection")
        ax2.legend(fontsize=9)
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")

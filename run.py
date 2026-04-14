"""
run.py
======
Three experiments demonstrating market maker profitability vs adverse selection.

WHAT THIS SCRIPT DOES
======================
We simulate a limit order book where:
  - A market maker (MM) continuously posts bid/ask quotes
  - Noise traders arrive randomly (uninformed, provide MM's profit)
  - Informed traders arrive with private information (cause MM's losses)

The central question:
  At what level of informed trading does the market maker stop being profitable?

This is the core result of the Glosten-Milgrom (1985) model:
  The bid-ask spread is entirely determined by adverse selection risk.
  The MM earns exactly zero profit in equilibrium — spread = adverse selection cost.

In practice, with finite inventory capacity and Poisson arrivals, the MM earns
positive expected profit when informed flow is low, and loses when it's high.

THREE EXPERIMENTS
==================

EXPERIMENT 1: Low Informed Trading (λ_informed = 0.5)
  The market maker profits. Noise traders dominate, providing consistent
  spread capture opportunities. The MM's inventory reverts toward zero.
  Conclusion: viable market making environment.

EXPERIMENT 2: High Informed Trading (λ_informed = 3.0)
  The market maker loses. Informed traders systematically trade against the
  MM's inventory, causing adverse selection losses that exceed spread capture.
  Conclusion: toxic flow — MM should widen spread or stop quoting.

EXPERIMENT 3: Sensitivity Sweep (λ_informed from 0.1 to 5.0)
  We vary informed arrival rate and find the BREAK-EVEN point where MM P&L
  crosses from positive to negative. This is the key insight: market making
  has a structural threshold above which it is unviable at current spreads.

Usage:
    python run.py

Outputs:
    outputs/charts/  — all visualization charts
    outputs/reports/ — not generated for LOB (analysis is visual/tabular)
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

from src.simulation_runner  import SimulationConfig, SimulationRunner
from analytics.pnl_analyzer import PnLAnalyzer
from visualizer.plots       import LOBVisualizer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHARTS_DIR  = os.path.join("outputs", "charts")
REPORTS_DIR = os.path.join("outputs", "reports")
os.makedirs(CHARTS_DIR,  exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# Base simulation parameters (shared across experiments)
BASE_CONFIG = dict(
    n_steps               = 1000,
    seed                  = 42,
    noise_arrival_rate    = 10.0,
    initial_price         = 100.0,
    true_price_volatility = 0.001,
    base_spread_ticks     = 3,
    max_inventory         = 20,
    inventory_skew        = 0.015,
    quote_size            = 5,
    tick_size             = 0.01,
)


# ---------------------------------------------------------------------------
# Experiment 1: Low informed trading → MM profitable
# ---------------------------------------------------------------------------

def experiment1_low_informed() -> None:
    print("\n" + "=" * 65)
    print("[Experiment 1] LOW Informed Trading (λ_informed = 0.5)")
    print("  Prediction: Market maker PROFITABLE — noise dominates")
    print("=" * 65)

    config = SimulationConfig(**BASE_CONFIG, informed_arrival_rate=0.5)
    runner = SimulationRunner(config)
    results = runner.run(verbose=True)

    analyzer = PnLAnalyzer(results)
    stats = analyzer.summary_stats()

    print(f"\n  RESULTS:")
    print(f"  {'Informed order fraction':.<40} {stats['info_ratio']:.1%}")
    print(f"  {'Spread capture':.<40} ${stats['spread_capture']:+.2f}")
    print(f"  {'Adverse selection loss':.<40} ${stats['adverse_selection']:+.2f}")
    print(f"  {'Final mark-to-market P&L':.<40} ${stats['final_pnl']:+.2f}")
    print(f"  {'Profitable?':.<40} {'✓ YES' if stats['profitable'] else '✗ NO'}")

    # Charts
    prefix = os.path.join(CHARTS_DIR, "exp1_low_informed")
    LOBVisualizer.plot_price_and_true_value(results, f"{prefix}_price.png")
    LOBVisualizer.plot_mm_inventory_and_pnl(results, f"{prefix}_mm_pnl.png")
    LOBVisualizer.plot_pnl_decomposition(results,    f"{prefix}_decomp.png")

    # Adverse selection events
    ae = analyzer.identify_adverse_selection_events(lookahead=5, threshold=0.01)
    print(f"\n  Adverse selection events (>1% price move against MM): {len(ae)}")
    if not ae.empty:
        print(f"  Sample events:")
        print(ae.head(3).to_string(index=False))

    return results


# ---------------------------------------------------------------------------
# Experiment 2: High informed trading → MM unprofitable
# ---------------------------------------------------------------------------

def experiment2_high_informed() -> None:
    print("\n" + "=" * 65)
    print("[Experiment 2] HIGH Informed Trading (λ_informed = 3.0)")
    print("  Prediction: Market maker UNPROFITABLE — adverse selection dominates")
    print("=" * 65)

    config = SimulationConfig(**BASE_CONFIG, informed_arrival_rate=3.0)
    runner = SimulationRunner(config)
    results = runner.run(verbose=True)

    analyzer = PnLAnalyzer(results)
    stats = analyzer.summary_stats()

    print(f"\n  RESULTS:")
    print(f"  {'Informed order fraction':.<40} {stats['info_ratio']:.1%}")
    print(f"  {'Spread capture':.<40} ${stats['spread_capture']:+.2f}")
    print(f"  {'Adverse selection loss':.<40} ${stats['adverse_selection']:+.2f}")
    print(f"  {'Final mark-to-market P&L':.<40} ${stats['final_pnl']:+.2f}")
    print(f"  {'Profitable?':.<40} {'✓ YES' if stats['profitable'] else '✗ NO'}")

    print(f"\n  INTERPRETATION:")
    print(f"  With {stats['info_ratio']:.1%} of flow being informed, the MM cannot")
    print(f"  earn enough spread to cover adverse selection losses.")
    print(f"  In a real market, spreads would WIDEN until the MM breaks even.")
    print(f"  This is the Glosten-Milgrom: spread = adverse selection cost result.")

    # Charts
    prefix = os.path.join(CHARTS_DIR, "exp2_high_informed")
    LOBVisualizer.plot_price_and_true_value(results, f"{prefix}_price.png")
    LOBVisualizer.plot_mm_inventory_and_pnl(results, f"{prefix}_mm_pnl.png")
    LOBVisualizer.plot_pnl_decomposition(results,    f"{prefix}_decomp.png")

    return results


# ---------------------------------------------------------------------------
# Experiment 3: Sensitivity sweep
# ---------------------------------------------------------------------------

def experiment3_sensitivity() -> None:
    print("\n" + "=" * 65)
    print("[Experiment 3] Sensitivity Sweep: Break-Even Informed Rate")
    print("  Sweeping λ_informed from 0.1 to 5.0 in 12 steps")
    print("=" * 65)

    param_values = [0.1, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]

    config = SimulationConfig(**BASE_CONFIG)
    runner = SimulationRunner(config)

    print("\n  Running parameter sweep (this may take a moment)...")
    sens_df = runner.run_sensitivity_analysis(
        param_values = param_values,
        param_name   = "informed_arrival_rate",
        verbose      = False,
    )

    # Print results table
    print(f"\n  SENSITIVITY TABLE:")
    print(f"  {'λ_informed':>12} {'Final P&L':>12} {'Spread Cap.':>12} "
          f"{'Adv. Sel.':>12} {'MM Trades':>10} {'Informed%':>10}")
    print(f"  {'-'*70}")

    for _, row in sens_df.iterrows():
        total_flow   = row["n_noise_orders"] + row["n_informed_orders"]
        informed_pct = row["n_informed_orders"] / total_flow * 100 if total_flow > 0 else 0
        profitable   = "✓" if row["final_pnl"] > 0 else "✗"
        print(
            f"  {row['param_value']:>12.1f} "
            f"  {row['final_pnl']:>+10.2f} "
            f"  {row['spread_capture']:>+10.2f} "
            f"  {row['adverse_selection']:>+10.2f} "
            f"  {int(row['n_mm_trades']):>10} "
            f"  {informed_pct:>9.1f}%  {profitable}"
        )

    # Find break-even
    pnl_vals = sens_df["final_pnl"].values
    param_vals = sens_df["param_value"].values
    breakeven = None
    for i in range(len(pnl_vals) - 1):
        if pnl_vals[i] > 0 >= pnl_vals[i + 1]:
            # Linear interpolation
            t = pnl_vals[i] / (pnl_vals[i] - pnl_vals[i + 1])
            breakeven = param_vals[i] + t * (param_vals[i + 1] - param_vals[i])
            break

    print(f"\n  {'-'*70}")
    if breakeven is not None:
        print(f"\n  BREAK-EVEN POINT: λ_informed ≈ {breakeven:.2f}")
        print(f"  At this informed arrival rate (with λ_noise = {BASE_CONFIG['noise_arrival_rate']:.1f}),")
        print(f"  the market maker earns zero expected profit.")
        print(f"  Informed fraction at break-even: "
              f"≈ {breakeven / (BASE_CONFIG['noise_arrival_rate'] + breakeven):.1%}")
        print(f"\n  KEY INSIGHT:")
        print(f"  The MM is viable only when informed orders are a small fraction")
        print(f"  of total flow. When information arrives faster, the MM must either:")
        print(f"    1. Widen the spread (reducing fill rate, possibly losing MM role)")
        print(f"    2. Reduce quote size (limiting inventory risk)")
        print(f"    3. Exit the market (rational response to unviable economics)")
    else:
        print(f"\n  NOTE: No clear break-even found in tested range.")

    # Save chart
    LOBVisualizer.plot_sensitivity_analysis(
        sens_df,
        save_path=os.path.join(CHARTS_DIR, "exp3_sensitivity.png"),
    )

    return sens_df


# ---------------------------------------------------------------------------
# Comparison: Overlay spread history
# ---------------------------------------------------------------------------

def experiment_comparison(res1, res2) -> None:
    """Plot spread comparison between low and high informed trading."""
    LOBVisualizer.plot_spread_over_time(
        results_list = [res1, res2],
        labels       = ["Low informed (λ=0.5)", "High informed (λ=3.0)"],
        save_path    = os.path.join(CHARTS_DIR, "spread_comparison.png"),
    )


# ---------------------------------------------------------------------------
# Educational notes
# ---------------------------------------------------------------------------

def print_educational_notes() -> None:
    print("\n" + "="*65)
    print("KEY FINDINGS AND MICROSTRUCTURE THEORY")
    print("="*65)
    print("""
THE GLOSTEN-MILGROM MODEL (1985)
=================================
Key insight: In a market with informed and uninformed traders, the
market maker's optimal bid-ask spread exactly equals the expected
adverse selection cost per trade.

If the probability a given trade is informed is π, and the information
advantage of informed traders is |V - price|, then:

    Spread* = 2π × E[|V - price|]

As π rises (more informed traders), spreads MUST widen or the market
maker exits. This is why events with high information uncertainty
(earnings, Fed announcements) produce wider spreads.

IMPLICATIONS FOR REAL MARKETS
===============================
1. EARNINGS ANNOUNCEMENTS: Spreads widen dramatically before earnings
   because every order might be from someone who read the financials
   early. MM adverse selection risk spikes.

2. DARK POOLS: Large institutional investors route to dark pools
   because exchanges are "toxic" — too much informed flow. Dark pools
   have less price discovery but better execution for uninformed flow.

3. HFT MARKET MAKERS: Modern electronic market makers use ultra-fast
   cancellation to reduce adverse selection: if a news event happens,
   they cancel all quotes before informed traders can trade against them.
   This reduces adverse selection risk, allowing tighter spreads.

4. PAYMENT FOR ORDER FLOW (PFOF): Retail brokers sell their order flow
   to wholesalers because retail flow is almost entirely uninformed.
   The wholesaler profits by quoting tight spreads to noise traders
   while avoiding the informed flow that goes to exchanges.

WHAT YOU'VE BUILT
==================
A complete LOB simulator that demonstrates:
  - Price-time priority matching engine (exchange core)
  - Adverse selection as the fundamental MM risk
  - Inventory skewing as a risk management tool
  - The break-even informed fraction for profitability
  - Why spreads endogenously widen with informed trading

This is the analytical foundation for:
  - High-frequency trading research
  - Market microstructure modeling
  - Exchange design (tick sizes, fee structures)
  - Optimal execution and VWAP strategies
""")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print("  LIMIT ORDER BOOK SIMULATOR: ADVERSE SELECTION ANALYSIS")
    print("=" * 65)
    print(f"  Model    : Glosten-Milgrom inspired MM simulation")
    print(f"  Steps    : {BASE_CONFIG['n_steps']} per experiment")
    print(f"  Noise λ  : {BASE_CONFIG['noise_arrival_rate']}")
    print(f"  Tick size: ${BASE_CONFIG['tick_size']}")
    print(f"  MM spread: {BASE_CONFIG['base_spread_ticks']} ticks half-spread")

    results1 = experiment1_low_informed()
    results2 = experiment2_high_informed()
    sens_df  = experiment3_sensitivity()

    experiment_comparison(results1, results2)
    print_educational_notes()

    print("\n" + "="*65)
    print(f"  Done. Charts saved to: {CHARTS_DIR}/")
    print("="*65)


if __name__ == "__main__":
    main()

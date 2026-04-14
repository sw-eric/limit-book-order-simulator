"""
simulation_runner.py
====================
Orchestrates the complete limit order book simulation.

SIMULATION LOOP
================
Each time step (representing one "clock tick" at the exchange):

  1. MARKET MAKER REQUOTES
     The MM cancels its previous bid/ask quotes and posts fresh ones.
     Requoting happens at the START of each step, before incoming orders.
     This mimics how real HFT market makers continuously refresh their quotes.

  2. TRUE PRICE STEPS
     The unobserved fundamental value V_t evolves via geometric random walk.
     Informed traders observe this; noise traders do not.

  3. INCOMING ORDER FLOW ARRIVES
     Poisson-distributed noise and informed orders arrive and are shuffled
     (random arrival order within each step). Each order is processed by
     the matching engine.

  4. TRADE ATTRIBUTION
     For each executed trade involving the MM, update cash and inventory.

  5. RECORD STATE
     Log mid-price, true price, MM inventory, MM PnL for this step.

KEY DESIGN DECISIONS
---------------------
- MM orders are submitted FIRST each step (they rest in book before incoming
  flow). This is the correct model: market makers provide standing liquidity,
  and flow traders arrive to take that liquidity.

- Lookahead prevention: the MM uses only the book state at the START of the
  step when setting quotes. It cannot see the orders that will arrive later
  in that same step.

- The simulation starts with a "warm-up" period where only the book is
  established (the MM posts initial quotes, some noise orders arrive to
  create a realistic order book state before analysis begins).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional

from src.order       import Order, Trade, Side, OrderType, TraderType
from src.order_book  import OrderBook
from src.matching_engine    import MatchingEngine
from src.order_flow_simulator import OrderFlowSimulator
from src.market_maker import MarketMaker


class SimulationConfig:
    """
    Configuration bundle for one simulation run.

    Parameters
    ----------
    n_steps : int
        Number of simulation steps to run (100 = ~100 "clock ticks").
    seed : int
        Random seed for full reproducibility.
    noise_arrival_rate : float
        Average noise orders per step.
    informed_arrival_rate : float
        Average informed orders per step. This is THE key parameter.
    initial_price : float
        Starting price.
    true_price_volatility : float
        Per-step volatility of the true price geometric random walk.
    base_spread_ticks : int
        MM's half-spread width. 2 ticks = 1 tick on each side of mid.
    max_inventory : int
        MM's soft inventory cap before it stops quoting one side.
    inventory_skew : float
        Aggressiveness of inventory-based quote lean.
    quote_size : int
        Units per side per step for MM quotes.
    tick_size : float
        Minimum price increment.
    """
    def __init__(
        self,
        n_steps:               int   = 500,
        seed:                  int   = 42,
        noise_arrival_rate:    float = 10.0,
        informed_arrival_rate: float = 0.5,
        initial_price:         float = 100.0,
        true_price_volatility: float = 0.003,
        base_spread_ticks:     int   = 2,
        max_inventory:         int   = 50,
        inventory_skew:        float = 0.005,
        quote_size:            int   = 10,
        tick_size:             float = 0.01,
    ):
        self.n_steps               = n_steps
        self.seed                  = seed
        self.noise_arrival_rate    = noise_arrival_rate
        self.informed_arrival_rate = informed_arrival_rate
        self.initial_price         = initial_price
        self.true_price_volatility = true_price_volatility
        self.base_spread_ticks     = base_spread_ticks
        self.max_inventory         = max_inventory
        self.inventory_skew        = inventory_skew
        self.quote_size            = quote_size
        self.tick_size             = tick_size


class SimulationResults:
    """Container for all outputs of a simulation run."""

    def __init__(self):
        self.mid_price_history:     List[float] = []
        self.true_price_history:    List[float] = []
        self.spread_history:        List[float] = []
        self.inventory_history:     List[int]   = []
        self.pnl_history:           List[float] = []
        self.mm_trades:             List[Trade] = []
        self.all_trades:            List[Trade] = []
        self.config:   Optional[SimulationConfig] = None
        self.pnl_attribution: Optional[Dict]     = None
        self.final_pnl: float = 0.0
        self.n_noise_orders: int = 0
        self.n_informed_orders: int = 0

    def to_dataframe(self) -> pd.DataFrame:
        """Convert time-series history to a tidy DataFrame."""
        n = min(
            len(self.mid_price_history),
            len(self.true_price_history),
            len(self.spread_history),
            len(self.inventory_history),
            len(self.pnl_history),
        )
        return pd.DataFrame({
            "step"         : list(range(n)),
            "mid_price"    : self.mid_price_history[:n],
            "true_price"   : self.true_price_history[:n],
            "spread"       : self.spread_history[:n],
            "inventory"    : self.inventory_history[:n],
            "pnl"          : self.pnl_history[:n],
        })


class SimulationRunner:
    """
    Runs the complete LOB simulation.

    Parameters
    ----------
    config : SimulationConfig
    """

    def __init__(self, config: SimulationConfig):
        self.config = config

    def run(self, verbose: bool = True) -> SimulationResults:
        """
        Execute the simulation for config.n_steps steps.

        Returns SimulationResults with full history and P&L attribution.
        """
        cfg = self.config
        results = SimulationResults()
        results.config = cfg

        # Initialize components
        book    = OrderBook(tick_size=cfg.tick_size)
        engine  = MatchingEngine(book)
        flow_sim = OrderFlowSimulator(
            seed                  = cfg.seed,
            noise_arrival_rate    = cfg.noise_arrival_rate,
            informed_arrival_rate = cfg.informed_arrival_rate,
            initial_price         = cfg.initial_price,
            true_price_volatility = cfg.true_price_volatility,
            tick_size             = cfg.tick_size,
        )
        mm = MarketMaker(
            initial_cash      = 10_000.0,
            initial_inventory = 0,
            max_inventory     = cfg.max_inventory,
            base_spread_ticks = cfg.base_spread_ticks,
            inventory_skew    = cfg.inventory_skew,
            quote_size        = cfg.quote_size,
            tick_size         = cfg.tick_size,
        )

        # ----------------------------------------------------------------
        # Warm-up: seed the book with some initial noise orders
        # so the MM has a realistic spread to quote around
        # ----------------------------------------------------------------
        current_mid = cfg.initial_price
        for warm_step in range(20):
            flow_sim.step_true_price()
            init_orders = flow_sim.generate_orders_for_step(
                current_mid, flow_sim.current_true_price, warm_step
            )
            for order in init_orders[:5]:   # only a few orders to establish book
                if order.order_type == OrderType.LIMIT:
                    engine.process_limit_order(order, warm_step)
            mid = book.get_mid_price()
            if mid is not None:
                current_mid = mid

        if verbose:
            print(f"    Warm-up complete. Initial mid: ${current_mid:.2f}")

        # ----------------------------------------------------------------
        # Main simulation loop
        # ----------------------------------------------------------------
        all_mm_trades: List[Trade] = []

        for step in range(cfg.n_steps):
            # --- Step 1: MM requotes ---
            mid = book.get_mid_price()
            if mid is None:
                mid = current_mid

            imbalance = book.get_book_imbalance(levels=3)
            best_bid  = book.get_best_bid()
            best_ask  = book.get_best_ask()
            new_mm_orders, ids_to_cancel = mm.prepare_new_quotes(
                mid, imbalance, best_bid, best_ask
            )

            # Cancel old quotes
            for oid in ids_to_cancel:
                engine.cancel_order(oid)

            # Submit new MM quotes and record their IDs
            mm_bid_id = None
            mm_ask_id = None
            for order in new_mm_orders:
                trades = engine.process_limit_order(order, step)
                if order.side == Side.BID:
                    mm_bid_id = order.order_id
                elif order.side == Side.ASK:
                    mm_ask_id = order.order_id
                # Handle immediate fills of MM quotes (rare but possible)
                for t in trades:
                    if t.involves_market_maker():
                        mm.update_on_trade(t)
                        all_mm_trades.append(t)

            mm.register_order_ids(mm_bid_id, mm_ask_id)

            # --- Step 2: True price steps ---
            flow_sim.step_true_price()
            current_true = flow_sim.current_true_price

            # --- Step 3: Incoming order flow ---
            mid = book.get_mid_price() or current_mid
            incoming_orders = flow_sim.generate_orders_for_step(
                mid, current_true, step
            )

            step_all_trades: List[Trade] = []
            for order in incoming_orders:
                if order.order_type == OrderType.LIMIT:
                    trades = engine.process_limit_order(order, step)
                else:
                    trades = engine.process_market_order(order, step)

                step_all_trades.extend(trades)

                # Update MM on any fills
                for t in trades:
                    if t.involves_market_maker():
                        mm.update_on_trade(t)
                        all_mm_trades.append(t)

            results.all_trades.extend(step_all_trades)

            # --- Step 4: Record state ---
            mid = book.get_mid_price()
            if mid is not None:
                current_mid = mid

            spread = book.get_bid_ask_spread() or (cfg.base_spread_ticks * 2 * cfg.tick_size)
            pnl    = mm.record_step(current_mid)

            results.mid_price_history.append(current_mid)
            results.true_price_history.append(current_true)
            results.spread_history.append(spread)
            results.inventory_history.append(mm.inventory)
            results.pnl_history.append(pnl)

        # ----------------------------------------------------------------
        # Post-simulation analysis
        # ----------------------------------------------------------------
        results.mm_trades    = all_mm_trades
        results.final_pnl    = results.pnl_history[-1] if results.pnl_history else 0.0

        sim_stats = flow_sim.get_stats()
        results.n_noise_orders    = sim_stats["total_noise_orders"]
        results.n_informed_orders = sim_stats["total_informed_orders"]

        # P&L decomposition
        results.pnl_attribution = mm.compute_pnl_attribution(
            mm_trades     = all_mm_trades,
            price_history = results.mid_price_history,
            lookahead     = 5,
        )

        if verbose:
            self._print_summary(results)

        return results

    def run_sensitivity_analysis(
        self,
        param_values: List[float],
        param_name:   str = "informed_arrival_rate",
        verbose:      bool = False,
    ) -> pd.DataFrame:
        """
        Sweep a parameter and collect MM final P&L for each value.

        Parameters
        ----------
        param_values : list of float
            Values to test.
        param_name : str
            Must be an attribute of SimulationConfig.

        Returns
        -------
        pd.DataFrame with columns: param_value, final_pnl, spread_capture,
                                   adverse_selection, n_mm_trades
        """
        rows = []
        for val in param_values:
            # Create a copy of config with modified parameter
            cfg_dict = {
                "n_steps"              : self.config.n_steps,
                "seed"                 : self.config.seed,
                "noise_arrival_rate"   : self.config.noise_arrival_rate,
                "informed_arrival_rate": self.config.informed_arrival_rate,
                "initial_price"        : self.config.initial_price,
                "true_price_volatility": self.config.true_price_volatility,
                "base_spread_ticks"    : self.config.base_spread_ticks,
                "max_inventory"        : self.config.max_inventory,
                "inventory_skew"       : self.config.inventory_skew,
                "quote_size"           : self.config.quote_size,
                "tick_size"            : self.config.tick_size,
            }
            cfg_dict[param_name] = val
            cfg = SimulationConfig(**cfg_dict)

            runner  = SimulationRunner(cfg)
            results = runner.run(verbose=verbose)

            attr = results.pnl_attribution or {}
            rows.append({
                "param_value"        : val,
                "final_pnl"          : results.final_pnl,
                "spread_capture"     : attr.get("total_spread_capture", 0),
                "adverse_selection"  : attr.get("total_adverse_selection", 0),
                "n_mm_trades"        : attr.get("n_mm_trades", 0),
                "n_noise_orders"     : results.n_noise_orders,
                "n_informed_orders"  : results.n_informed_orders,
            })

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def _print_summary(self, results: SimulationResults) -> None:
        cfg  = results.config
        attr = results.pnl_attribution or {}

        print(f"\n    Steps completed    : {cfg.n_steps}")
        print(f"    Noise orders       : {results.n_noise_orders}")
        print(f"    Informed orders    : {results.n_informed_orders}")
        print(f"    MM trades executed : {attr.get('n_mm_trades', 0)}")
        print(f"    Final MM P&L       : ${results.final_pnl:+.2f}")
        print(f"    Spread capture     : ${attr.get('total_spread_capture', 0):+.2f}")
        print(f"    Adverse selection  : ${attr.get('total_adverse_selection', 0):+.2f}")
        print(f"    Net attributed P&L : ${attr.get('net_pnl_attributed', 0):+.2f}")
        print(f"    Final mid-price    : ${results.mid_price_history[-1]:.2f}")
        print(f"    Final inventory    : {results.inventory_history[-1]} units")

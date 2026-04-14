"""
market_maker.py
===============
A naive inventory-aware market maker with quote skewing.

WHAT DOES A MARKET MAKER DO?
==============================
A market maker (MM) continuously posts both a bid and an ask, offering to
buy or sell at any time. Their business model:

  PROFIT SOURCE: The bid-ask spread.
    If they buy at 99.99 and sell at 100.01, they earn $0.02 per round trip.
    This is called "spread capture" or the "realized spread."

  RISK: Adverse selection.
    When an informed trader sells to the MM, the true value is falling.
    The MM just bought something that will shortly be worth less. By the time
    they can offload their inventory, they'll sell at a loss that exceeds the
    spread earned. This is "adverse selection loss."

  SECONDARY RISK: Inventory risk.
    After many buys, the MM holds a large long position. If the price falls,
    their inventory loses value. They must manage this via quote skewing.

THE AVELLANEDA-STOIKOV FRAMEWORK
----------------------------------
Avellaneda & Stoikov (2008) solved the optimal market making problem:
given a Brownian motion asset and Poisson order flow, what spread should
the MM quote?

Key insight: the optimal mid-quote is the "indifference price":
  r = s - q * γ * σ² * (T - t)
where:
  r = reservation price (the MM's fair value accounting for inventory)
  s = current mid-price
  q = current inventory
  γ = risk aversion parameter
  σ = asset volatility
  T - t = remaining time horizon

The MM shifts their quotes around r, not s, to account for inventory.
This is "inventory skewing" or "lean quoting."

OUR SIMPLIFIED IMPLEMENTATION
-------------------------------
We implement a simplified version:
  adjusted_mid = mid - inventory_skew * inventory

Where inventory_skew > 0 means:
  - Long inventory (q > 0) → shift mid down → discourage more buys, attract sells
  - Short inventory (q < 0) → shift mid up → attract buys, discourage sells

The MM then places bids and asks symmetrically around adjusted_mid.

Reference:
  Avellaneda, M. & Stoikov, S. (2008). "High-Frequency Trading in a Limit
  Order Book." Quantitative Finance, 8(3), 217-224.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

from src.order import Order, Trade, Side, OrderType, TraderType


class MarketMaker:
    """
    Naive inventory-aware market maker.

    At each time step, the MM:
    1. Cancels its existing quotes (stale prices)
    2. Computes new bid/ask prices with inventory skewing
    3. Posts new limit orders on both sides

    Parameters
    ----------
    initial_cash : float
        Starting cash (used for mark-to-market P&L calculation).
    initial_inventory : int
        Starting inventory (usually 0 — start flat).
    max_inventory : int
        Soft inventory limit. If |inventory| exceeds this, the MM stops
        quoting on the side that would increase inventory further.
    base_spread_ticks : int
        Half-spread in ticks. The MM posts:
          bid = adjusted_mid - base_spread_ticks * tick_size
          ask = adjusted_mid + base_spread_ticks * tick_size
        Wider spread → more profit per trade but fewer fills.
        Tighter spread → more fills but smaller margin.
    inventory_skew : float
        How aggressively to skew quotes based on inventory.
        Higher value → stronger lean. Default 0.01 means:
        with inventory=10, adjusted_mid shifts by -$0.10.
    quote_size : int
        Number of units per side per time step.
    tick_size : float
        Minimum price increment.
    """

    def __init__(
        self,
        initial_cash:       float = 10_000.0,
        initial_inventory:  int   = 0,
        max_inventory:      int   = 50,
        base_spread_ticks:  int   = 2,
        inventory_skew:     float = 0.01,
        quote_size:         int   = 10,
        tick_size:          float = 0.01,
    ):
        self.cash             = initial_cash
        self.inventory        = initial_inventory
        self.initial_cash     = initial_cash
        self.max_inventory    = max_inventory
        self.base_spread_ticks = base_spread_ticks
        self.inventory_skew   = inventory_skew
        self.quote_size       = quote_size
        self.tick_size        = tick_size

        # Active quote order IDs (to cancel each step)
        self._active_bid_id: Optional[int] = None
        self._active_ask_id: Optional[int] = None

        # P&L tracking
        self.pnl_history: List[float]       = []
        self.cash_history: List[float]      = []
        self.inventory_history: List[int]   = []

    # ------------------------------------------------------------------
    # Quoting logic
    # ------------------------------------------------------------------

    def compute_quotes(
        self,
        mid_price:      float,
        book_imbalance: float = 0.0,
        best_bid:       Optional[float] = None,
        best_ask:       Optional[float] = None,
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Compute bid and ask quotes with inventory skewing.

        Logic:
        1. Adjust mid for inventory: lean bid/ask away from accumulated position.
        2. Apply order book imbalance signal: if books are heavy on bids,
           shift slightly upward (price likely to rise).
        3. Symmetric spread around adjusted mid.
        4. Clip to current best bid/ask so MM quotes don't immediately cross
           existing resting orders (which would make the MM an aggressor,
           paying the spread instead of earning it).
        5. Cap at max_inventory: stop quoting the direction that would increase risk.

        Parameters
        ----------
        mid_price : float
            Current (bid + ask) / 2 from the book.
        book_imbalance : float
            From [-1, +1]. Positive → buy-side heavy → adjust mid up slightly.
        best_bid : float, optional
            Current best bid from book. MM's new ask must be above this.
        best_ask : float, optional
            Current best ask from book. MM's new bid must be below this.

        Returns
        -------
        (bid_price, ask_price) : tuple
            None on either side if inventory limit prevents quoting that side.
        """
        # Inventory skew: shift mid away from accumulated position
        inventory_adjustment = -self.inventory_skew * self.inventory

        # Imbalance adjustment: half the imbalance signal, scaled to 1 tick
        imbalance_adjustment = 0.5 * book_imbalance * self.tick_size

        adjusted_mid = mid_price + inventory_adjustment + imbalance_adjustment

        half_spread = self.base_spread_ticks * self.tick_size
        bid_price   = self._round_tick(adjusted_mid - half_spread)
        ask_price   = self._round_tick(adjusted_mid + half_spread)

        # CRITICAL: Prevent MM from crossing existing resting orders.
        # If the MM's new bid ≥ best existing ask, clip it one tick below the ask.
        # If the MM's new ask ≤ best existing bid, clip it one tick above the bid.
        # Without this, the MM acts as aggressor on re-quotes, paying spread
        # instead of earning it — destroying the core MM business model.
        if best_ask is not None and bid_price >= best_ask:
            bid_price = self._round_tick(best_ask - self.tick_size)
        if best_bid is not None and ask_price <= best_bid:
            ask_price = self._round_tick(best_bid + self.tick_size)

        # Ensure bid < ask (they may still be equal after clipping in thin markets)
        if bid_price is not None and ask_price is not None and bid_price >= ask_price:
            bid_price = self._round_tick(ask_price - self.tick_size)

        # Inventory cap: don't make position worse if at limit
        if self.inventory >= self.max_inventory:
            bid_price = None    # Don't buy more — already too long
        if self.inventory <= -self.max_inventory:
            ask_price = None    # Don't sell more — already too short

        return bid_price, ask_price

    def prepare_new_quotes(
        self,
        mid_price:      float,
        book_imbalance: float = 0.0,
        best_bid:       Optional[float] = None,
        best_ask:       Optional[float] = None,
    ) -> Tuple[List[Order], List[int]]:
        """
        Prepare new quote orders and IDs of existing quotes to cancel.

        Called at the START of each time step, before incoming orders arrive.
        Returns:
          (new_orders, ids_to_cancel)
          - new_orders: fresh bid and/or ask limit orders
          - ids_to_cancel: IDs of the MM's previous quotes to remove from book

        The simulation runner cancels old quotes first, then submits new ones.
        """
        # Identify existing quotes to cancel
        ids_to_cancel = []
        if self._active_bid_id is not None:
            ids_to_cancel.append(self._active_bid_id)
        if self._active_ask_id is not None:
            ids_to_cancel.append(self._active_ask_id)

        # Clear tracked IDs (will be set when new orders are submitted)
        self._active_bid_id = None
        self._active_ask_id = None

        bid_price, ask_price = self.compute_quotes(mid_price, book_imbalance, best_bid, best_ask)
        new_orders = []

        if bid_price is not None and bid_price > 0:
            bid_order = Order(
                order_id    = 0,     # assigned by matching engine
                side        = Side.BID,
                order_type  = OrderType.LIMIT,
                price       = bid_price,
                quantity    = self.quote_size,
                trader_type = TraderType.MARKET_MAKER,
                trader_id   = "MM",
            )
            new_orders.append(bid_order)

        if ask_price is not None:
            ask_order = Order(
                order_id    = 0,
                side        = Side.ASK,
                order_type  = OrderType.LIMIT,
                price       = ask_price,
                quantity    = self.quote_size,
                trader_type = TraderType.MARKET_MAKER,
                trader_id   = "MM",
            )
            new_orders.append(ask_order)

        return new_orders, ids_to_cancel

    def register_order_ids(self, bid_id: Optional[int], ask_id: Optional[int]) -> None:
        """Store the IDs assigned by the matching engine for new MM quotes."""
        self._active_bid_id = bid_id
        self._active_ask_id = ask_id

    # ------------------------------------------------------------------
    # Trade updates
    # ------------------------------------------------------------------

    def update_on_trade(self, trade: Trade) -> None:
        """
        Update cash and inventory when one of the MM's resting orders executes.

        Convention:
          - MM sold (passive ask was hit): receive cash, lose inventory
          - MM bought (passive bid was hit): spend cash, gain inventory

        This is called after each trade by the simulation runner.
        """
        if trade.mm_was_buyer():
            # MM's resting bid was hit — MM buys
            self.cash      -= trade.price * trade.quantity
            self.inventory += trade.quantity
        elif trade.mm_was_seller():
            # MM's resting ask was lifted — MM sells
            self.cash      += trade.price * trade.quantity
            self.inventory -= trade.quantity

    def record_step(self, current_price: float) -> float:
        """
        Record P&L, cash, inventory for this time step.
        Returns current mark-to-market P&L.
        """
        mtm = self.compute_mark_to_market_pnl(current_price)
        self.pnl_history.append(mtm)
        self.cash_history.append(self.cash)
        self.inventory_history.append(self.inventory)
        return mtm

    # ------------------------------------------------------------------
    # P&L Calculation
    # ------------------------------------------------------------------

    def compute_mark_to_market_pnl(self, current_price: float) -> float:
        """
        Mark-to-market P&L = (current cash - initial cash) + inventory * current_price.

        This values the inventory at the current mid-price.
        If the MM is long 10 units and price rose $1, their inventory is worth $10 more.
        If the MM is long 10 units and price fell $1, they've lost $10 on inventory.
        """
        return (self.cash - self.initial_cash) + self.inventory * current_price

    def compute_pnl_attribution(
        self,
        mm_trades:     List[Trade],
        price_history: List[float],
        lookahead:     int = 5,
    ) -> Dict:
        """
        Decompose P&L into spread capture and adverse selection loss.

        METHOD
        ------
        For each MM trade:
          1. Spread captured = signed distance from execution price to mid at
             trade time. This is the "inventory-neutral" gain from providing
             liquidity.
          2. Adverse selection = mid-price move in the NEXT `lookahead` steps,
             measured against the MM's position direction.
             - After MM buys at t: if mid falls by Δ over next 5 steps,
               adverse selection loss = Δ * quantity
             - After MM sells at t: if mid rises by Δ, loss = Δ * quantity

        The key insight: adverse selection loss occurs even if the trade was
        "profitable" at execution (spread captured), because the subsequent
        price move wipes out the spread gain and more.

        Parameters
        ----------
        mm_trades : list of Trade
            All trades involving the market maker.
        price_history : list of float
            Mid-price at each time step.
        lookahead : int
            Steps after a trade to measure price impact.

        Returns
        -------
        dict with keys: total_spread_capture, total_adverse_selection,
                        net_pnl_attributed, n_mm_trades
        """
        total_spread = 0.0
        total_adv_sel = 0.0
        n_mm_trades = len(mm_trades)

        for trade in mm_trades:
            t = trade.timestamp
            spread = trade.spread_captured()
            total_spread += spread

            # Adverse selection: price impact after the trade
            t_future = min(t + lookahead, len(price_history) - 1)
            if t < len(price_history) and t_future < len(price_history):
                mid_now    = price_history[t]
                mid_future = price_history[t_future]
                price_move = mid_future - mid_now

                if trade.mm_was_buyer():
                    # MM is long → adverse selection if price FELL
                    adv_sel = -price_move * trade.quantity   # loss if move negative
                elif trade.mm_was_seller():
                    # MM is short → adverse selection if price ROSE
                    adv_sel = price_move * trade.quantity    # loss if move positive
                else:
                    adv_sel = 0.0

                total_adv_sel += adv_sel

        return {
            "total_spread_capture"    : round(total_spread, 4),
            "total_adverse_selection" : round(-total_adv_sel, 4),  # negative = loss
            "net_pnl_attributed"      : round(total_spread - total_adv_sel, 4),
            "n_mm_trades"             : n_mm_trades,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _round_tick(self, price: float) -> float:
        return round(round(price / self.tick_size) * self.tick_size, 10)

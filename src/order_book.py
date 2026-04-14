"""
order_book.py
=============
The limit order book data structure: price-time priority matching.

PRICE-TIME PRIORITY (FIFO)
===========================
All modern exchanges match orders by two rules, applied in order:

1. Price priority: Better prices match first.
   - Buyers: higher bid prices are better (you pay more → more attractive to
     sellers)
   - Sellers: lower ask prices are better (you accept less → more attractive to
     buyers)

2. Time priority: Among orders at the same price, earlier orders match first.
   This incentivizes fast order submission and rewards liquidity providers who
   quote early.

DATA STRUCTURE DESIGN
======================
We need O(log n) price insertion and O(1) best bid/ask lookup.

Each side (bid/ask) is stored as:
  - A sorted list of price levels (using `bisect` for O(log n) insertion)
  - A dict mapping price → deque of Order objects at that price

Bid side: sorted ascending → best bid = bid_prices[-1] (highest)
Ask side: sorted ascending → best ask = ask_prices[0]  (lowest)

WHY DEQUE (NOT LIST) AT EACH PRICE LEVEL?
-------------------------------------------
We need O(1) front-removal when filling orders (FIFO). `deque.popleft()` is
O(1). `list.pop(0)` is O(n). For busy price levels, this matters.

LAZY DELETION
--------------
When an order is cancelled, we mark `order.is_active = False` but don't
immediately remove it from the deque. Instead, we skip inactive orders during
matching. This avoids O(n) deque scans during cancellation.

The trade-off: stale inactive orders stay in memory until their price level
is swept. In production LOBs, a separate "cleanup" process handles this.
For simulation purposes, lazy deletion is sufficient.

BID-ASK SPREAD
---------------
The spread = best_ask - best_bid. This is the cost of round-tripping:
buying at the ask and immediately selling at the bid loses one spread.

A tight spread means a liquid, competitive market (many market makers).
A wide spread means illiquid or risky conditions (wide uncertainty about
fair value, or few liquidity providers).

BOOK IMBALANCE
---------------
Imbalance = (bid_depth - ask_depth) / (bid_depth + ask_depth)
Range: [-1, +1]

+1: pure buy pressure (all book depth on bid side) → price likely to rise
-1: pure sell pressure → price likely to fall
0: balanced book

Market makers and HFTs use book imbalance as a short-term price direction
signal. This is called "queue imbalance" or "order flow imbalance" in
academic literature.
"""

import bisect
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

from src.order import Order, Side, OrderType, TraderType


class OrderBook:
    """
    Price-time priority limit order book.

    Parameters
    ----------
    tick_size : float
        Minimum price increment. Real markets: 0.01 for most US equities.
        We enforce this on all submitted prices.
    """

    def __init__(self, tick_size: float = 0.01):
        self.tick_size = tick_size

        # Bid side: list of prices (ascending). Best bid = bid_prices[-1].
        self._bid_prices: List[float] = []
        self._bid_levels: Dict[float, deque] = defaultdict(deque)

        # Ask side: list of prices (ascending). Best ask = ask_prices[0].
        self._ask_prices: List[float] = []
        self._ask_levels: Dict[float, deque] = defaultdict(deque)

        # All orders indexed by order_id for O(1) lookup during cancellation
        self._orders: Dict[int, Order] = {}

    # ------------------------------------------------------------------
    # Order Management
    # ------------------------------------------------------------------

    def add_limit_order(self, order: Order) -> None:
        """
        Add a limit order to the resting book.

        Does NOT check for immediate execution — that is the matching engine's
        job. This method purely inserts the order into the correct price level.

        Parameters
        ----------
        order : Order
            Must be a LIMIT order. Market orders are not stored in the book.
        """
        assert order.order_type == OrderType.LIMIT, "Only limit orders rest in book"
        assert order.is_active, "Cannot add inactive order"

        price = self._round_to_tick(order.price)
        order.price = price

        if order.side == Side.BID:
            if price not in self._bid_levels or len(self._bid_levels[price]) == 0:
                bisect.insort(self._bid_prices, price)
            self._bid_levels[price].append(order)
        else:
            if price not in self._ask_levels or len(self._ask_levels[price]) == 0:
                bisect.insort(self._ask_prices, price)
            self._ask_levels[price].append(order)

        self._orders[order.order_id] = order

    def cancel_order(self, order_id: int) -> bool:
        """
        Cancel a resting order using lazy deletion.

        The order is marked inactive. It will be skipped during matching and
        eventually cleared when its price level is swept.

        Returns True if order was found and cancelled, False otherwise.
        """
        order = self._orders.get(order_id)
        if order is None or not order.is_active:
            return False
        order.is_active = False
        return True

    # ------------------------------------------------------------------
    # Best Bid / Ask
    # ------------------------------------------------------------------

    def get_best_bid(self) -> Optional[float]:
        """Highest price any buyer is willing to pay."""
        self._clean_bid_side()
        return self._bid_prices[-1] if self._bid_prices else None

    def get_best_ask(self) -> Optional[float]:
        """Lowest price any seller is willing to accept."""
        self._clean_ask_side()
        return self._ask_prices[0] if self._ask_prices else None

    def get_mid_price(self) -> Optional[float]:
        """(best_bid + best_ask) / 2. The theoretical 'fair value' proxy."""
        bid = self.get_best_bid()
        ask = self.get_best_ask()
        if bid is None or ask is None:
            return None
        return (bid + ask) / 2.0

    def get_bid_ask_spread(self) -> Optional[float]:
        """Spread in price units. None if book is empty on either side."""
        bid = self.get_best_bid()
        ask = self.get_best_ask()
        if bid is None or ask is None:
            return None
        return ask - bid

    # ------------------------------------------------------------------
    # Book Depth and Imbalance
    # ------------------------------------------------------------------

    def get_depth(self, levels: int = 5) -> Tuple[List, List]:
        """
        Return top N price levels for each side.

        Returns
        -------
        (bid_depth, ask_depth) : tuple of lists
            Each list contains (price, total_quantity) tuples.
            Bid list is sorted descending (best bid first).
            Ask list is sorted ascending (best ask first).
        """
        bid_depth = []
        ask_depth = []

        # Bids: iterate from best (highest) downward
        for price in reversed(self._bid_prices):
            qty = self._active_quantity_at(self._bid_levels[price])
            if qty > 0:
                bid_depth.append((price, qty))
            if len(bid_depth) >= levels:
                break

        # Asks: iterate from best (lowest) upward
        for price in self._ask_prices:
            qty = self._active_quantity_at(self._ask_levels[price])
            if qty > 0:
                ask_depth.append((price, qty))
            if len(ask_depth) >= levels:
                break

        return bid_depth, ask_depth

    def get_book_imbalance(self, levels: int = 3) -> float:
        """
        Order book imbalance: (bid_qty - ask_qty) / (bid_qty + ask_qty).

        Uses top N levels on each side. Returns 0.0 if book is empty.

        Interpretation:
          > 0: more buy-side pressure → bullish short-term signal
          < 0: more sell-side pressure → bearish short-term signal
        """
        bid_depth, ask_depth = self.get_depth(levels)
        bid_qty = sum(q for _, q in bid_depth)
        ask_qty = sum(q for _, q in ask_depth)
        total = bid_qty + ask_qty
        if total == 0:
            return 0.0
        return (bid_qty - ask_qty) / total

    # ------------------------------------------------------------------
    # Iteration helpers for matching engine
    # ------------------------------------------------------------------

    def iter_ask_levels(self):
        """
        Iterate ask price levels from best (lowest) to worst (highest).
        Yields (price, deque_of_orders) tuples.
        Used by matching engine to fill buy orders.
        """
        for price in list(self._ask_prices):
            yield price, self._ask_levels[price]

    def iter_bid_levels(self):
        """
        Iterate bid price levels from best (highest) to worst (lowest).
        Yields (price, deque_of_orders) tuples.
        Used by matching engine to fill sell orders.
        """
        for price in reversed(list(self._bid_prices)):
            yield price, self._bid_levels[price]

    def remove_price_level(self, side: Side, price: float) -> None:
        """Remove an empty price level from the sorted list."""
        if side == Side.BID:
            try:
                idx = bisect.bisect_left(self._bid_prices, price)
                if idx < len(self._bid_prices) and self._bid_prices[idx] == price:
                    self._bid_prices.pop(idx)
                del self._bid_levels[price]
            except (ValueError, KeyError):
                pass
        else:
            try:
                idx = bisect.bisect_left(self._ask_prices, price)
                if idx < len(self._ask_prices) and self._ask_prices[idx] == price:
                    self._ask_prices.pop(idx)
                del self._ask_levels[price]
            except (ValueError, KeyError):
                pass

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def print_book(self, levels: int = 5) -> None:
        """Pretty-print the order book (for debugging / educational display)."""
        bid_depth, ask_depth = self.get_depth(levels)
        mid = self.get_mid_price()
        spread = self.get_bid_ask_spread()

        print(f"\n  {'PRICE':>10}  {'BID QTY':>10}  {'ASK QTY':>10}")
        print(f"  {'-'*34}")
        for price, qty in reversed(ask_depth):
            print(f"  {price:>10.2f}  {'':>10}  {qty:>10}")
        if mid is not None:
            print(f"  {'--- mid':>10} {mid:>10.2f}  spread={spread:.4f}")
        for price, qty in bid_depth:
            print(f"  {price:>10.2f}  {qty:>10}  {'':>10}")
        print()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _round_to_tick(self, price: float) -> float:
        """Round price to nearest tick size."""
        return round(round(price / self.tick_size) * self.tick_size, 10)

    def _active_quantity_at(self, level_deque: deque) -> int:
        """Total active remaining quantity at a price level."""
        return sum(o.remaining_quantity() for o in level_deque if o.is_active)

    def _clean_bid_side(self) -> None:
        """Remove depleted price levels from bid side."""
        to_remove = []
        for price in list(self._bid_prices):
            if self._active_quantity_at(self._bid_levels.get(price, deque())) == 0:
                to_remove.append(price)
        for price in to_remove:
            self.remove_price_level(Side.BID, price)

    def _clean_ask_side(self) -> None:
        """Remove depleted price levels from ask side."""
        to_remove = []
        for price in list(self._ask_prices):
            if self._active_quantity_at(self._ask_levels.get(price, deque())) == 0:
                to_remove.append(price)
        for price in to_remove:
            self.remove_price_level(Side.ASK, price)

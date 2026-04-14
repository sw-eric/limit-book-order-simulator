"""
matching_engine.py
==================
The matching engine: processes incoming orders and generates trades.

WHAT IS A MATCHING ENGINE?
============================
The matching engine is the heart of an exchange. When an order arrives, it:

1. Checks if the order can immediately trade against existing resting orders.
2. If yes: executes trade(s) at the passive order's price (price-time priority).
3. If no: adds the limit order to the resting book (or discards market orders
   that find no liquidity).

EXECUTION MECHANICS
--------------------
For a BUY limit order at price P:
  - Check if best ask ≤ P (the order "crosses" the spread)
  - If yes: fill against the resting ask orders starting at the cheapest ask
  - If the buy order still has remaining quantity and there are no more asks
    ≤ P: stop. Any remaining unfilled quantity rests in the book.

For a SELL limit order at price P:
  - Check if best bid ≥ P
  - If yes: fill against resting bid orders starting at the highest bid
  - Remaining quantity rests in book

For a MARKET order: same logic, but P is effectively ±∞, so it walks the
entire book until filled or liquidity is exhausted.

TRADE PRICE = PASSIVE ORDER'S PRICE
--------------------------------------
This is a critical microstructure convention. When an aggressor crosses the
spread, the execution price is set by the *resting* order, not the aggressor.

Example:
  - Resting ask: 100.02 (50 units)
  - Incoming buy limit order: 100.05
  - Trade price = 100.02 (the ask)
  - The buyer gets a better price than they requested (100.02 < 100.05)

This ensures resting orders are protected — they cannot be "run over" at a
worse price than they specified.

PARTIAL FILLS
--------------
A single incoming order may execute against multiple resting orders at
multiple price levels (if it's large). Each execution generates a separate
Trade record. This is called "walking the book."

Example: Buy 100 units. Resting asks: 50@100.02, 30@100.03, 40@100.04.
Trades: 50@100.02, 30@100.03, 20@100.04 (100 total, stopping at 100 filled).
"""

import numpy as np
import pandas as pd
from typing import List, Optional

from src.order import Order, Trade, Side, OrderType, TraderType
from src.order_book import OrderBook


class MatchingEngine:
    """
    Processes incoming orders, generates trades, maintains order book state.

    Parameters
    ----------
    order_book : OrderBook
        The book to match against. Passed in so the simulation runner can
        inspect book state directly.
    """

    def __init__(self, order_book: OrderBook):
        self.book        = order_book
        self._trades: List[Trade]  = []
        self._next_order_id: int   = 1
        self._last_valid_mid: float = 0.0  # fallback when book is empty

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def process_limit_order(self, order: Order, timestamp: int) -> List[Trade]:
        """
        Process an incoming limit order.

        1. Attempt immediate execution against resting orders at better prices.
        2. If residual quantity remains and order is still active, rest it in book.

        Returns list of Trade objects generated.
        """
        order.order_id = self._next_order_id
        self._next_order_id += 1
        order.timestamp = timestamp

        new_trades = []

        if order.side == Side.BID:
            new_trades = self._fill_buy_order(order)
        else:
            new_trades = self._fill_sell_order(order)

        # Rest unfilled quantity in book
        if not order.is_fully_filled() and order.is_active:
            self.book.add_limit_order(order)

        self._trades.extend(new_trades)
        return new_trades

    def process_market_order(self, order: Order, timestamp: int) -> List[Trade]:
        """
        Process an incoming market order.

        Market orders execute at any available price. If insufficient
        liquidity exists, the order partially fills (no remainder is stored).

        Returns list of Trade objects generated.
        """
        order.order_id = self._next_order_id
        self._next_order_id += 1
        order.timestamp = timestamp
        order.order_type = OrderType.MARKET

        new_trades = []

        if order.side == Side.BID:
            # Buying: walk up the ask side
            order.price = float("inf")
            new_trades = self._fill_buy_order(order)
        else:
            # Selling: walk down the bid side
            order.price = 0.0
            new_trades = self._fill_sell_order(order)

        self._trades.extend(new_trades)
        return new_trades

    def cancel_order(self, order_id: int) -> bool:
        """Cancel a resting order by ID. Returns True if found and cancelled."""
        return self.book.cancel_order(order_id)

    def get_trade_log(self) -> pd.DataFrame:
        """
        Return all executed trades as a DataFrame.

        Columns: timestamp, price, quantity, aggressor_side, aggressor_type,
                 passive_type, mid_price_at_trade, spread_captured,
                 aggressor_order_id, passive_order_id
        """
        if not self._trades:
            return pd.DataFrame()

        rows = []
        for t in self._trades:
            rows.append({
                "timestamp"         : t.timestamp,
                "price"             : t.price,
                "quantity"          : t.quantity,
                "aggressor_side"    : t.aggressor_side.value,
                "aggressor_type"    : t.aggressor_type.value,
                "passive_type"      : t.passive_type.value,
                "mid_price_at_trade": t.mid_price_at_trade,
                "spread_captured"   : t.spread_captured(),
                "aggressor_order_id": t.aggressor_order_id,
                "passive_order_id"  : t.passive_order_id,
                "mm_was_buyer"      : t.mm_was_buyer(),
                "mm_was_seller"     : t.mm_was_seller(),
            })

        return pd.DataFrame(rows)

    def next_order_id(self) -> int:
        """Peek at the next order ID (for market maker pre-planning)."""
        return self._next_order_id

    # ------------------------------------------------------------------
    # Internal matching logic
    # ------------------------------------------------------------------

    def _fill_buy_order(self, incoming: Order) -> List[Trade]:
        """
        Match an incoming buy order against resting asks.
        Walk asks from lowest to highest until filled or no more asks ≤ limit.
        """
        trades = []
        book_mid = self.book.get_mid_price()
        if book_mid is not None and np.isfinite(book_mid):
            self._last_valid_mid = book_mid
        mid = self._last_valid_mid if self._last_valid_mid > 0 else (
            incoming.price if np.isfinite(incoming.price) else 100.0
        )

        for ask_price, ask_level in self.book.iter_ask_levels():
            if ask_price > incoming.price:
                break  # Remaining asks are too expensive for this buy order
            if incoming.remaining_quantity() <= 0:
                break

            # Walk the deque at this price level (time priority)
            while ask_level and incoming.remaining_quantity() > 0:
                passive = ask_level[0]

                if not passive.is_active:
                    ask_level.popleft()  # Skip cancelled/filled orders
                    continue

                trade_qty   = min(incoming.remaining_quantity(),
                                   passive.remaining_quantity())
                trade_price = passive.price  # Passive side sets price

                trade = Trade(
                    aggressor_order_id = incoming.order_id,
                    passive_order_id   = passive.order_id,
                    price              = trade_price,
                    quantity           = trade_qty,
                    aggressor_side     = Side.BID,
                    aggressor_type     = incoming.trader_type,
                    passive_type       = passive.trader_type,
                    mid_price_at_trade = mid,
                    timestamp          = incoming.timestamp,
                )
                trades.append(trade)

                self._execute_trade(incoming, passive, trade_qty)

                if passive.is_fully_filled():
                    passive.is_active = False
                    ask_level.popleft()

            # Clean up empty price levels
            if self._active_qty_in_level(ask_level) == 0:
                self.book.remove_price_level(Side.ASK, ask_price)

        return trades

    def _fill_sell_order(self, incoming: Order) -> List[Trade]:
        """
        Match an incoming sell order against resting bids.
        Walk bids from highest to lowest until filled or no more bids ≥ limit.
        """
        trades = []
        book_mid = self.book.get_mid_price()
        if book_mid is not None and np.isfinite(book_mid):
            self._last_valid_mid = book_mid
        mid = self._last_valid_mid if self._last_valid_mid > 0 else (
            incoming.price if np.isfinite(incoming.price) and incoming.price > 0 else 100.0
        )

        for bid_price, bid_level in self.book.iter_bid_levels():
            if bid_price < incoming.price:
                break  # Remaining bids are too low for this sell order
            if incoming.remaining_quantity() <= 0:
                break

            while bid_level and incoming.remaining_quantity() > 0:
                passive = bid_level[0]

                if not passive.is_active:
                    bid_level.popleft()
                    continue

                trade_qty   = min(incoming.remaining_quantity(),
                                   passive.remaining_quantity())
                trade_price = passive.price  # Passive side sets price

                trade = Trade(
                    aggressor_order_id = incoming.order_id,
                    passive_order_id   = passive.order_id,
                    price              = trade_price,
                    quantity           = trade_qty,
                    aggressor_side     = Side.ASK,
                    aggressor_type     = incoming.trader_type,
                    passive_type       = passive.trader_type,
                    mid_price_at_trade = mid,
                    timestamp          = incoming.timestamp,
                )
                trades.append(trade)

                self._execute_trade(incoming, passive, trade_qty)

                if passive.is_fully_filled():
                    passive.is_active = False
                    bid_level.popleft()

            if self._active_qty_in_level(bid_level) == 0:
                self.book.remove_price_level(Side.BID, bid_price)

        return trades

    def _execute_trade(self, aggressor: Order, passive: Order, qty: int) -> None:
        """Update filled quantities on both sides of a trade."""
        aggressor.filled_quantity += qty
        passive.filled_quantity   += qty

    @staticmethod
    def _active_qty_in_level(level_deque) -> int:
        return sum(o.remaining_quantity() for o in level_deque if o.is_active)

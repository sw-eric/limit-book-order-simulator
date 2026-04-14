"""
order.py
========
Core data structures for the limit order book simulator.

WHAT IS A LIMIT ORDER BOOK?
============================
Every modern electronic exchange maintains a limit order book (LOB) — a data
structure that records all outstanding buy and sell orders at each price level.
Orders are matched by price-time priority: better prices match first; ties
broken by arrival time.

TWO TYPES OF ORDERS
--------------------
1. Limit order: "I want to buy/sell at most X at price P."
   - Rests in the book if it cannot be immediately filled.
   - You control the price, but not whether/when it fills.

2. Market order: "I want to buy/sell X at the current best price."
   - Executes immediately, walking up/down the book if needed.
   - You control timing and quantity, but not price.

TERMINOLOGY
-----------
- Aggressor: The side that initiates a trade by crossing the spread.
  Market orders are always aggressors. Limit orders can be aggressors
  if priced to immediately cross (e.g., a buy limit at a price above the
  best ask).
- Passive: The resting order in the book that gets "hit" or "lifted."
- Trade price = the resting (passive) order's price.
  This is the price-time priority convention: the passive order sets the
  price. The aggressor accepts that price.

MARKET MICROSTRUCTURE CONTEXT
-------------------------------
The order flow arriving at an exchange is a mix of:
- Noise traders: Trade for liquidity or uninformational reasons (rebalancing,
  cash needs). Their orders are random — they don't know the true value.
- Informed traders: Have private information about the asset's fair value.
  They trade aggressively in the direction their information suggests.

The market maker's fundamental problem: they can't tell the difference.
When an informed trader sells to the market maker, the market maker is
buying at a price that will soon be too high. This is adverse selection —
and it's the primary risk in market making.

Reference:
  Glosten, L.R. & Milgrom, P.R. (1985). "Bid, Ask and Transaction Prices in a
  Specialist Market with Heterogeneously Informed Traders." Journal of Financial
  Economics, 14(1), 71-100.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Side(Enum):
    """
    BID = buy side (wanting to purchase). Bids are on the left/bottom of the
    order book. The best bid is the highest price any buyer is willing to pay.

    ASK = sell side (wanting to sell). Asks are on the right/top of the book.
    The best ask is the lowest price any seller is willing to accept.

    The spread = best_ask - best_bid. This is the cost of immediately trading.
    """
    BID = "BID"
    ASK = "ASK"


class OrderType(Enum):
    LIMIT  = "LIMIT"   # rests in book at specified price
    MARKET = "MARKET"  # executes at best available price


class TraderType(Enum):
    NOISE         = "NOISE"          # random, uninformed orders
    INFORMED      = "INFORMED"       # has private information about true value
    MARKET_MAKER  = "MARKET_MAKER"   # provides liquidity, earns spread


@dataclass
class Order:
    """
    Represents a single order in the limit order book.

    Fields
    ------
    order_id : int
        Unique identifier assigned by the matching engine.
    side : Side
        BID (buy) or ASK (sell).
    order_type : OrderType
        LIMIT or MARKET.
    price : float
        Limit price. For market orders, this is irrelevant (set to 0 or inf).
    quantity : int
        Original number of units to buy/sell.
    filled_quantity : int
        Units already executed against resting orders.
    is_active : bool
        False after full fill or cancellation. Used for lazy deletion.
    trader_type : TraderType
        Who submitted this order — for P&L attribution analysis.
    trader_id : Optional[str]
        Optional label (e.g., 'MM' for market maker orders).
    timestamp : int
        Simulation step at which this order was submitted.
        Determines time priority when prices are equal.
    """
    order_id       : int
    side           : Side
    order_type     : OrderType
    price          : float
    quantity       : int
    filled_quantity: int         = field(default=0)
    is_active      : bool        = field(default=True)
    trader_type    : TraderType  = field(default=TraderType.NOISE)
    trader_id      : Optional[str] = field(default=None)
    timestamp      : int         = field(default=0)

    def remaining_quantity(self) -> int:
        """Units not yet filled. Drives further matching logic."""
        return self.quantity - self.filled_quantity

    def is_fully_filled(self) -> bool:
        """True once all requested units have been matched."""
        return self.filled_quantity >= self.quantity

    def __repr__(self) -> str:
        return (
            f"Order(id={self.order_id}, {self.side.value} "
            f"{self.remaining_quantity()}@{self.price:.2f}, "
            f"type={self.order_type.value}, trader={self.trader_type.value})"
        )


@dataclass
class Trade:
    """
    Record of a single execution between an aggressor and passive order.

    WHY TRACK BOTH SIDES?
    ----------------------
    For P&L decomposition, we need to know:
    1. Was the market maker the buyer or seller?
    2. What was the mid-price at the moment of the trade?
    3. How did the mid-price move *after* the trade?

    Mid-price movement after a trade reveals whether the trade was informed:
    - If mid moves against MM (down after MM bought, up after MM sold):
      the counterparty likely had information → adverse selection loss
    - If mid is stable or moves in MM's favor: likely noise trader → spread
      capture realized

    Fields
    ------
    aggressor_order_id : int
        The order that initiated the trade (crossed the spread).
    passive_order_id : int
        The resting order that got hit.
    price : float
        Execution price = passive order's limit price (price-time priority).
    quantity : int
        Units transacted.
    aggressor_side : Side
        BID means the buyer was the aggressor (lifted the offer).
        ASK means the seller was the aggressor (hit the bid).
    aggressor_type : TraderType
        Whether the initiating order was noise, informed, or MM.
    passive_type : TraderType
        Whether the resting order was noise, informed, or MM.
    mid_price_at_trade : float
        (best_bid + best_ask) / 2 just before the trade executed.
        Used as the "fair value" reference for P&L decomposition.
    timestamp : int
        Simulation step.
    """
    aggressor_order_id  : int
    passive_order_id    : int
    price               : float
    quantity            : int
    aggressor_side      : Side
    aggressor_type      : TraderType
    passive_type        : TraderType
    mid_price_at_trade  : float
    timestamp           : int

    def involves_market_maker(self) -> bool:
        """Was the market maker a participant in this trade?"""
        return (self.aggressor_type == TraderType.MARKET_MAKER or
                self.passive_type   == TraderType.MARKET_MAKER)

    def mm_was_buyer(self) -> bool:
        """Market maker was the passive buyer (resting bid was hit)."""
        return (self.passive_type  == TraderType.MARKET_MAKER and
                self.aggressor_side == Side.ASK)

    def mm_was_seller(self) -> bool:
        """Market maker was the passive seller (resting ask was lifted)."""
        return (self.passive_type  == TraderType.MARKET_MAKER and
                self.aggressor_side == Side.BID)

    def spread_captured(self) -> float:
        """
        Per-unit spread captured by the passive side.

        When a resting order executes, it earns the difference between the
        execution price and the mid-price at the time of the trade:
          - Resting ask (seller): price - mid → positive if above mid
          - Resting bid (buyer): mid - price → positive if below mid

        This is the 'realized half-spread' — compensation for providing
        liquidity.
        """
        if self.mm_was_seller():
            return (self.price - self.mid_price_at_trade) * self.quantity
        elif self.mm_was_buyer():
            return (self.mid_price_at_trade - self.price) * self.quantity
        return 0.0

    def __repr__(self) -> str:
        return (
            f"Trade(t={self.timestamp}, {self.aggressor_side.value} "
            f"{self.quantity}@{self.price:.2f}, "
            f"agg={self.aggressor_type.value}, pass={self.passive_type.value}, "
            f"mid={self.mid_price_at_trade:.2f})"
        )

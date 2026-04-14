"""
order_flow_simulator.py
========================
Generates synthetic order flow from noise and informed traders.

MARKET MICROSTRUCTURE MODEL
=============================
We simulate two types of traders arriving at the exchange via Poisson processes:

1. NOISE TRADERS (λ_noise per time step)
   - Trade for liquidity, rebalancing, or random reasons
   - Have NO information about the asset's true value
   - Buy or sell with equal probability (50/50)
   - Mostly submit limit orders; occasionally market orders
   - Small to moderate size (1-10 units)

2. INFORMED TRADERS (λ_informed per time step)
   - Have private information about the asset's true value V_t
   - Trade aggressively in the direction of their information:
     * If V_t > mid: submit buy orders (asset is "cheap" relative to true value)
     * If V_t < mid: submit sell orders (asset is "expensive")
   - Tend to submit aggressive limit orders or market orders
   - Larger size (5-20 units) — they want to trade before their information
     becomes public

WHY POISSON ARRIVALS?
-----------------------
The Poisson process is the standard model for arrival of independent events
over time. "Arrivals per time step" = λ. The actual number in any given step
follows Poisson(λ). This gives realistic clustering (some steps have many
orders, others have few) without artificial periodicity.

TRUE PRICE PROCESS (GEOMETRIC RANDOM WALK)
--------------------------------------------
The unobserved "true value" V_t follows:
    V_t = V_{t-1} * exp(σ * Z_t),  Z_t ~ N(0,1)

This is a log-normal random walk — the simplest reasonable model for an
asset's fundamental value. σ controls how fast the true value drifts.

The KEY asymmetry:
- Noise traders don't observe V_t — they just see the book
- Informed traders DO observe V_t — they trade on the gap |V_t - mid|

As informed trading intensity increases, the market maker faces increasing
adverse selection risk. This is the core trade-off in market making.

Reference:
  Glosten, L.R. & Milgrom, P.R. (1985). "Bid, Ask and Transaction Prices in
  a Specialist Market with Heterogeneously Informed Traders."
  Journal of Financial Economics, 14(1), 71-100.
"""

import numpy as np
from typing import List, Tuple

from src.order import Order, Side, OrderType, TraderType


class OrderFlowSimulator:
    """
    Generates synthetic order flow from noise and informed traders.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.
    noise_arrival_rate : float
        Average number of noise trader orders per time step (λ_noise).
        Typical value: 5-15.
    informed_arrival_rate : float
        Average number of informed trader orders per time step (λ_informed).
        This is the key parameter: low (0.5) → MM profitable; high (3.0) → MM
        loses to adverse selection.
    initial_price : float
        Starting price for the true value process.
    true_price_volatility : float
        Volatility σ of the geometric random walk for true price.
        Higher σ → faster true-value drift → more informed trading opportunity.
    tick_size : float
        Minimum price increment for order prices.
    """

    def __init__(
        self,
        seed:                  int   = 42,
        noise_arrival_rate:    float = 10.0,
        informed_arrival_rate: float = 0.5,
        initial_price:         float = 100.0,
        true_price_volatility: float = 0.005,
        tick_size:             float = 0.01,
    ):
        self.rng                   = np.random.default_rng(seed)
        self.noise_arrival_rate    = noise_arrival_rate
        self.informed_arrival_rate = informed_arrival_rate
        self.true_price_volatility = true_price_volatility
        self.tick_size             = tick_size

        # True (fundamental) price history
        self.true_price_path: List[float] = [initial_price]
        self.current_true_price           = initial_price

        # Counters
        self._noise_order_count    = 0
        self._informed_order_count = 0

    # ------------------------------------------------------------------
    # True price process
    # ------------------------------------------------------------------

    def step_true_price(self) -> float:
        """
        Advance the true price by one time step (geometric random walk).

        V_t = V_{t-1} * exp(σ * Z),  Z ~ N(0,1)

        We use a geometric (multiplicative) walk so the price stays positive
        and percentage moves are independent of price level.
        """
        z = self.rng.standard_normal()
        self.current_true_price *= np.exp(self.true_price_volatility * z)
        self.true_price_path.append(self.current_true_price)
        return self.current_true_price

    # ------------------------------------------------------------------
    # Order generation
    # ------------------------------------------------------------------

    def generate_noise_order(
        self,
        current_mid: float,
        timestamp:   int,
    ) -> Order:
        """
        Generate a single noise trader order.

        Noise traders:
          - Buy or sell with equal probability
          - Submit limit orders 70% of the time (±1 to ±5 ticks from mid)
          - Submit market orders 30% of the time
          - Quantity: uniform 1 to 10

        The ±1-to-5 tick placement around mid means noise limit orders
        usually rest close to the top of book.
        """
        self._noise_order_count += 1
        side = Side.BID if self.rng.random() < 0.5 else Side.ASK
        qty  = int(self.rng.integers(1, 11))   # uniform [1, 10]

        # Limit order 70%, market order 30%
        if self.rng.random() < 0.70:
            # Place 1-5 ticks away from mid
            ticks_away = int(self.rng.integers(1, 6))
            if side == Side.BID:
                price = current_mid - ticks_away * self.tick_size
            else:
                price = current_mid + ticks_away * self.tick_size

            price = self._round_tick(price)
            return Order(
                order_id    = 0,            # assigned by matching engine
                side        = side,
                order_type  = OrderType.LIMIT,
                price       = max(price, self.tick_size),
                quantity    = qty,
                trader_type = TraderType.NOISE,
            )
        else:
            # Market order
            price = 0.0 if side == Side.ASK else float("inf")
            return Order(
                order_id    = 0,
                side        = side,
                order_type  = OrderType.MARKET,
                price       = price,
                quantity    = qty,
                trader_type = TraderType.NOISE,
            )

    def generate_informed_order(
        self,
        current_mid:       float,
        current_true_price: float,
        timestamp:         int,
    ) -> Order:
        """
        Generate a single informed trader order.

        Informed traders:
          - Direction determined by true price vs mid:
            * true_price > mid → buy (asset is cheap relative to fair value)
            * true_price < mid → sell (asset is overpriced)
            * If equal: random direction (edge case)
          - Submit aggressive limit orders 80% of the time
            (1-2 ticks inside the spread → likely to cross and execute)
          - Market orders 20% of the time
          - Larger size: 5 to 20 units (they want to fully exploit information)

        The key difference from noise: direction is CORRELATED with true value.
        This is what causes adverse selection for the market maker.
        """
        self._informed_order_count += 1
        gap = current_true_price - current_mid

        if abs(gap) < self.tick_size:
            side = Side.BID if self.rng.random() < 0.5 else Side.ASK
        elif gap > 0:
            side = Side.BID   # true value > mid → buy
        else:
            side = Side.ASK   # true value < mid → sell

        qty = int(self.rng.integers(5, 21))   # uniform [5, 20]

        if self.rng.random() < 0.80:
            # Aggressive limit order: 1-2 ticks that will likely cross spread
            ticks_aggressive = int(self.rng.integers(1, 3))
            if side == Side.BID:
                price = current_mid + ticks_aggressive * self.tick_size
            else:
                price = current_mid - ticks_aggressive * self.tick_size

            price = self._round_tick(max(price, self.tick_size))
            return Order(
                order_id    = 0,
                side        = side,
                order_type  = OrderType.LIMIT,
                price       = price,
                quantity    = qty,
                trader_type = TraderType.INFORMED,
            )
        else:
            price = float("inf") if side == Side.BID else 0.0
            return Order(
                order_id    = 0,
                side        = side,
                order_type  = OrderType.MARKET,
                price       = price,
                quantity    = qty,
                trader_type = TraderType.INFORMED,
            )

    def generate_orders_for_step(
        self,
        current_mid:       float,
        current_true_price: float,
        timestamp:         int,
    ) -> List[Order]:
        """
        Generate all orders arriving in one time step.

        Process:
          1. Draw noise arrival count from Poisson(λ_noise)
          2. Draw informed arrival count from Poisson(λ_informed)
          3. Generate all individual orders
          4. Shuffle — orders within a step arrive in random sequence
             (important: prevents systematic advantage from arrival order)

        Returns list of Order objects ready for the matching engine.
        """
        n_noise    = self.rng.poisson(self.noise_arrival_rate)
        n_informed = self.rng.poisson(self.informed_arrival_rate)

        orders = []

        for _ in range(n_noise):
            orders.append(self.generate_noise_order(current_mid, timestamp))

        for _ in range(n_informed):
            orders.append(
                self.generate_informed_order(current_mid, current_true_price, timestamp)
            )

        # Shuffle to avoid any arrival-order bias
        self.rng.shuffle(orders)
        return orders

    def get_stats(self) -> dict:
        return {
            "total_noise_orders"   : self._noise_order_count,
            "total_informed_orders": self._informed_order_count,
            "true_price_start"     : self.true_price_path[0],
            "true_price_end"       : self.true_price_path[-1],
            "true_price_range"     : max(self.true_price_path) - min(self.true_price_path),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _round_tick(self, price: float) -> float:
        return round(round(price / self.tick_size) * self.tick_size, 10)

# Limit Order Book Simulator: Adverse Selection Analysis

A complete Python implementation of a realistic limit order book matching engine,
synthetic order flow model, and naive market maker with inventory management. The
simulation quantitatively demonstrates the fundamental trade-off in market making:
**spread capture vs. adverse selection loss**.

---

## The Central Question

Every market maker faces the same problem: they offer to buy and sell at all times,
earning the bid-ask spread. But they cannot distinguish between:

- **Noise traders** — people trading for random reasons (rebalancing, cash needs).
  Noise traders have no information advantage. Trading with them is profitable.

- **Informed traders** — people who know the true value of the asset is about to move.
  They sell to you just before the price falls, or buy from you just before it rises.
  Trading with them is systematically unprofitable — you sell cheap and buy expensive.

The market maker's fundamental problem is that **both types look identical at the
moment of execution**. They cannot screen out informed traders without also rejecting
noise traders — reducing their trading volume and spread capture.

This project shows, by simulation, exactly where this trade-off tips from profitable
to unprofitable.

---

## The Glosten-Milgrom Result (1985)

In their landmark 1985 paper, Glosten and Milgrom proved that in a rational market
with a mix of informed and uninformed traders, the **equilibrium bid-ask spread exactly
equals the expected adverse selection cost per trade**:

```
Optimal spread = 2 × π × E[|true_value - quote_price|]
```

Where π is the probability that any given arriving order is informed.

Implications:
- **Spreads widen** before earnings announcements (π spikes temporarily)
- **HFT market makers** cancel quotes within microseconds of news events (reduces π)
- **Dark pools** exist because they attract uninformed flow (low π, tight spreads)
- **Payment for order flow** is profitable because retail flow is nearly all uninformed

---

## Three Experiments

### Experiment 1: Low Informed Trading (λ_informed = 0.5, ~5% of flow)

Noise traders dominate. The market maker earns more from spread capture than it loses
to adverse selection. **MM is profitable.**

Key output:
```
Final MM P&L          : +$0.95
Spread capture        : +$2.81
Adverse selection     : -$0.42
```

### Experiment 2: High Informed Trading (λ_informed = 3.0, ~24% of flow)

Informed traders systematically trade against the MM's inventory. Adverse selection
losses exceed spread capture over the full simulation horizon. **MM is unprofitable.**

Key output:
```
Final MM P&L          : -$35.24
Spread capture        : +$43.62
Adverse selection     : -$23.94 (5-step attribution — understates true loss)
```

Note: The 5-step adverse selection attribution understates the true loss because
informed trading causes *persistent* price impact — the price keeps drifting against
the MM's position long after the 5-step measurement window.

### Experiment 3: Sensitivity Sweep (λ_informed from 0.1 to 5.0)

Finds the break-even informed arrival rate where MM P&L crosses from positive to
negative. The results closely match the Glosten-Milgrom prediction.

```
Break-even: λ_informed ≈ 1.07
Informed fraction at break-even: ≈ 10%

λ_informed   Final P&L   Status
0.5          +$0.95      ✓ Profitable
1.0          +$0.53      ✓ Profitable
1.5          -$3.36      ✗ Unprofitable
3.0          -$35.24     ✗ Unprofitable
```

---

## How the Matching Engine Works

### Price-Time Priority (FIFO)

Orders are matched by two rules:
1. **Price priority**: Better prices match first (higher bids, lower asks).
2. **Time priority**: Among equal prices, earlier orders match first.

### Execution Mechanics

When a buy limit order at price P arrives:
1. Check if `best_ask ≤ P` (the order "crosses the spread")
2. If yes: fill against the cheapest available asks, from best to worst
3. Any remaining unfilled quantity rests in the book as a passive limit order

**Trade price = the passive order's price** — the resting order always gets its
quoted price. The aggressor may receive a better price, but never worse.

### Data Structures

```
Bid side: sorted list of prices (ascending) → best bid = prices[-1]
Ask side: sorted list of prices (ascending) → best ask = prices[0]
Each price level: deque of Order objects (FIFO within price)
```

`bisect.insort` gives O(log n) price insertion. `deque.popleft()` gives O(1)
front removal (FIFO). Cancelled orders use **lazy deletion** — marked inactive,
skipped during matching.

---

## Market Maker Strategy

### Quote Placement

The MM continuously posts both a bid and an ask:
```
adjusted_mid = mid - inventory_skew * inventory + 0.5 * imbalance * tick_size
bid = adjusted_mid - base_spread_ticks * tick_size
ask = adjusted_mid + base_spread_ticks * tick_size
```

Key constraint: quotes are clipped to stay *inside* the current spread. If the
MM's new bid would cross an existing resting ask (making it an aggressor), it's
lowered to one tick below that ask. This ensures the MM always earns spread on
executions rather than paying it.

### Inventory Skewing

Based on Avellaneda & Stoikov (2008): when the MM has long inventory, shift
quotes downward to attract sellers and discourage more buys. This mean-reverts
inventory and limits directional exposure.

```
inventory = +10 (long 10 units)
inventory_adjustment = -0.01 × 10 = -$0.10
adjusted_mid shifted $0.10 below market mid
MM's ask is cheaper → more likely to sell inventory off
```

---

## P&L Decomposition

### Spread Capture

Per-trade contribution when the MM's passive order executes:
- Passive seller (ask is lifted): `price - mid_at_trade × quantity`
- Passive buyer (bid is hit): `mid_at_trade - price × quantity`

This is the "realized half-spread" — compensation for providing liquidity.

### Adverse Selection

5-step forward price impact against the MM's trade direction:
- MM bought: adverse selection = `-price_move × quantity` (loss if price falls)
- MM sold: adverse selection = `+price_move × quantity` (loss if price rises)

The gap between "net attributed P&L" and "actual final P&L" reveals longer-horizon
adverse selection — the full price impact of informed trades extends well beyond
5 steps.

---

## Order Flow Model

### True Price Process

```python
V_t = V_{t-1} × exp(σ × Z_t),  Z_t ~ N(0,1)
```

A geometric random walk (log-normal). σ = 0.001 per step (0.1% daily-ish).

### Noise Traders (λ_noise = 10 per step)

- Buy/sell with equal probability
- Limit orders 70% of the time, ±1 to ±5 ticks from mid
- Market orders 30%
- Quantity: 1–10 units

### Informed Traders (λ_informed = 0.5 or 3.0)

- Direction determined by `V_t` vs `mid`: buy if `V_t > mid`, else sell
- Aggressive limit orders 80% of the time (likely to cross spread)
- Market orders 20%
- Quantity: 5–20 units (want full exploitation of information)

---

## Project Structure

```
limit-order-book-simulator/
├── README.md                    ← You are here
├── requirements.txt             ← Dependencies
├── run.py                       ← Main experiment script
│
├── src/
│   ├── order.py                 ← Order, Trade dataclasses, Side/TraderType enums
│   ├── order_book.py            ← LOB data structure (price-time priority)
│   ├── matching_engine.py       ← Matching logic, trade generation
│   ├── order_flow_simulator.py  ← Noise and informed order generation
│   ├── market_maker.py          ← MM quoting, inventory skew, P&L attribution
│   └── simulation_runner.py     ← Main loop, sensitivity sweep
│
├── analytics/
│   └── pnl_analyzer.py          ← Post-simulation analytics, adverse selection events
│
├── visualizer/
│   └── plots.py                 ← LOBVisualizer: all charts
│
├── notebooks/
│   └── lob_deep_dive.ipynb      ← Interactive walkthrough
│
└── outputs/
    ├── charts/                  ← Generated PNG charts
    └── reports/                 ← (empty — this project uses tabular output)
```

---

## How to Install and Run

**1. Install dependencies:**
```bash
pip install -r requirements.txt
```

**2. Run all three experiments:**
```bash
python run.py
```

**3. Explore interactively:**
```bash
jupyter notebook notebooks/lob_deep_dive.ipynb
```

---

## Skills Demonstrated

- **Matching engine design**: Price-time priority, FIFO deques, lazy deletion
- **Market microstructure theory**: Adverse selection, Glosten-Milgrom model
- **Stochastic simulation**: Poisson arrivals, geometric Brownian motion
- **Inventory management**: Quote skewing, inventory caps
- **P&L attribution**: Spread capture vs adverse selection decomposition
- **Quantitative sensitivity analysis**: Break-even detection via parameter sweep

---

## Academic Foundation

### Glosten & Milgrom (1985)
> Glosten, L.R. & Milgrom, P.R. (1985). "Bid, Ask and Transaction Prices in a
> Specialist Market with Heterogeneously Informed Traders."
> *Journal of Financial Economics*, 14(1), 71-100.

The foundational adverse selection model. Proves that the spread is determined
entirely by the fraction of informed traders. Zero-profit condition for MM.

### Avellaneda & Stoikov (2008)
> Avellaneda, M. & Stoikov, S. (2008). "High-Frequency Trading in a Limit Order Book."
> *Quantitative Finance*, 8(3), 217-224.

Derives the optimal quoting strategy for a market maker facing inventory risk.
The "reservation price" / "indifference price" framework used here for inventory
skewing is a simplified version of their full stochastic control solution.

### Amihud & Mendelson (1986)
> Amihud, Y. & Mendelson, H. (1986). "Asset Pricing and the Bid-Ask Spread."
> *Journal of Financial Economics*, 17(2), 223-249.

Shows that the effective bid-ask spread — accounting for both immediate execution
costs and information costs — is a key determinant of asset returns.

---

## Honest Limitations

1. **Simplified order flow**: Real markets have many more order types (iceberg orders,
   reserve orders, IOC/FOK orders). Institutional flow is more complex than Poisson.

2. **Single informed type**: In reality, there is a spectrum of "informativeness."
   Some traders have small edges; others (e.g., someone with leaked earnings data)
   have massive edges.

3. **Static MM strategy**: A real market maker would dynamically adjust spread width
   based on observed adverse selection history. Adaptive strategies are more complex.

4. **No competition**: A real exchange has many market makers competing. Competition
   drives spreads to the GM break-even. Our single MM earns rents from its monopoly
   position.

5. **No latency**: HFT market making is fundamentally about cancellation speed —
   cancelling quotes before informed traders can hit them. This model has no latency.

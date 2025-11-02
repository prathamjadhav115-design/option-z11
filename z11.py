"""
illiquid_option_sim.py

Educational simulation of an illiquid option market with:
 - a market-maker (MM) that quotes bid/ask and manages inventory,
 - a human trader who intermittently places buy orders with increasing aggression,
 - visualization (live animation) of prices, quotes, inventory, and cumulative volume.

Dependencies:
 pip install numpy pandas matplotlib

Run:
 python illiquid_option_sim.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -----------------------
# Simulation parameters
# -----------------------
np.random.seed(42)

STEPS = 800             # number of simulated time steps (animation frames)
FAIR_INIT = 40.0        # initial fair value (₹)
MM_BID_INIT = 20.0      # extreme initial bid to represent illiquidity
MM_ASK_INIT = 80.0      # extreme initial ask
SPREAD_BASE = 4.0       # base half-spread placed around the desired mid
INVENTORY_LIMIT = 25.0  # inventory threshold for aggressive rebalancing
INV_SENSITIVITY = 0.12  # how inventory shifts the MM's quoted center
LIQUIDITY_FACTOR = 0.9  # lower -> less likely to trade (illiquidity)

# Human behaviour
HUMAN_AGGRESSION = 0.015   # increases willingness each time a buy fails
HUMAN_BASE_PROB = 0.04     # base chance of human acting per step
HUMAN_SIZE_MEAN = 1.0
HUMAN_SIZE_SD = 0.4

# Visualization params
FPS = 30
INTERVAL_MS = 100  # milliseconds between frames (animation speed)

# -----------------------
# State initialization
# -----------------------
time_idx = []
mm_bids = []
mm_asks = []
mid_prices = []
last_trade_prices = []
trade_volumes = []
cum_volume = []
fair_vals = []
human_prices = []
mm_inventory = []

fair_value = FAIR_INIT
mm_bid = MM_BID_INIT
mm_ask = MM_ASK_INIT
inventory = 0.0
cumulative_volume = 0.0
last_trade_price = fair_value
human_bid_price = 21.0  # human initial bid willingness

# -----------------------
# Simulation loop (pre-compute)
# -----------------------
for t in range(STEPS):
    time_idx.append(t)
    fair_vals.append(fair_value)
    mm_bids.append(mm_bid)
    mm_asks.append(mm_ask)
    mid_prices.append((mm_bid + mm_ask) / 2.0)
    last_trade_prices.append(last_trade_price)
    trade_volumes.append(0.0)
    cum_volume.append(cumulative_volume)
    human_prices.append(human_bid_price)
    mm_inventory.append(inventory)

    # -- Human decides to place a buy order --
    prob_buy = HUMAN_BASE_PROB + 0.001 * max(0, (human_bid_price - 20.0))
    if np.random.rand() < prob_buy * LIQUIDITY_FACTOR:
        size = max(0.1, np.random.normal(HUMAN_SIZE_MEAN, HUMAN_SIZE_SD))
        # If human bid >= MM ask -> immediate trade at MM ask (human lifts the offer)
        if human_bid_price >= mm_ask:
            trade_price = mm_ask
            inventory -= size       # MM sells -> inventory down
            cumulative_volume += size
            last_trade_price = trade_price
            trade_volumes[-1] = size
        # If human bid between bid and ask -> partial trade (negotiated)
        elif human_bid_price >= mm_bid + 0.4 * (mm_ask - mm_bid):
            # small partial fill at midpoint-like price
            executed = size * 0.6
            trade_price = (human_bid_price + mm_bid) / 2.0
            inventory -= executed
            cumulative_volume += executed
            last_trade_price = trade_price
            trade_volumes[-1] = executed
        else:
            # no trade; human becomes slightly more aggressive (raises bid)
            human_bid_price *= (1.0 + HUMAN_AGGRESSION * np.random.rand())
            trade_volumes[-1] = 0.0
    else:
        # no action this step
        trade_volumes[-1] = 0.0

    # -- Market-maker adjusts quotes based on inventory risk --
    shift = INV_SENSITIVITY * inventory
    desired_mid = fair_value - shift
    # mm_bid and mm_ask center around desired_mid with base spread, plus mild noise
    mm_bid = max(0.01, desired_mid - SPREAD_BASE + 0.05 * np.random.randn())
    mm_ask = max(mm_bid + 0.1, desired_mid + SPREAD_BASE + 0.05 * np.random.randn())

    # -- Random external news occasionally nudges fair value --
    if np.random.rand() < 0.007:
        fair_value += np.random.normal(0.0, 1.8)

    # -- Inventory rebalancing if limits breached (simple risk control) --
    if inventory > INVENTORY_LIMIT:
        sell_size = min(inventory - INVENTORY_LIMIT, 3.0)
        inventory -= sell_size
        last_trade_price = max(0.01, last_trade_price - 0.3)
        cumulative_volume += sell_size
        trade_volumes[-1] += sell_size
    elif inventory < -INVENTORY_LIMIT:
        buy_size = min(-inventory - INVENTORY_LIMIT, 3.0)
        inventory += buy_size
        last_trade_price = last_trade_price + 0.3
        cumulative_volume += buy_size
        trade_volumes[-1] += buy_size

    # -- Minor background noise to inventory (other small participants) --
    inventory += np.random.normal(0.0, 0.18)

    # -- Periodic human impatience bump --
    if t % 60 == 0 and t > 0:
        human_bid_price *= 1.04

# Build dataframe for inspection/plotting
df = pd.DataFrame({
    "time": time_idx,
    "fair_value": fair_vals,
    "mm_bid": mm_bids,
    "mm_ask": mm_asks,
    "mid_price": mid_prices,
    "last_trade": last_trade_prices,
    "human_bid": human_prices,
    "mm_inventory": mm_inventory,
    "cum_volume": cum_volume,
    "step_volume": trade_volumes
})

# -----------------------
# Live animation using matplotlib
# -----------------------
plt.style.use('seaborn-v0_8')  # visually pleasant default (no color hardcoding)
fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True,
                         gridspec_kw={'height_ratios': [2, 1, 1]})

ax_price = axes[0]
ax_inv = axes[1]
ax_vol = axes[2]

ax_price.set_title("Illiquid Option Market — Price & Quotes")
ax_price.set_ylabel("Price (₹)")
ax_inv.set_ylabel("MM Inventory (contracts)")
ax_vol.set_ylabel("Cumulative Volume")
ax_vol.set_xlabel("Time step")

# Initialize lines
line_last_trade, = ax_price.plot([], [], lw=1.8, label="Last trade", zorder=3)
line_mid, = ax_price.plot([], [], lw=1.0, label="MM mid", zorder=2)
line_bid, = ax_price.plot([], [], lw=0.8, label="MM bid", linestyle='--')
line_ask, = ax_price.plot([], [], lw=0.8, label="MM ask", linestyle='--')
line_fv, = ax_price.plot([], [], lw=1.0, label="Fair value", linestyle=':', zorder=1)
line_human, = ax_price.plot([], [], lw=0.8, label="Human bid", linestyle='-.')

line_inv, = ax_inv.plot([], [], lw=1.3)
line_cvol, = ax_vol.plot([], [], lw=1.6, color="tab:orange")

ax_price.legend(loc='upper left', fontsize='small')
ax_price.set_xlim(0, STEPS)
# set y-limits using data min/max with margins
all_prices = np.concatenate([df['last_trade'].values, df['mm_bid'].values, df['mm_ask'].values, df['fair_value'].values, df['human_bid'].values])
pmin, pmax = all_prices.min(), all_prices.max()
yrange = max(2.0, pmax - pmin)
ax_price.set_ylim(max(0.0, pmin - 0.08 * yrange), pmax + 0.12 * yrange)

ax_inv.set_xlim(0, STEPS)
inv_min, inv_max = df['mm_inventory'].min(), df['mm_inventory'].max()
ax_inv.set_ylim(inv_min - 1.0, inv_max + 1.0)
ax_vol.set_xlim(0, STEPS)
ax_vol.set_ylim(0.0, df['cum_volume'].max() * 1.1 + 0.5)

# Animation update function
def update(frame):
    x = df['time'].values[:frame+1]
    line_last_trade.set_data(x, df['last_trade'].values[:frame+1])
    line_mid.set_data(x, df['mid_price'].values[:frame+1])
    line_bid.set_data(x, df['mm_bid'].values[:frame+1])
    line_ask.set_data(x, df['mm_ask'].values[:frame+1])
    line_fv.set_data(x, df['fair_value'].values[:frame+1])
    line_human.set_data(x, df['human_bid'].values[:frame+1])
    line_inv.set_data(x, df['mm_inventory'].values[:frame+1])
    line_cvol.set_data(x, df['cum_volume'].values[:frame+1])

    # dynamic text annotations for current state
    ax_price.collections.clear()
    current_info = (
        f"t={frame}  Last={df['last_trade'].values[frame]:.2f}  "
        f"MM_bid={df['mm_bid'].values[frame]:.2f}  MM_ask={df['mm_ask'].values[frame]:.2f}  "
        f"Fair={df['fair_value'].values[frame]:.2f}"
    )
    ax_price.set_title("Illiquid Option Market — Price & Quotes\n" + current_info, fontsize=10)

    return (line_last_trade, line_mid, line_bid, line_ask, line_fv, line_human, line_inv, line_cvol)

anim = FuncAnimation(fig, update, frames=len(df), interval=INTERVAL_MS, blit=False)

# Display the animation in a blocking way
plt.tight_layout()
plt.show()

# -----------------------
# Summary stats printed after the animation window is closed
# -----------------------
print("\nSimulation complete — summary (final rows):\n")
print(df.tail(8).to_string(index=False))
print("\nQuick stats:")
print(f"Total cumulative volume: {df['cum_volume'].iloc[-1]:.3f}")
print(f"Final MM inventory: {df['mm_inventory'].iloc[-1]:.3f}")
print(f"Final fair value: {df['fair_value'].iloc[-1]:.2f}")

# Optionally, save the DataFrame to CSV for further offline analysis:
# df.to_csv("illiquid_option_sim_results.csv", index=False)

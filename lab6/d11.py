"""Step 10 (D11, D12): order estimation by merging, from M = 9 down to 1.

Run from lab6/ with the sp26_compimaging environment:
    python d11.py | tee outputs/d11.log
Writes pix/d11_mdl_iterations.png, pix/d12_mdl_order.png, and outputs/step10.npz.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lab6 import load_data, log_likelihood, estimate_order

HERE = Path(__file__).resolve().parent
MAX_ORDER = 9
NUM_ITERATIONS = 20
BLUE, ORANGE = "#0072B2", "#D55E00"

Y, x = load_data()
mdl_by_order, parameters, trace = estimate_order(Y, MAX_ORDER, Y[:MAX_ORDER], NUM_ITERATIONS)
orders = np.arange(1, MAX_ORDER + 1)
mdl_values = np.array([mdl_by_order[M] for M in orders])
costs = np.array([-log_likelihood(Y, *parameters[M]) for M in orders])
M_hat = int(orders[mdl_values.argmin()])

print(f"Step 10: M_o = {MAX_ORDER}, {NUM_ITERATIONS} EM iterations per order")
print("  M    cost         MDL        MDL after the merge into M")
for M, iters, values in trace:
    print(f"  {M}    {costs[M - 1]:.3f}    {mdl_by_order[M]:.3f}    {values[0]:.3f}")
print(f"M_hat = {M_hat}, MDL = {mdl_values.min():.3f}")
w, mu, R = parameters[3]
print("M = 3 model: weights", w.tolist(), "means", mu.tolist())

np.savez(HERE / "outputs" / "step10.npz", orders=orders, mdl=mdl_values, cost=costs,
         **{f"weights_{M}": parameters[M][0].numpy() for M in orders},
         **{f"means_{M}": parameters[M][1].numpy() for M in orders},
         **{f"covariances_{M}": parameters[M][2].numpy() for M in orders})

# D11: MDL against the cumulative number of EM iterations, with the merges marked.
fig, ax = plt.subplots(figsize=(5.25, 3.6))
for k, (M, iters, values) in enumerate(trace):
    ax.plot(iters, values, "-", color=BLUE, marker="o", markersize=2.2, linewidth=0.9,
            label="after each EM iteration" if k == 0 else None)
    if k > 0:                      # the merge into order M: two points at one iteration count
        prev = trace[k - 1][2][-1]
        ax.plot([iters[0], iters[0]], [prev, values[0]], "-", color=ORANGE, linewidth=0.9)
        ax.plot(iters[0], values[0], "D", color=ORANGE, markersize=4, zorder=3,
                label="immediately after a merge" if k == 1 else None)
        ax.axvline(iters[0], color="gray", linestyle=":", linewidth=0.6, zorder=0)
ymin, ymax = 1880, 2160
for M, iters, values in trace:
    ax.text(iters[0] + NUM_ITERATIONS / 2, ymin + 6, f"$M$={M}", ha="center", fontsize=7)
ax.set_ylim(ymin, ymax)
ax.set_xlim(-3, MAX_ORDER * NUM_ITERATIONS + 3)
ax.set_xticks(np.arange(0, MAX_ORDER * NUM_ITERATIONS + 1, NUM_ITERATIONS))
ax.set_xlabel("cumulative EM iterations")
ax.set_ylabel(r"$MDL(M, \theta)$")
ax.grid(True, axis="y", linewidth=0.3, alpha=0.5)
ax.legend(frameon=False, fontsize=8, loc="upper center")
fig.tight_layout()
fig.savefig(HERE / "pix" / "d11_mdl_iterations.png", dpi=300)
print(f"D11: MDL at the initialization = {trace[0][2][0]:.3f} (above the plotted range "
      f"[{ymin}, {ymax}]); after iteration 1 = {trace[0][2][1]:.3f}")

# D12: MDL(M) against M, with M_hat labeled.
fig, ax = plt.subplots(figsize=(5.25, 3.2))
ax.plot(orders, mdl_values, "-o", color=BLUE, markersize=4, linewidth=1.2)
ax.plot(M_hat, mdl_values.min(), "o", color=ORANGE, markersize=8, zorder=3)
ax.annotate(rf"$\hat{{M}} = {M_hat}$" + f"\nMDL = {mdl_values.min():.1f}",
            xy=(M_hat, mdl_values.min()), xytext=(M_hat + 0.9, mdl_values.min() + 70),
            fontsize=9, arrowprops=dict(arrowstyle="->", color="black", linewidth=0.8))
ax.set_xticks(orders)
ax.set_xlabel("number of clusters $M$")
ax.set_ylabel(r"$MDL(M)$")
ax.grid(True, linewidth=0.3, alpha=0.5)
fig.tight_layout()
fig.savefig(HERE / "pix" / "d12_mdl_order.png", dpi=300)

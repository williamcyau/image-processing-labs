"""Step 8 (D5): fit the mixture with M = 3 and plot the cost against iteration.

Run from lab6/ with the sp26_compimaging environment:
    python d5.py | tee outputs/d5.log
Writes pix/d5_cost.png and outputs/step8.npz (the fitted parameters, for D6 and D7).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lab6 import DTYPE, TRUE_MU, load_data, run_em, match_components

HERE = Path(__file__).resolve().parent
M = 3
NUM_ITERATIONS = 20

Y, x = load_data()
p = Y.shape[1]

# Initialization (11): equal weights, identity covariances, means = first three samples.
weights0 = torch.full((M,), 1.0 / M, dtype=DTYPE)
means0 = Y[:M].clone()
covariances0 = torch.eye(p, dtype=DTYPE).repeat(M, 1, 1)

weights, means, covariances, lls = run_em(Y, weights0, means0, covariances0, NUM_ITERATIONS)
cost = -np.array(lls)                     # cost[k] is the cost after iteration k; cost[0] is the start
perm = match_components(means, TRUE_MU)   # estimated component perm[m] pairs with true component m

print(f"Step 8: M = {M}, {NUM_ITERATIONS} iterations, initial means = first {M} samples")
print("initial means:", means0.tolist())
print("iteration   cost            change")
for k in range(NUM_ITERATIONS + 1):
    change = "" if k == 0 else f"{cost[k] - cost[k - 1]:+.6e}"
    print(f"{k:5d}       {cost[k]:.6f}    {change}")
print(f"cost change at iteration {NUM_ITERATIONS}: {cost[-1] - cost[-2]:+.6e}")
print("pairing (estimated component for true component 0, 1, 2):", perm)

np.savez(HERE / "outputs" / "step8.npz", weights=weights.numpy(), means=means.numpy(),
         covariances=covariances.numpy(), cost=cost, perm=np.array(perm))

iters = np.arange(1, NUM_ITERATIONS + 1)
fig, ax = plt.subplots(figsize=(5.25, 3.0))
ax.plot(iters, cost[1:], "-o", color="#0072B2", markersize=3.5, linewidth=1.2)
ax.set_xlabel("iteration")
ax.set_ylabel(r"cost $-\log p(y \mid M, \theta)$")
ax.set_xticks(np.arange(2, NUM_ITERATIONS + 1, 2))
ax.set_xlim(0.5, NUM_ITERATIONS + 0.5)
ax.grid(True, linewidth=0.3, alpha=0.5)
fig.tight_layout()
fig.savefig(HERE / "pix" / "d5_cost.png", dpi=300)

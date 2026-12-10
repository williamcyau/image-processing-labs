"""Step 9 (D8): five random starts with M = 3, compared with the Step 8 run.

Run from lab6/ after d5.py, with the sp26_compimaging environment:
    python d8.py | tee outputs/d8.log
Reads outputs/step8.npz. Writes pix/d8_costs.png, outputs/d8_table.tex, and
outputs/step9.npz (the five fits, for D9).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lab6 import DTYPE, load_data, run_em

HERE = Path(__file__).resolve().parent
M = 3
NUM_ITERATIONS = 20
SEEDS = (0, 1, 2, 3, 4)
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")   # colorblind-safe (Okabe-Ito)

Y, x = load_data()
N, p = Y.shape
cost8 = np.load(HERE / "outputs" / "step8.npz")["cost"]

costs, fits = {}, {}
for s in SEEDS:
    idx = np.random.default_rng(s).choice(N, size=M, replace=False)
    weights0 = torch.full((M,), 1.0 / M, dtype=DTYPE)          # as in (11)
    means0 = Y[torch.from_numpy(idx)].clone()
    covariances0 = torch.eye(p, dtype=DTYPE).repeat(M, 1, 1)   # as in (11)
    weights, means, covariances, lls = run_em(Y, weights0, means0, covariances0, NUM_ITERATIONS)
    costs[s] = -np.array(lls)
    fits[s] = (weights.numpy(), means.numpy(), covariances.numpy())
    print(f"s = {s}: idx = {idx.tolist()}, true classes of the initial means = {x[idx].tolist()}, "
          f"final cost = {costs[s][-1]:.3f}, last change = {costs[s][-1] - costs[s][-2]:+.3e}")
print(f"Step 8 (first three samples): final cost = {cost8[-1]:.3f}")

np.savez(HERE / "outputs" / "step9.npz",
         weights=np.stack([fits[s][0] for s in SEEDS]),
         means=np.stack([fits[s][1] for s in SEEDS]),
         covariances=np.stack([fits[s][2] for s in SEEDS]),
         cost=np.stack([costs[s] for s in SEEDS]), seeds=np.array(SEEDS))

rows = [rf"    Step 8 (first three samples) & ${cost8[-1]:.3f}$ \\"]
rows += [rf"    Random start $s = {s}$ & ${costs[s][-1]:.3f}$ \\" for s in SEEDS]
(HERE / "outputs" / "d8_table.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lr@{}}", r"    \hline",
    r"    Run & Cost after 20 iterations \\", r"    \hline", *rows, r"    \hline",
    r"\end{tabular}", ""]))

iters = np.arange(1, NUM_ITERATIONS + 1)
fig, ax = plt.subplots(figsize=(5.25, 3.4))
ax.plot(iters, cost8[1:], "-", color="black", linewidth=1.6, label="Step 8")
for s, c, mk in zip(SEEDS, COLORS, ("o", "s", "^", "D", "v")):
    ax.plot(iters, costs[s][1:], "-", color=c, marker=mk, markersize=3, linewidth=1.1,
            label=f"$s = {s}$")
ax.set_xlabel("iteration")
ax.set_ylabel(r"cost $-\log p(y \mid M, \theta)$")
ax.set_xticks(np.arange(2, NUM_ITERATIONS + 1, 2))
ax.set_xlim(0.5, NUM_ITERATIONS + 0.5)
ax.grid(True, linewidth=0.3, alpha=0.5)
ax.legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(HERE / "pix" / "d8_costs.png", dpi=300)

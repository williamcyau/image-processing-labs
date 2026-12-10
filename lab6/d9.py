"""Step 9 (D9): hard-label scatter plots of the five random starts.

Run from lab6/ after d8.py, with the sp26_compimaging environment:
    python d9.py | tee outputs/d9.log
Reads outputs/step9.npz. Writes pix/d9_scatter.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lab6 import TRUE_MU, load_data, e_step, match_components

HERE = Path(__file__).resolve().parent
COLORS = ("#0072B2", "#D55E00", "#009E73")   # same class colors as D1
MARKERS = ("o", "s", "^")

Y, x = load_data()
Yn = Y.numpy()
fit = np.load(HERE / "outputs" / "step9.npz")

fig, axes = plt.subplots(3, 2, figsize=(5.25, 6.4), sharex=True, sharey=True)
axes = axes.ravel()
for k, s in enumerate(fit["seeds"]):
    weights = torch.from_numpy(fit["weights"][k])
    means = torch.from_numpy(fit["means"][k])
    covariances = torch.from_numpy(fit["covariances"][k])
    # Number (and color) each component by the true component it is paired with.
    perm = match_components(means, TRUE_MU)
    weights, means, covariances = weights[perm], means[perm], covariances[perm]
    x_hat = e_step(Y, weights, means, covariances).argmax(dim=1)
    cost = fit["cost"][k, -1]
    print(f"s = {s}: final cost = {cost:.3f}, disagreement = {(x_hat != x).double().mean().item():.3f}")
    for m in range(len(weights)):
        print(f"   component {m}: {(x_hat == m).sum().item():3d} samples, pi = {weights[m].item():.3f}, "
              f"mean = [{means[m, 0].item():+.3f}, {means[m, 1].item():+.3f}], "
              f"true-class counts = {[((x_hat == m) & (x == j)).sum().item() for j in range(3)]}")
    ax = axes[k]
    xh = x_hat.numpy()
    for m in range(len(weights)):
        Ym = Yn[xh == m]
        ax.scatter(Ym[:, 0], Ym[:, 1], s=5, c=COLORS[m], marker=MARKERS[m], linewidths=0,
                   alpha=0.8, label=rf"$\hat{{x}}_n = {m}$")
    ax.scatter(means[:, 0], means[:, 1], s=70, marker="X", c="black", edgecolors="white",
               linewidths=0.7, zorder=3, label="estimated means")
    ax.set_aspect("equal")
    ax.set_title(f"$s = {s}$, cost {cost:.3f}", fontsize=9)
    ax.grid(True, linewidth=0.3, alpha=0.5)
    ax.tick_params(labelsize=8)
    ax.tick_params(labelbottom=True)
for ax in axes[[0, 2, 4]]:
    ax.set_ylabel("$y_2$")
for ax in axes[[3, 4]]:
    ax.set_xlabel("$y_1$")
handles, labels = axes[0].get_legend_handles_labels()
axes[5].axis("off")
axes[5].legend(handles, labels, frameon=False, fontsize=9, loc="center")
fig.tight_layout()
fig.savefig(HERE / "pix" / "d9_scatter.png", dpi=300)

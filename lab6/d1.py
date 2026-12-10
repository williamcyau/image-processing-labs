"""D1 (Step 4): generate the data set once, save it, and plot it by true class.

Run from lab6/ with the sp26_compimaging environment:
    python d1.py | tee outputs/d1.log
Writes data.npz and pix/d1_scatter.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lab6 import TRUE_PI, TRUE_MU, TRUE_R, generate_data, save_data, load_data

HERE = Path(__file__).resolve().parent
SEED = 0
N = 500
COLORS = ("#0072B2", "#D55E00", "#009E73")   # colorblind-safe (Okabe-Ito)
MARKERS = ("o", "s", "^")

rng = np.random.default_rng(SEED)
y, x = generate_data(N, TRUE_PI, TRUE_MU, TRUE_R, rng)
save_data(y, x)
y, x = load_data()
y, x = y.numpy(), x.numpy()

print(f"generator: np.random.default_rng({SEED}), N = {N}")
print(f"y shape {tuple(y.shape)} {y.dtype}, x shape {tuple(x.shape)} {x.dtype}")
for m in range(len(TRUE_PI)):
    ym = y[x == m]
    print(f"class {m}: N_m = {len(ym):3d}, fraction = {len(ym) / N:.3f}, "
          f"sample mean = [{ym[:, 0].mean():+.3f}, {ym[:, 1].mean():+.3f}]")

fig, ax = plt.subplots(figsize=(5.25, 3.6))
for m in range(len(TRUE_PI)):
    ym = y[x == m]
    ax.scatter(ym[:, 0], ym[:, 1], s=9, c=COLORS[m], marker=MARKERS[m],
               linewidths=0, alpha=0.8, label=f"class {m} ($N_{m}$ = {len(ym)})")
ax.set_aspect("equal")
ax.set_xlabel("$y_1$")
ax.set_ylabel("$y_2$")
ax.grid(True, linewidth=0.3, alpha=0.5)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(HERE / "pix" / "d1_scatter.png", dpi=300)

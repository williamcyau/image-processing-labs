"""Step 8 (D6, D7): parameter table against the truth, and the hard-label scatter plot.

Run from lab6/ after d5.py, with the sp26_compimaging environment:
    python d6.py | tee outputs/d6.log
Reads outputs/step8.npz. Writes outputs/d6_table.tex and pix/d7_scatter.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lab6 import TRUE_PI, TRUE_MU, TRUE_R, load_data, e_step

HERE = Path(__file__).resolve().parent
COLORS = ("#0072B2", "#D55E00", "#009E73")   # same class colors as D1
MARKERS = ("o", "s", "^")

Y, x = load_data()
fit = np.load(HERE / "outputs" / "step8.npz")
perm = fit["perm"].tolist()                  # estimated component perm[m] pairs with true component m
# Reorder the estimate so that component m corresponds to true component m.
weights = torch.from_numpy(fit["weights"])[perm]
means = torch.from_numpy(fit["means"])[perm]
covariances = torch.from_numpy(fit["covariances"])[perm]
M = len(weights)

# D6: estimated against true parameters.
print("D6: estimated (est) against true parameters; pairing", perm)
rows = []
for m in range(M):
    e = (weights[m].item(), *means[m].tolist(), covariances[m, 0, 0].item(),
         covariances[m, 0, 1].item(), covariances[m, 1, 1].item())
    t = (TRUE_PI[m].item(), *TRUE_MU[m].tolist(), TRUE_R[m, 0, 0].item(),
         TRUE_R[m, 0, 1].item(), TRUE_R[m, 1, 1].item())
    print(f"  m = {m}  est : pi {e[0]:.3f}  mu [{e[1]:+.3f}, {e[2]:+.3f}]  "
          f"R [[{e[3]:.3f}, {e[4]:+.3f}], [{e[4]:+.3f}, {e[5]:.3f}]]")
    print(f"         true: pi {t[0]:.3f}  mu [{t[1]:+.3f}, {t[2]:+.3f}]  "
          f"R [[{t[3]:.3f}, {t[4]:+.3f}], [{t[4]:+.3f}, {t[5]:.3f}]]")
    for name, v in (("Estimated", e), ("True", t)):
        lead = rf"\multirow{{2}}{{*}}{{{m}}}" if name == "Estimated" else ""
        rows.append(
            rf"    {lead} & {name} & ${v[0]:.3f}$ & "
            rf"$\begin{{bmatrix}} {v[1]:.3f} \\ {v[2]:.3f} \end{{bmatrix}}$ & "
            rf"$\begin{{bmatrix}} {v[3]:.3f} & {v[4]:.3f} \\ {v[4]:.3f} & {v[5]:.3f} \end{{bmatrix}}$ \\"
            + ("[2.2ex]" if name == "Estimated" else "[2.2ex]\n    \\hline"))
table = "\n".join([
    r"\begin{tabular}{@{}clccc@{}}",
    r"    \hline",
    r"    $m$ & & $\pi_m$ & $\mu_m$ & $R_m$ \\",
    r"    \hline",
    *rows,
    r"\end{tabular}", ""])
(HERE / "outputs" / "d6_table.tex").write_text(table)

# D7: hard labels x_hat_n = argmax_m P[n,m], in the true-component numbering.
P = e_step(Y, weights, means, covariances)
x_hat = P.argmax(dim=1)
wrong = x_hat != x
print(f"D7: hard labels disagree with the true labels for {wrong.sum().item()} of {len(x)} "
      f"samples, fraction {wrong.double().mean().item():.3f}")
for m in range(M):
    print(f"  component {m}: {(x_hat == m).sum().item()} samples, "
          f"{(wrong & (x == m)).sum().item()} of true class {m} mislabeled")

Yn, xh = Y.numpy(), x_hat.numpy()
fig, ax = plt.subplots(figsize=(5.25, 3.6))
for m in range(M):
    Ym = Yn[xh == m]
    ax.scatter(Ym[:, 0], Ym[:, 1], s=9, c=COLORS[m], marker=MARKERS[m], linewidths=0,
               alpha=0.8, label=rf"$\hat{{x}}_n = {m}$ ({len(Ym)} samples)")
ax.scatter(means[:, 0], means[:, 1], s=110, marker="X", c="black", edgecolors="white",
           linewidths=0.8, zorder=3, label="estimated means")
ax.set_aspect("equal")
ax.set_xlabel("$y_1$")
ax.set_ylabel("$y_2$")
ax.grid(True, linewidth=0.3, alpha=0.5)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(HERE / "pix" / "d7_scatter.png", dpi=300)

"""D5: Task 6b, a GMRF sample beside a QGGMRF sample at sigma_x = 0.05.

Run from lab7/ with the sp26_compimaging environment, after d1.py and d3.py:
    python d5.py | tee outputs/d5.log
Writes pix/d5_gmrf_vs_qggmrf.png.

Draws nothing new. The GMRF sample is the D1 sample at sigma_x = 0.05
(outputs/d1_gmrf_sigma_x_0.05.pt, 200 Gibbs sweeps). The QGGMRF sample is the
Task 6a run at the best proposal width, sigma_prop = 0.2
(outputs/d3_qggmrf_sigma_prop_0.2.pt, 300 Metropolis sweeps, p = 1.2, q = 2, T = 0.1).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

HERE = Path(__file__).resolve().parent
SIGMA_X = 0.05
BEST_SIGMA_PROP = 0.2                     # best width of Task 6a (D4)
CROP = (slice(96, 160), slice(96, 160))   # rows, columns of the zoomed region


def difference_stats(x):
    """Return the std and the kurtosis of the horizontal and vertical neighbor differences."""
    d = torch.cat([(x[:, 1:] - x[:, :-1]).flatten(), (x[1:, :] - x[:-1, :]).flatten()])
    d = d - d.mean()
    std = d.std().item()
    kurtosis = ((d ** 4).mean() / (d ** 2).mean() ** 2).item()
    return std, kurtosis, (d.abs() > 3 * std).double().mean().item()


def main():
    (HERE / "pix").mkdir(exist_ok=True)
    gmrf = torch.load(HERE / "outputs" / f"d1_gmrf_sigma_x_{SIGMA_X}.pt")
    qggmrf = torch.load(HERE / "outputs" / f"d3_qggmrf_sigma_prop_{BEST_SIGMA_PROP}.pt")["x"]
    samples = [("GMRF", gmrf), ("QGGMRF", qggmrf)]

    print("Task 6b")
    print(f"  sigma_x = {SIGMA_X}, QGGMRF sample from sigma_prop = {BEST_SIGMA_PROP}")
    print("  neighbor differences: horizontal and vertical pairs; kurtosis is 3 for a Gaussian")
    print(f"  {'prior':<8}{'std(x-mean)':>13}{'display min':>13}{'display max':>13}"
          f"{'diff std':>10}{'diff kurtosis':>15}{'frac |diff|>3 std':>19}")

    # Top row: full samples. Bottom row: the region CROP, on the same gray scale.
    fig, axes = plt.subplots(2, 2, figsize=(4.0, 4.25), constrained_layout=True)
    for j, (name, x) in enumerate(samples):
        xc = x - x.mean()            # neither prior constrains the image mean (D2)
        lo, hi = xc.min().item(), xc.max().item()
        std, kurtosis, tail = difference_stats(x)
        print(f"  {name:<8}{xc.std().item():>13.4f}{lo:>13.4f}{hi:>13.4f}"
              f"{std:>10.4f}{kurtosis:>15.2f}{tail:>19.4f}")

        axes[0, j].imshow(xc.numpy(), cmap="gray_r", vmin=lo, vmax=hi, interpolation="nearest")
        axes[0, j].set_title(f"{name}, [{lo:.3f}, {hi:.3f}]", fontsize=8)
        r, c = CROP
        axes[0, j].add_patch(plt.Rectangle((c.start, r.start), c.stop - c.start, r.stop - r.start,
                                           fill=False, edgecolor="tab:red", linewidth=0.6))
        axes[1, j].imshow(xc[CROP].numpy(), cmap="gray_r", vmin=lo, vmax=hi, interpolation="nearest")
        for ax in axes[:, j]:
            ax.set_xticks([])
            ax.set_yticks([])

    out = HERE / "pix" / "d5_gmrf_vs_qggmrf.png"
    fig.savefig(out, dpi=400)
    print(f"  wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()

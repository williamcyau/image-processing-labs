"""D1: Task 3a, Gibbs samples from the GMRF prior for three values of sigma_x.

Run from lab7/ with the sp26_compimaging environment:
    python d1.py | tee outputs/d1.log
Writes pix/d1_gmrf_samples.png and outputs/d1_gmrf_sigma_x_<value>.pt
(the raw samples, before the mean is removed; D5 reuses sigma_x = 0.05).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from lab7 import gibbs_sweep_gmrf

HERE = Path(__file__).resolve().parent
SEED = 42                      # set once; the three runs draw from one stream, in the order of SIGMA_X
SHAPE = (256, 256)
SIGMA_X = (0.05, 0.01, 0.2)    # prior scales of Task 3a, in the order of the lab page
NUM_SWEEPS = 200


def main():
    (HERE / "pix").mkdir(exist_ok=True)
    (HERE / "outputs").mkdir(exist_ok=True)
    torch.manual_seed(SEED)

    print("Task 3a")
    print(f"  seed = {SEED}, shape = {SHAPE}, start x = 0, {NUM_SWEEPS} sweeps per run")
    print(f"  {'sigma_x':>8}{'mean(x)':>11}{'std(x-mean)':>13}{'display min':>13}{'display max':>13}")

    fig, axes = plt.subplots(1, 3, figsize=(5.24, 2.0), constrained_layout=True)
    for ax, sigma_x in zip(axes, SIGMA_X):
        x = torch.zeros(SHAPE, dtype=torch.float64)
        for _ in range(NUM_SWEEPS):
            x = gibbs_sweep_gmrf(x, sigma_x)
        torch.save(x, HERE / "outputs" / f"d1_gmrf_sigma_x_{sigma_x}.pt")

        # The prior does not constrain the image mean, so the mean wanders
        # (Task 3b). Remove it, then let the gray scale fill [min, max].
        mean = x.mean().item()
        xc = x - mean
        lo, hi = xc.min().item(), xc.max().item()
        print(f"  {sigma_x:>8}{mean:>11.4f}{xc.std().item():>13.4f}{lo:>13.4f}{hi:>13.4f}")

        ax.imshow(xc.numpy(), cmap="gray_r", vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(rf"$\sigma_x = {sigma_x}$", fontsize=8)
        ax.set_xlabel(f"[{lo:.3f}, {hi:.3f}]", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])

    out = HERE / "pix" / "d1_gmrf_samples.png"
    fig.savefig(out, dpi=400)
    print(f"  wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()

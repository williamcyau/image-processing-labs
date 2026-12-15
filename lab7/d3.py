"""D3 and D4: Task 6a, Metropolis samples from the QGGMRF prior for three proposal widths.

Run from lab7/ with the sp26_compimaging environment:
    python d3.py | tee outputs/d3.log
Writes pix/d3_qggmrf_samples.png (D3), pix/d4_energy.pdf (D4), and
outputs/d3_qggmrf_sigma_prop_<value>.pt (raw sample, acceptance and energy histories).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from lab7 import metropolis_sweep_qggmrf, qggmrf_energy

HERE = Path(__file__).resolve().parent
SEED = 42                        # set once; the three runs draw from one stream, in the order of SIGMA_PROP
SHAPE = (256, 256)
SIGMA_X = 0.05
P, Q, T = 1.2, 2.0, 0.1          # QGGMRF parameters as printed on the Lab 7 page (CLAUDE.md)
SIGMA_PROP = (0.002, 0.02, 0.2)  # proposal standard deviations of Task 6a
NUM_SWEEPS = 300


def main():
    (HERE / "pix").mkdir(exist_ok=True)
    (HERE / "outputs").mkdir(exist_ok=True)
    torch.manual_seed(SEED)

    print("Task 6a")
    print(f"  seed = {SEED}, shape = {SHAPE}, start x = 0, sigma_x = {SIGMA_X}, "
          f"p = {P}, q = {Q}, T = {T}, {NUM_SWEEPS} sweeps per run")

    runs = []
    for sigma_prop in SIGMA_PROP:
        x = torch.zeros(SHAPE, dtype=torch.float64)
        accept_hist, energy_hist = [], []
        for _ in range(NUM_SWEEPS):
            x, accept_rate = metropolis_sweep_qggmrf(x, SIGMA_X, P, Q, T, sigma_prop)
            accept_hist.append(accept_rate)
            energy_hist.append(qggmrf_energy(x, SIGMA_X, P, Q, T))
        torch.save({"x": x, "accept": accept_hist, "energy": energy_hist},
                   HERE / "outputs" / f"d3_qggmrf_sigma_prop_{sigma_prop}.pt")
        runs.append((sigma_prop, x, accept_hist, energy_hist))

    print(f"  {'sigma_prop':>10}{'accept (all)':>14}{'accept (last 100)':>19}{'mean(x)':>10}"
          f"{'std(x-mean)':>13}{'display min':>13}{'display max':>13}")
    fig, axes = plt.subplots(1, 3, figsize=(5.24, 2.15), constrained_layout=True)
    for ax, (sigma_prop, x, accept_hist, energy_hist) in zip(axes, runs):
        # The QGGMRF prior, like the GMRF, does not constrain the image mean.
        # Remove it, then let the gray scale fill [min, max].
        xc = x - x.mean()
        lo, hi = xc.min().item(), xc.max().item()
        acc_all = sum(accept_hist) / NUM_SWEEPS
        acc_last = sum(accept_hist[-100:]) / 100
        print(f"  {sigma_prop:>10}{acc_all:>14.4f}{acc_last:>19.4f}{x.mean().item():>10.4f}"
              f"{xc.std().item():>13.4f}{lo:>13.4f}{hi:>13.4f}")

        ax.imshow(xc.numpy(), cmap="gray_r", vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(rf"$\sigma_{{\mathrm{{prop}}}} = {sigma_prop}$", fontsize=8)
        ax.set_xlabel(f"acceptance rate {acc_all:.3f}\n[{lo:.3f}, {hi:.3f}]", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    out = HERE / "pix" / "d3_qggmrf_samples.png"
    fig.savefig(out, dpi=400)
    print(f"  wrote {out.relative_to(HERE)}")

    print(f"  energy u(x) after sweep:")
    print(f"  {'sigma_prop':>10}" + "".join(f"{k:>12}" for k in (1, 10, 50, 100, 200, 300)))
    fig, ax = plt.subplots(figsize=(4.0, 2.4), constrained_layout=True)
    for sigma_prop, x, accept_hist, energy_hist in runs:
        print(f"  {sigma_prop:>10}" + "".join(f"{energy_hist[k - 1]:>12.1f}" for k in (1, 10, 50, 100, 200, 300)))
        ax.semilogy(range(1, NUM_SWEEPS + 1), energy_hist, linewidth=0.9,
                    label=rf"$\sigma_{{\mathrm{{prop}}}} = {sigma_prop}$")
    ax.set_xlabel("sweep", fontsize=8)
    ax.set_ylabel(r"energy $u(x)$", fontsize=8)
    ax.set_xlim(0, NUM_SWEEPS)
    ax.tick_params(labelsize=7)
    # Legend from the largest width to the smallest, matching the curves top to bottom.
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], fontsize=7, frameon=False)
    out = HERE / "pix" / "d4_energy.pdf"
    fig.savefig(out)
    print(f"  wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()

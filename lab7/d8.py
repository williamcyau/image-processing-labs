"""D8: Task 8a, posterior energy from two starting points.

Run from lab7/ with the sp26_compimaging environment:
    python d8.py | tee outputs/d8.log
Writes pix/d8_energy_two_starts.pdf and outputs/d8_energy.pt (the two histories).

Same problem as d6.py: same crop, same seed, hence the same data y.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from lab7 import gibbs_sweep_posterior, posterior_energy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lab3"))
from lab3 import load_pgm  # noqa: E402

SEED = 42                                   # one stream: the noise, then the x = y chain, then the x = 0 chain
CROP = (slice(96, 352), slice(384, 640))    # rows, columns of the 256 x 256 crop of kodim23 (as in d6.py)
SIGMA_W = 0.05
SIGMA_X = 0.05
NUM_SWEEPS = 500
NUM_BURN = 100                              # the burn-in used in Task 7a, marked on the plot


def run_chain(x, y):
    """Run NUM_SWEEPS Gibbs sweeps from x and return the energy after every sweep."""
    energy_hist = []
    for _ in range(NUM_SWEEPS):
        x = gibbs_sweep_posterior(x, y, SIGMA_W, SIGMA_X)
        energy_hist.append(posterior_energy(x, y, SIGMA_W, SIGMA_X))
    return energy_hist


def main():
    (HERE / "pix").mkdir(exist_ok=True)
    (HERE / "outputs").mkdir(exist_ok=True)

    x_true = load_pgm(HERE / "kodim23.pgm")[CROP].clone()
    torch.manual_seed(SEED)
    y = x_true + SIGMA_W * torch.randn(x_true.shape, dtype=torch.float64)

    starts = [("$x = y$", "x = y", y.clone()), ("$x = 0$", "x = 0", torch.zeros_like(y))]
    start_energy = [posterior_energy(x0, y, SIGMA_W, SIGMA_X) for _, _, x0 in starts]
    hists = [torch.tensor(run_chain(x0, y), dtype=torch.float64) for _, _, x0 in starts]
    torch.save({"x_eq_y": hists[0], "x_eq_0": hists[1]}, HERE / "outputs" / "d8_energy.pt")

    # Stationary level and fluctuation, from the last 200 sweeps of both chains.
    tail = torch.cat([h[-200:] for h in hists])
    level, spread = tail.mean().item(), tail.std().item()
    diff = (hists[0] - hists[1]).abs()
    # First sweep at which each chain's energy is within 3 * spread of the stationary level.
    reach = [((h - level).abs() <= 3.0 * spread).nonzero().min().item() + 1 for h in hists]

    print("Task 8a")
    print(f"  seed = {SEED}, crop rows {CROP[0].start}:{CROP[0].stop}, columns {CROP[1].start}:{CROP[1].stop} "
          f"of kodim23, sigma_w = {SIGMA_W}, sigma_x = {SIGMA_X}, {NUM_SWEEPS} sweeps per start")
    print(f"  {'start':<8}{'sweep 0':>13}" + "".join(f"{k:>11}" for k in (1, 2, 3, 5, 10, 20, 50, 100, 500)))
    for (_, name, _), e0, h in zip(starts, start_energy, hists):
        print(f"  {name:<8}{e0:>13.1f}" + "".join(f"{h[k - 1].item():>11.1f}" for k in (1, 2, 3, 5, 10, 20, 50, 100, 500)))
    print(f"  stationary energy (last 200 sweeps, both chains): mean {level:.1f}, std {spread:.1f}")
    for (_, name, _), k in zip(starts, reach):
        print(f"  start {name}: energy first within 3 std ({3.0 * spread:.1f}) of the stationary mean at sweep {k}")
    for k in (1, 2, 3, 5, 10, 20, 50, 100):
        print(f"    |difference| at sweep {k}: {diff[k - 1].item():.1f}")

    sweeps = range(1, NUM_SWEEPS + 1)
    colors = ("tab:blue", "tab:orange")
    fig, axes = plt.subplots(1, 2, figsize=(5.24, 2.2), constrained_layout=True)
    for ax in axes:
        for (label, _, _), h, color in zip(starts, hists, colors):
            ax.plot(sweeps, h.numpy(), linewidth=0.8, color=color, label=f"start {label}")
        ax.axvline(NUM_BURN, color="0.6", linewidth=0.5, linestyle="--")
        ax.tick_params(which="both", labelsize=7)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].tick_params(which="both", labelsize=7)
    axes[0].set_xlim(1, NUM_SWEEPS)
    axes[0].set_ylabel(r"energy $u(x)$", fontsize=8)
    # Legend in the order of the curves at sweep 1, top to bottom.
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[::-1], labels[::-1], fontsize=7, frameon=False)
    axes[1].set_xlim(0, NUM_SWEEPS)
    axes[1].set_ylim(level - 8 * spread, level + 8 * spread)
    # Panel labels (a) and (b) beneath the axis labels.
    for ax, tag in zip(axes, ("(a)", "(b)")):
        ax.set_xlabel(f"sweep\n{tag}", fontsize=8)
    out = HERE / "pix" / "d8_energy_two_starts.pdf"
    fig.savefig(out)
    print(f"  wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()

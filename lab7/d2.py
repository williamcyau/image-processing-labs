"""D2: Task 3b, the image mean and the standard deviation of x - mean(x) per sweep.

Run from lab7/ with the sp26_compimaging environment:
    python d2.py | tee outputs/d2.log
Writes pix/d2_mean_std.pdf and outputs/d2_mean_std.pt (the two histories).

The lab page does not give sigma_x or the starting image for this task.
This script continues the first run of Task 3a: sigma_x = 0.05 from x = 0.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from lab7 import gibbs_sweep_gmrf

HERE = Path(__file__).resolve().parent
SEED = 42
SHAPE = (256, 256)
SIGMA_X = 0.05
NUM_SWEEPS = 500


def main():
    (HERE / "pix").mkdir(exist_ok=True)
    (HERE / "outputs").mkdir(exist_ok=True)
    torch.manual_seed(SEED)

    x = torch.zeros(SHAPE, dtype=torch.float64)
    mean_hist, std_hist = [], []
    for _ in range(NUM_SWEEPS):
        x = gibbs_sweep_gmrf(x, SIGMA_X)
        mean_hist.append(x.mean().item())
        std_hist.append((x - x.mean()).std().item())
    torch.save({"mean": mean_hist, "std": std_hist}, HERE / "outputs" / "d2_mean_std.pt")

    print("Task 3b")
    print(f"  seed = {SEED}, shape = {SHAPE}, start x = 0, sigma_x = {SIGMA_X}, {NUM_SWEEPS} sweeps")
    print(f"  {'sweep':>7}{'mean(x)':>12}{'std(x-mean)':>14}")
    for k in (1, 10, 50, 100, 200, 300, 400, 500):
        print(f"  {k:>7}{mean_hist[k - 1]:>12.5f}{std_hist[k - 1]:>14.5f}")
    for lo, hi in ((100, 300), (300, 500)):
        m = torch.tensor(mean_hist[lo:hi])
        s = torch.tensor(std_hist[lo:hi])
        print(f"  sweeps {lo + 1}-{hi}: mean(x) in [{m.min().item():.5f}, {m.max().item():.5f}], "
              f"std(x-mean) in [{s.min().item():.5f}, {s.max().item():.5f}]")

    sweeps = range(1, NUM_SWEEPS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(5.24, 2.0), constrained_layout=True)
    axes[0].plot(sweeps, mean_hist, linewidth=0.8)
    axes[0].axhline(0.0, color="0.6", linewidth=0.5)
    axes[0].set_ylabel(r"$\mathrm{mean}(x)$", fontsize=8)
    axes[1].plot(sweeps, std_hist, linewidth=0.8)
    axes[1].set_ylabel(r"std of $x - \mathrm{mean}(x)$", fontsize=8)
    axes[1].set_ylim(bottom=0.0)
    for ax in axes:
        ax.set_xlabel("sweep", fontsize=8)
        ax.set_xlim(0, NUM_SWEEPS)
        ax.tick_params(labelsize=7)
    out = HERE / "pix" / "d2_mean_std.pdf"
    fig.savefig(out)
    print(f"  wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()

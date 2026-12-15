"""D5, Task 12a: PnP-ADMM deblurring with the DRUNet denoiser.

Run from lab5/ with the sp26_compimaging environment, after d3.py (which
caches the direct Lab 4 MAP of the same data in outputs/d3_map.pt):
    python d5.py | tee outputs/d5.log
Writes pix/d5_images.png and pix/d5_convergence.pdf, and caches the
reconstruction in outputs/d5_pnp.pt.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from lab5 import forward, load_pgm, load_kernel, kernel_dft, pnp_admm, denoise_dnn

HERE = Path(__file__).resolve().parent
SEED = 42                      # seed of the noise (same data as D3)
SIGMA_W = 0.02                 # noise standard deviation
SIGMA_P = 0.05                 # forward-model proximal parameter
SIGMA_N = 0.03                 # noise level given to DRUNet
NUM_ITERS = 50                 # PnP iterations
CROP = (slice(128, 256), slice(400, 528))   # 128 x 128 crop: rows, columns (same as D3)


def rmse(p, q):
    """Root-mean-square difference of two images."""
    return ((p - q) ** 2).mean().sqrt().item()


def show(ax, img, title):
    """Draw one image in inverted grayscale on [0, 1], without ticks."""
    ax.imshow(img.numpy(), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    x = load_pgm(HERE / "kodim23.pgm")
    a = load_kernel(HERE / "levin09_kernels" / "levin09_kernel1.txt")
    torch.manual_seed(SEED)
    y = forward(x, a) + SIGMA_W * torch.randn(x.shape, dtype=torch.float64)
    a_hat = kernel_dft(a, x.shape)

    cache = HERE / "outputs" / "d5_pnp.pt"
    if cache.exists():
        x_pnp, history = torch.load(cache)
    else:
        x_pnp, history = pnp_admm(y, a_hat, lambda z: denoise_dnn(z, SIGMA_N),
                                  SIGMA_W, SIGMA_P, NUM_ITERS)
        torch.save((x_pnp, history), cache)
    x_map, _ = torch.load(HERE / "outputs" / "d3_map.pt")

    r, c = CROP
    print("D5, Task 12a")
    print(f"  seed = {SEED}, sigma_w = {SIGMA_W}, sigma_p = {SIGMA_P}, sigma_n = {SIGMA_N}, "
          f"{NUM_ITERS} iterations")
    print(f"  crop: rows {r.start} to {r.stop - 1}, columns {c.start} to {c.stop - 1}")
    print(f"  {'image':<14}{'min':>9}{'max':>9}{'RMSE to x':>11}{'crop RMSE':>11}")
    for name, img in (("y", y), ("DRUNet-PnP", x_pnp), ("Lab 4 MAP", x_map)):
        print(f"  {name:<14}{img.min().item():>9.4f}{img.max().item():>9.4f}"
              f"{rmse(img, x):>11.5f}{rmse(img[CROP], x[CROP]):>11.5f}")
    print(f"  ||x - v|| / ||x|| at iteration 1, 10, 25, {NUM_ITERS}: "
          f"{history[0]:.3e}, {history[9]:.3e}, {history[24]:.3e}, {history[-1]:.3e}")
    print(f"  history is monotone decreasing: {all(q <= p for p, q in zip(history, history[1:]))}")

    # Top: the three full images. Bottom: the four 128 x 128 crops.
    fig = plt.figure(figsize=(5.24, 2.95), constrained_layout=True)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.32, 1.5])
    full = [(r"$y$", y), ("DRUNet-PnP", x_pnp), ("Lab 4 MAP", x_map)]
    for ax, (title, img) in zip(top.subplots(1, 3), full):
        show(ax, img, title)
        ax.add_patch(plt.Rectangle((c.start, r.start), c.stop - c.start, r.stop - r.start,
                                   fill=False, edgecolor="tab:red", linewidth=0.6))
    crops = [("Ground truth", x)] + full
    for ax, (title, img) in zip(bottom.subplots(1, 4), crops):
        show(ax, img[CROP], title)
    out = HERE / "pix" / "d5_images.png"
    fig.savefig(out, dpi=400)
    print(f"  wrote {out.relative_to(HERE)}")

    fig, ax = plt.subplots(figsize=(2.9, 2.0), constrained_layout=True)
    ax.semilogy(range(1, NUM_ITERS + 1), history, color="k", linewidth=1.0)
    ax.set_xlabel("Iteration", fontsize=8)
    ax.set_ylabel(r"$\|x - v\| / \|x\|$", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, which="both", linewidth=0.3, alpha=0.5)
    out = HERE / "pix" / "d5_convergence.pdf"
    fig.savefig(out)
    print(f"  wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()

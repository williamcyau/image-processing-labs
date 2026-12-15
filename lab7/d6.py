"""D6 and D7: Task 7a, Gibbs sampling of the denoising posterior.

Run from lab7/ with the sp26_compimaging environment:
    python d6.py | tee outputs/d6.log
Writes pix/d6_denoising.png (D6), pix/d7_posterior_std.png (D7), and
outputs/d6_posterior.pt (clean crop, data, sample, mean, std, MAP, energy history).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from lab7 import gibbs_sweep_posterior, posterior_statistics

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lab3"))
from lab3 import load_pgm, gradient_descent, cost_grad, a_identity  # noqa: E402

SEED = 42                                   # one stream: first the noise, then the chain
CROP = (slice(96, 352), slice(384, 640))    # rows, columns of the 256 x 256 crop of kodim23
SIGMA_W = 0.05
SIGMA_X = 0.05
NUM_BURN = 100
NUM_KEEP = 400
ZOOM = 32                                   # side of the top-left corner region zoomed in D7
MAP_ITERS = 200                             # Lab 3 gradient descent iterations for the MAP estimate


def rmse(p, q):
    """Root-mean-square difference of two images."""
    return ((p - q) ** 2).mean().sqrt().item()


def main():
    (HERE / "pix").mkdir(exist_ok=True)
    (HERE / "outputs").mkdir(exist_ok=True)

    x_true = load_pgm(HERE / "kodim23.pgm")[CROP].clone()
    torch.manual_seed(SEED)
    y = x_true + SIGMA_W * torch.randn(x_true.shape, dtype=torch.float64)

    # Posterior mean and standard deviation. The chain starts from x = y.
    rng_state = torch.get_rng_state()
    mean, std, energy_hist = posterior_statistics(y, SIGMA_W, SIGMA_X, NUM_BURN, NUM_KEEP)

    # One posterior sample: the last state of that same chain, recovered by
    # replaying it from the same generator state and the same start.
    torch.set_rng_state(rng_state)
    sample = y.clone()
    for _ in range(NUM_BURN + NUM_KEEP):
        sample = gibbs_sweep_posterior(sample, y, SIGMA_W, SIGMA_X)

    # MAP estimate of the same problem with the Lab 3 code (A = I).
    x_map, _ = gradient_descent(y, a_identity, SIGMA_W, SIGMA_X, MAP_ITERS)
    grad_max = cost_grad(x_map, y, a_identity, SIGMA_W, SIGMA_X).abs().max().item()

    torch.save({"x_true": x_true, "y": y, "sample": sample, "mean": mean, "std": std,
                "map": x_map, "energy": energy_hist}, HERE / "outputs" / "d6_posterior.pt")

    print("Task 7a")
    print(f"  seed = {SEED}, crop rows {CROP[0].start}:{CROP[0].stop}, columns {CROP[1].start}:{CROP[1].stop} "
          f"of kodim23, sigma_w = {SIGMA_W}, sigma_x = {SIGMA_X}")
    print(f"  {NUM_BURN} burn-in sweeps + {NUM_KEEP} kept sweeps, chain started from x = y")
    print(f"  noise sample std = {(y - x_true).std().item():.5f}")
    print(f"  MAP: {MAP_ITERS} Lab 3 gradient descent iterations, max |gradient| = {grad_max:.2e}")
    print(f"  {'image':<18}{'min':>9}{'max':>9}{'RMSE to clean':>15}")
    images = [("clean crop", x_true), ("noisy y", y), ("posterior sample", sample),
              ("posterior mean", mean), ("MAP estimate", x_map)]
    for name, img in images:
        print(f"  {name:<18}{img.min().item():>9.4f}{img.max().item():>9.4f}{rmse(img, x_true):>15.5f}")
    print(f"  RMSE(posterior mean, MAP estimate) = {rmse(mean, x_map):.5f}")

    # D6: five images on [0, 1], inverted grayscale.
    fig, axes = plt.subplots(2, 3, figsize=(5.24, 3.75), constrained_layout=True)
    for ax, (name, img) in zip(axes.flat, images):
        ax.imshow(img.numpy(), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        title = name if name in ("clean crop", "noisy y") else f"{name}\nRMSE {rmse(img, x_true):.4f}"
        ax.set_title(title, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    axes.flat[5].axis("off")
    out = HERE / "pix" / "d6_denoising.png"
    fig.savefig(out, dpi=400)
    print(f"  wrote {out.relative_to(HERE)}")

    # D7: pixelwise standard deviation, gray scale filling [min, max].
    lo, hi = std.min().item(), std.max().item()
    interior = std[1:-1, 1:-1]
    edges = torch.cat([std[0, 1:-1], std[-1, 1:-1], std[1:-1, 0], std[1:-1, -1]])
    corners = torch.stack([std[0, 0], std[0, -1], std[-1, 0], std[-1, -1]])
    print("  pixelwise posterior standard deviation:")
    print(f"    display range [{lo:.4f}, {hi:.4f}]")
    print(f"    interior: mean {interior.mean().item():.4f}, min {interior.min().item():.4f}, "
          f"max {interior.max().item():.4f}, spread (std) {interior.std().item():.4f}")
    print(f"    edge pixels (no corners): mean {edges.mean().item():.4f}")
    print(f"    corner pixels: mean {corners.mean().item():.4f}")
    grad_mag = torch.zeros_like(x_true)
    grad_mag[1:-1, 1:-1] = ((x_true[1:-1, 2:] - x_true[1:-1, :-2]) ** 2
                            + (x_true[2:, 1:-1] - x_true[:-2, 1:-1]) ** 2).sqrt()
    a = interior.flatten() - interior.mean()
    b = grad_mag[1:-1, 1:-1].flatten() - grad_mag[1:-1, 1:-1].mean()
    print(f"    correlation of interior std with clean-image gradient magnitude: "
          f"{((a * b).sum() / (a.norm() * b.norm())).item():.4f}")

    # Left: full image, with the region ZOOM boxed. Right: that region, same gray scale.
    fig, axes = plt.subplots(1, 2, figsize=(5.24, 2.45), constrained_layout=True)
    axes[0].imshow(std.numpy(), cmap="gray_r", vmin=lo, vmax=hi, interpolation="nearest")
    axes[0].add_patch(plt.Rectangle((-0.5, -0.5), ZOOM, ZOOM, fill=False,
                                    edgecolor="tab:red", linewidth=0.8, clip_on=False))
    axes[0].set_title("full image", fontsize=8)
    im = axes[1].imshow(std[:ZOOM, :ZOOM].numpy(), cmap="gray_r", vmin=lo, vmax=hi,
                        interpolation="nearest")
    for spine in axes[1].spines.values():
        spine.set_edgecolor("tab:red")
    axes[1].set_title(f"top-left {ZOOM} x {ZOOM} corner", fontsize=8)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    cbar = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cbar.ax.tick_params(labelsize=7)
    out = HERE / "pix" / "d7_posterior_std.png"
    fig.savefig(out, dpi=400)
    print(f"  wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()

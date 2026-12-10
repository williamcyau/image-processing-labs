"""D3, Task 10a: PnP-ADMM with the QGGMRF denoiser against the direct Lab 4 MAP.

Run from lab5/ with the sp26_compimaging environment:
    python d3.py | tee outputs/d3.log
Writes pix/d3_pnp_vs_map.png and caches the two reconstructions in outputs/d3_*.pt.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from lab5 import forward, load_pgm, load_kernel, kernel_dft, pnp_qggmrf_map
from lab4 import reconstruct, true_cost

HERE = Path(__file__).resolve().parent
SEED = 42                      # seed of the noise
SIGMA_W = 0.02                 # noise standard deviation
SIGMA_P = 0.05                 # forward-model proximal parameter
SIGMA_N = 0.05                 # denoiser proximal parameter (= SIGMA_P: one ADMM penalty)
SIGMA_X = 0.020                # QGGMRF prior scale, Lab 4 run R2
P, Q, T = 2.0, 1.2, 1.0        # QGGMRF parameters, fixed for the lab
OUTER, INNER = 100, 20         # PnP iterations and inner steepest-descent iterations
MAP_ITERS = 200                # iterations of the direct Lab 4 MAP
CROP = (slice(128, 256), slice(400, 528))   # 128 x 128 crop: rows, columns


def rmse(p, q):
    """Root-mean-square difference of two images."""
    return ((p - q) ** 2).mean().sqrt().item()


def tensor(c):
    """Return a float64 scalar tensor (the Lab 4 functions need tensors)."""
    return torch.tensor(c, dtype=torch.float64)


def main():
    x = load_pgm(HERE / "kodim23.pgm")
    a = load_kernel(HERE / "levin09_kernels" / "levin09_kernel1.txt")
    torch.manual_seed(SEED)
    y = forward(x, a) + SIGMA_W * torch.randn(x.shape, dtype=torch.float64)
    a_hat = kernel_dft(a, x.shape)
    lab4_params = tuple(tensor(c) for c in (SIGMA_W, SIGMA_X, P, Q, T))

    print("D3, Task 10a")
    print(f"  seed = {SEED}, sigma_w = {SIGMA_W}, sigma_p = {SIGMA_P}, sigma_n = {SIGMA_N}, "
          f"sigma_x = {SIGMA_X}, p = {P}, q = {Q}, T = {T}")
    print(f"  PnP: {OUTER} outer, {INNER} inner iterations.  Direct MAP: {MAP_ITERS} iterations, omega = 1")

    pnp_file = HERE / "outputs" / "d3_pnp.pt"
    if pnp_file.exists():
        x_pnp, history = torch.load(pnp_file)
    else:
        x_pnp, history = pnp_qggmrf_map(y, a_hat, SIGMA_W, SIGMA_P, SIGMA_N, SIGMA_X,
                                        P, Q, T, OUTER, INNER)
        torch.save((x_pnp, history), pnp_file)

    map_file = HERE / "outputs" / "d3_map.pt"
    if map_file.exists():
        x_map, cost_history = torch.load(map_file)
    else:
        x_map, cost_history = reconstruct(y, a, *lab4_params, MAP_ITERS, tensor(1.0))
        torch.save((x_map, cost_history), map_file)

    print(f"  ||x - v|| / ||x|| at PnP iteration 1, 10, 50, {OUTER}: "
          f"{history[0]:.3e}, {history[9]:.3e}, {history[49]:.3e}, {history[-1]:.3e}")
    print(f"  MAP cost at iteration 0, 50, 100, {MAP_ITERS}: {cost_history[0]:.4f}, "
          f"{cost_history[50]:.4f}, {cost_history[100]:.4f}, {cost_history[-1]:.4f}")
    print(f"  MAP cost of the PnP image:        {true_cost(x_pnp, y, a, *lab4_params).item():.4f}")
    print(f"  MAP cost of the direct MAP image: {true_cost(x_map, y, a, *lab4_params).item():.4f}")
    print(f"  RMSE(y, x)        = {rmse(y, x):.5f}")
    print(f"  RMSE(PnP, x)      = {rmse(x_pnp, x):.5f}")
    print(f"  RMSE(MAP, x)      = {rmse(x_map, x):.5f}")
    print(f"  RMS(PnP - MAP)    = {rmse(x_pnp, x_map):.3e}")
    print(f"  max |PnP - MAP|   = {(x_pnp - x_map).abs().max().item():.3e}")
    r, c = CROP
    print(f"  crop: rows {r.start} to {r.stop - 1}, columns {c.start} to {c.stop - 1}")

    # Top row: full images. Bottom row: the 128 x 128 crop. Inverted grayscale on [0, 1].
    fig, axes = plt.subplots(2, 2, figsize=(5.24, 4.45), constrained_layout=True,
                             gridspec_kw={"height_ratios": [512 / 768, 1.0]})
    for j, (title, img) in enumerate([("QGGMRF-PnP", x_pnp), ("Direct Lab 4 MAP", x_map)]):
        axes[0, j].imshow(img.numpy(), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        axes[0, j].set_title(title, fontsize=8)
        axes[0, j].add_patch(plt.Rectangle((c.start, r.start), c.stop - c.start, r.stop - r.start,
                                           fill=False, edgecolor="tab:red", linewidth=0.6))
        axes[1, j].imshow(img[CROP].numpy(), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        for ax in axes[:, j]:
            ax.set_xticks([])
            ax.set_yticks([])
    out = HERE / "pix" / "d3_pnp_vs_map.png"
    fig.savefig(out, dpi=400)
    print(f"  wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()

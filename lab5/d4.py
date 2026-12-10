"""D4, Task 10b: sigma_p sweep of PnP-ADMM with the QGGMRF denoiser, sigma_n fixed.

Run from lab5/ with the sp26_compimaging environment:
    python d4.py | tee outputs/d4.log
Writes pix/d4_sigma_p_sweep.png and caches each reconstruction in outputs/d4_*.pt.
The sigma_p = 0.05 run is the D3 run and is read from outputs/d3_pnp.pt when present.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from lab5 import forward, load_pgm, load_kernel, kernel_dft, pnp_qggmrf_map

HERE = Path(__file__).resolve().parent
SEED = 42                      # seed of the noise (same data as D3)
SIGMA_W = 0.02                 # noise standard deviation
SIGMA_PS = (0.025, 0.05, 0.10) # forward-model proximal parameters of the sweep
SIGMA_N = 0.05                 # denoiser proximal parameter, held fixed
SIGMA_X = 0.020                # QGGMRF prior scale, Lab 4 run R2
P, Q, T = 2.0, 1.2, 1.0        # QGGMRF parameters, fixed for the lab
OUTER, INNER = 100, 20         # PnP iterations and inner steepest-descent iterations
CROP = (slice(128, 256), slice(400, 528))   # 128 x 128 crop: rows, columns (same as D3)


def rmse(p, q):
    """Root-mean-square difference of two images."""
    return ((p - q) ** 2).mean().sqrt().item()


def main():
    x = load_pgm(HERE / "kodim23.pgm")
    a = load_kernel(HERE / "levin09_kernels" / "levin09_kernel1.txt")
    torch.manual_seed(SEED)
    y = forward(x, a) + SIGMA_W * torch.randn(x.shape, dtype=torch.float64)
    a_hat = kernel_dft(a, x.shape)

    print("D4, Task 10b")
    print(f"  seed = {SEED}, sigma_w = {SIGMA_W}, sigma_n = {SIGMA_N}, sigma_x = {SIGMA_X}, "
          f"p = {P}, q = {Q}, T = {T}, {OUTER} outer, {INNER} inner iterations")
    r, c = CROP
    print(f"  crop: rows {r.start} to {r.stop - 1}, columns {c.start} to {c.stop - 1}")
    print(f"  {'sigma_p':>8}{'prior weight':>14}{'RMSE to x':>11}{'crop RMSE':>11}"
          f"{'final ||x-v||/||x||':>21}")

    results = []
    for sigma_p in SIGMA_PS:
        cache = HERE / "outputs" / f"d4_pnp_sigma_p_{sigma_p}.pt"
        d3_cache = HERE / "outputs" / "d3_pnp.pt"
        if cache.exists():
            x_pnp, history = torch.load(cache)
        elif sigma_p == 0.05 and d3_cache.exists():
            x_pnp, history = torch.load(d3_cache)
        else:
            x_pnp, history = pnp_qggmrf_map(y, a_hat, SIGMA_W, sigma_p, SIGMA_N, SIGMA_X,
                                            P, Q, T, OUTER, INNER)
            torch.save((x_pnp, history), cache)
        err = rmse(x_pnp, x)
        print(f"  {sigma_p:>8}{SIGMA_N ** 2 / sigma_p ** 2:>14.2f}{err:>11.5f}"
              f"{rmse(x_pnp[CROP], x[CROP]):>11.5f}{history[-1]:>21.3e}", flush=True)
        results.append((sigma_p, x_pnp, err))

    # The three 128 x 128 crops. Inverted grayscale on [0, 1].
    fig, axes = plt.subplots(1, 3, figsize=(5.24, 1.95), constrained_layout=True)
    for ax, (sigma_p, x_pnp, err) in zip(axes, results):
        ax.imshow(x_pnp[CROP].numpy(), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(rf"$\sigma_p = {sigma_p}$, RMSE {err:.5f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    out = HERE / "pix" / "d4_sigma_p_sweep.png"
    fig.savefig(out, dpi=400)
    print(f"  wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()

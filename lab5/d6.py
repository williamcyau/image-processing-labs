"""D6, Task 12b: sigma_p sweep of PnP-ADMM with the DRUNet denoiser, sigma_n fixed.

Run from lab5/ with the sp26_compimaging environment:
    python d6.py | tee outputs/d6.log
Writes pix/d6_sigma_p_sweep.png and caches each reconstruction in outputs/d6_*.pt.
The sigma_p = 0.05 run is the D5 run and is read from outputs/d5_pnp.pt when present.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from lab5 import forward, load_pgm, load_kernel, kernel_dft, pnp_admm, denoise_dnn

HERE = Path(__file__).resolve().parent
SEED = 42                      # seed of the noise (same data as D3 and D5)
SIGMA_W = 0.02                 # noise standard deviation
SIGMA_PS = (0.025, 0.05, 0.10) # forward-model proximal parameters of the sweep
SIGMA_N = 0.03                 # noise level given to DRUNet, held fixed
NUM_ITERS = 50                 # PnP iterations
CROP = (slice(128, 256), slice(400, 528))   # 128 x 128 crop: rows, columns (same as D5)


def rmse(p, q):
    """Root-mean-square difference of two images."""
    return ((p - q) ** 2).mean().sqrt().item()


def main():
    x = load_pgm(HERE / "kodim23.pgm")
    a = load_kernel(HERE / "levin09_kernels" / "levin09_kernel1.txt")
    torch.manual_seed(SEED)
    y = forward(x, a) + SIGMA_W * torch.randn(x.shape, dtype=torch.float64)
    a_hat = kernel_dft(a, x.shape)

    print("D6, Task 12b")
    print(f"  seed = {SEED}, sigma_w = {SIGMA_W}, sigma_n = {SIGMA_N}, {NUM_ITERS} iterations")
    r, c = CROP
    print(f"  crop: rows {r.start} to {r.stop - 1}, columns {c.start} to {c.stop - 1}")
    print(f"  {'sigma_p':>8}{'RMSE to x':>11}{'crop RMSE':>11}{'final ||x-v||/||x||':>21}")

    results = []
    for sigma_p in SIGMA_PS:
        cache = HERE / "outputs" / f"d6_pnp_sigma_p_{sigma_p}.pt"
        d5_cache = HERE / "outputs" / "d5_pnp.pt"
        if cache.exists():
            x_pnp, history = torch.load(cache)
        elif sigma_p == 0.05 and d5_cache.exists():
            x_pnp, history = torch.load(d5_cache)
        else:
            x_pnp, history = pnp_admm(y, a_hat, lambda z: denoise_dnn(z, SIGMA_N),
                                      SIGMA_W, sigma_p, NUM_ITERS)
            torch.save((x_pnp, history), cache)
        err = rmse(x_pnp, x)
        print(f"  {sigma_p:>8}{err:>11.5f}{rmse(x_pnp[CROP], x[CROP]):>11.5f}"
              f"{history[-1]:>21.3e}", flush=True)
        results.append((sigma_p, x_pnp, err))

    # The three 128 x 128 crops. Inverted grayscale on [0, 1].
    fig, axes = plt.subplots(1, 3, figsize=(5.24, 1.95), constrained_layout=True)
    for ax, (sigma_p, x_pnp, err) in zip(axes, results):
        ax.imshow(x_pnp[CROP].numpy(), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(rf"$\sigma_p = {sigma_p}$, RMSE {err:.5f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    out = HERE / "pix" / "d6_sigma_p_sweep.png"
    fig.savefig(out, dpi=400)
    print(f"  wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()

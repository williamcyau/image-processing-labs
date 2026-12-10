"""D1: Task 7a (DFT blur operator check) and Task 7b (F on its own).

Run from lab5/ with the sp26_compimaging environment:
    python d1.py | tee outputs/d1.log
Writes pix/d1_prox_data.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from lab5 import forward, adjoint, load_pgm, load_kernel, kernel_dft, prox_data

HERE = Path(__file__).resolve().parent
SEED = 42                      # seed of the random image (7a) and of the noise (7b)
SIGMA_W = 0.02                 # noise standard deviation (CLAUDE.md, parameter table)
SIGMA_P = (0.01, 1.0)          # forward-model proximal parameters of Task 7b
CROP = (slice(120, 280), slice(330, 570))   # rows, columns of the zoomed region


def rmse(p, q):
    """Root-mean-square difference of two images."""
    return ((p - q) ** 2).mean().sqrt().item()


def task_7a(a, shape):
    """Compare the DFT blur with forward() from Lab 3 on a random image."""
    torch.manual_seed(SEED)
    u = torch.rand(shape, dtype=torch.float64)
    a_hat = kernel_dft(a, shape)
    u_hat = torch.fft.fft2(u)

    Au_fft = torch.fft.ifft2(u_hat * a_hat).real
    err_fwd = (Au_fft - forward(u, a)).abs().max().item()
    Atu_fft = torch.fft.ifft2(a_hat.conj() * u_hat).real
    err_adj = (Atu_fft - adjoint(u, a)).abs().max().item()

    print("Task 7a")
    print(f"  seed = {SEED}, u ~ Uniform[0,1), shape = {tuple(shape)}, kernel shape = {tuple(a.shape)}")
    print(f"  max |ifft2(fft2(u) * a_hat).real - forward(u, a)|        = {err_fwd:.3e}")
    print(f"  max |ifft2(a_hat.conj() * fft2(u)).real - adjoint(u, a)| = {err_adj:.3e}")


def task_7b(x, a):
    """Form y = A x + w and compute F(y) for the two values of sigma_p."""
    torch.manual_seed(SEED)
    w = SIGMA_W * torch.randn(x.shape, dtype=torch.float64)
    y = forward(x, a) + w
    a_hat = kernel_dft(a, x.shape)

    print("Task 7b")
    print(f"  seed = {SEED}, sigma_w = {SIGMA_W}, noise sample std = {w.std().item():.5f}")
    print(f"  {'image':<22}{'min':>9}{'max':>9}{'RMSE to x':>12}{'RMSE(y, A img)':>16}{'RMSE to y':>12}")

    def row(name, img):
        print(f"  {name:<22}{img.min().item():>9.4f}{img.max().item():>9.4f}"
              f"{rmse(img, x):>12.5f}{rmse(y, forward(img, a)):>16.5f}{rmse(img, y):>12.5f}")

    row("y", y)
    images = [("$y$", y)]
    for sigma_p in SIGMA_P:
        Fy = prox_data(y, y, a_hat, SIGMA_W, sigma_p)
        row(f"F(y), sigma_p = {sigma_p}", Fy)
        images.append((rf"$F(y)$, $\sigma_p = {sigma_p}$", Fy))
        eps = SIGMA_W ** 2 / sigma_p ** 2
        gain = ((a_hat.conj() + eps) / (a_hat.abs() ** 2 + eps)).abs()
        print(f"    DFT gain |(conj(a_hat) + eps) / (|a_hat|^2 + eps)|, eps = {eps:g}: "
              f"min = {gain.min().item():.4f}, max = {gain.max().item():.4f}")
    print(f"  min |a_hat| = {a_hat.abs().min().item():.3e}, "
          f"fraction of DFT bins with |a_hat| < 0.02: {(a_hat.abs() < 0.02).double().mean().item():.4f}")

    # Top row: full images. Bottom row: the region CROP. Inverted grayscale on [0, 1].
    fig, axes = plt.subplots(2, 3, figsize=(5.24, 2.55), constrained_layout=True)
    for j, (title, img) in enumerate(images):
        axes[0, j].imshow(img.numpy(), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        axes[0, j].set_title(title, fontsize=8)
        axes[1, j].imshow(img[CROP].numpy(), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        r, c = CROP
        axes[0, j].add_patch(plt.Rectangle((c.start, r.start), c.stop - c.start, r.stop - r.start,
                                           fill=False, edgecolor="tab:red", linewidth=0.6))
        for ax in axes[:, j]:
            ax.set_xticks([])
            ax.set_yticks([])
    out = HERE / "pix" / "d1_prox_data.png"
    fig.savefig(out, dpi=400)
    print(f"  wrote {out.relative_to(HERE)}")


def main():
    x = load_pgm(HERE / "kodim23.pgm")
    a = load_kernel(HERE / "levin09_kernels" / "levin09_kernel1.txt")
    task_7a(a, x.shape)
    task_7b(x, a)


if __name__ == "__main__":
    main()

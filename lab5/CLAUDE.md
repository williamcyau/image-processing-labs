# Computational Imaging Lab 5: MAP Reconstruction with Plug-and-Play

Lab page: https://cabouman.github.io/grad_labs/labs-60141/lab5/index.html

## Environment

Use the `sp26_compimaging` conda environment for everything in this lab (scripts, notebooks kernel, package installs).

- Interpreter: `/Users/yauckwilliam/miniconda3/envs/sp26_compimaging/bin/python`
- Run scripts with `conda run -n sp26_compimaging python <script>.py` or the interpreter path above
- Install packages into this env only (e.g. `conda run -n sp26_compimaging pip install deepinv`)
- Do not use the default `python` on PATH (pyenv 3.12.7); it has no `torch`

## Ground Rules (from the lab page)

- All code in **PyTorch**, in a single file named `lab5.py`, holding functions and nothing else. Run your experiments from a separate script.
- You may import `forward`, `adjoint`, and `load_pgm` from your `lab3.py`. Everything else on this page is new.
- Every function has the exact signature given here, and a docstring saying what it does, what its inputs are, and what it returns.
- Everything in `float64`. No `for` loop over pixels.
- Step 11 uses the `deepinv` package for the pretrained denoiser. Install it once with `pip install deepinv`.
- Fix the random seed for the noise and report it.

**Four sigmas, four jobs.** This lab has `sigma_w`, the noise standard deviation in the data; `sigma_x`, the scale of the QGGMRF prior; `sigma_p`, the forward-model proximal parameter; and `sigma_n`, the noise level the denoiser assumes. `sigma_w` and `sigma_x` describe models; `sigma_p` and `sigma_n` belong to the algorithm. Keep all four apart in your code and in your report.

## Parameters for Every Experiment (from the lab page)

Fixed for every reconstruction:

- Image: `kodim23.pgm` on [0, 1]
- `A`: convolution with Levin kernel 1 and circular boundaries
- QGGMRF potential: `p = 2.0`, `q = 1.2`, `T = 1.0`. Use these values throughout this lab (the values from Lab 4), in every script and every call that takes `p`, `q`, `T`; never change them or sweep them.
- Noise level: `sigma_w = 0.02` (same deblurring problem as Lab 3 and Lab 4)

**You generate the noise.** Draw a noise image `w` with standard deviation `sigma_w`, add it to the blurred signal to form the data `y = A x_true + w`, and reconstruct from that `y`. Fix and report the random seed. `sigma_w` does two separate jobs, set to one value in this lab: it is the standard deviation of the noise you add, and it is the noise level the forward model `F` assumes in its data term `(1 / (2 sigma_w^2)) ||y - A x||^2`. In general these two need not be equal.

Settings per hand-in item (item numbers as printed on the lab page, which lists D1 twice and no D2):

| Item | Experiment | Noise `sigma_w` | `sigma_p` | `sigma_n` | `sigma_x` | Iterations |
|---|---|---|---|---|---|---|
| D1 | DFT operator check (Task 7a) | none | — | — | — | — |
| D1 | `F` on its own (Task 7b) | 0.02 | 0.01 and 1.0 | — | — | — |
| D3 | PnP-ADMM, QGGMRF denoiser: match the Lab 4 MAP (Task 10a) | 0.02 | 0.05 | 0.05 | 0.020 † | 100 outer, 20 inner ‡ |
| D4 | PnP-ADMM, QGGMRF denoiser: `sigma_p` sweep (Task 10b) | 0.02 | 0.025, 0.05, 0.10 | 0.05 | 0.020 † | 100 outer, 20 inner ‡ |
| D5 | PnP-ADMM, DRUNet denoiser: deblurring (Task 12a) | 0.02 | 0.05 | 0.03 | — | 50 |
| D6 | PnP-ADMM, DRUNet denoiser: `sigma_p` sweep (Task 12b) | 0.02 | 0.025, 0.05, 0.10 | 0.03 | — | 50 |
| D7 | PnP-PG, DRUNet denoiser: unstable run (Task 16a), optional | 0.02 | 0.05 § | 0.03 | — | 50 |
| D8 | PnP-PG, DRUNet denoiser: stable rescaled run (Task 16a), optional | 0.02 | 0.025 § | 0.015 | — | 50 |

- † `sigma_x = 0.020` is the QGGMRF value from Lab 4 (its run R2). Feed the same `sigma_x` to the PnP denoiser and to the direct Lab 4 MAP, so the two minimize one cost.
- ‡ The QGGMRF proximal map is solved by 20 inner steepest-descent iterations, warm-started from the previous outer iteration. The warm start keeps the map accurate with only 20 inner iterations, so 100 outer PnP iterations reproduce the Lab 4 MAP.
- § Proximal-gradient PnP (PnP-PG) drops the dual variable of PnP-ADMM and replaces the forward proximal map `F` with one gradient step on the data term, of size `sigma_p^2` (Step 13). D7 uses the D5 balance `sigma_p = 0.05, sigma_n = 0.03`, which is unstable because `sigma_p` is above `sqrt(2) * sigma_w`. D8 halves both to `sigma_p = 0.025, sigma_n = 0.015`: the same balance `sigma_n^2 / sigma_p^2 = 0.36`, now stable (Step 15).

## Report Organization

**Report file:** `lab5_report.pdf` (single consolidated report)

Do NOT create separate PDFs for each task that begins with "D" (e.g., D1, D2, etc.). Instead, write all sections to the same LaTeX document `lab5_report.tex` and compile to the unified `lab5_report.pdf`.

Structure:
- Each task gets a `\section*{}` in the same document
- Update and recompile lab5_report.tex incrementally

**Do not write any extra explanation in the report.** Each task contains only what its hand-in item asks for (the requested numbers, figures, and sentences). No notation section, no setup or method description, no derivations, and no extra tables or commentary.

## Visualization Standards

### Grayscale Colormaps

**Inverted grayscale**: Use `'gray_r'` (reversed grayscale) for standard image visualization. In this colormap:
- Dark pixels represent large values
- Light pixels represent small values
- This follows the convention where high intensity = darkness

### Difference Image Colormaps

For difference images (e.g., `Ax - A^T x`), use a custom colormap that:
- Maps 0 (zero difference) to gray (0.5 on the original [0, 1] scale)
- Uses diverging colors: negative differences in cool tones, positive in warm tones
- Centers at zero for intuitive interpretation of symmetry

Implementation: Use `matplotlib.colors.TwoSlopeNorm` or a custom diverging colormap centered at the middle value.

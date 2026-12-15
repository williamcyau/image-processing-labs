# Computational Imaging Lab 7: Stochastic Sampling

Lab page: https://cabouman.github.io/grad_labs/labs-60141/lab7/index.html

## Environment

Use the `sp26_compimaging` conda environment for everything in this lab (scripts, notebooks kernel, package installs).

- Interpreter: `/Users/yauckwilliam/miniconda3/envs/sp26_compimaging/bin/python`
- Run scripts with `conda run -n sp26_compimaging python <script>.py` or the interpreter path above
- Install packages into this env only
- Do not use the default `python` on PATH (pyenv 3.12.7); it has no `torch`

## Ground Rules (from the lab page)

- All code in **PyTorch**, in a single file named `lab7.py`, holding functions and nothing else. Run your experiments from a separate script.
- Every function has the exact signature given on the lab page, and a docstring saying what it does, what its inputs are, and what it returns.
- Everything in `float64`. No `for` loop over pixels: updates are vectorized over four color classes.
- Images are 256 x 256 in Modules 1 and 2.
- Iteration counts are in **sweeps**. One sweep means every pixel has had one chance to change, done as four color-class updates.
- Fix the random seed and report it (it goes on the first page of the report).

**Four colors, not two.** The neighborhood is 8-point, so a two-color checkerboard is not enough: diagonal neighbors share a checkerboard color. Color pixels by row parity and column parity, giving four classes, and update one class at a time.

**The mean drifts, and this is not a bug.** The GMRF prior depends only on pixel differences, so it puts no constraint on the image mean (Task 3b).

**Notation.** `u(x)` is the energy (low energy = high probability). `c_s` is the sum of the weights `g` over the neighbors of pixel `s` (1 for interior pixels). `sigma_x` is the prior scale, `sigma_w` the noise standard deviation, `sigma_prop` the Metropolis proposal standard deviation. Keep the three apart in code and in the report.

## Required Functions (exact signatures)

```python
def neighbor_stats(x):                                          # -> (nbr_sum, c), each (H, W) float64
def gibbs_sweep_gmrf(x, sigma_x):                               # -> (H, W) float64
def qggmrf_delta_energy(x, w, sigma_x, p, q, T):                # -> (H, W) float64
def metropolis_sweep_qggmrf(x, sigma_x, p, q, T, sigma_prop):   # -> (x_new, accept_rate)
def gibbs_sweep_posterior(x, y, sigma_w, sigma_x):              # -> (H, W) float64
def posterior_statistics(y, sigma_w, sigma_x, num_burn, num_keep):  # -> (mean, std, energy_history)
```

`energy_history` is a list of length `num_burn + num_keep`. The page gives no signatures for an energy function, a MAP function, or display helpers.

## Parameters for Every Experiment (from the lab page)

Fixed:

- QGGMRF potential: `q = 2`, `p = 1.2`, `T = 0.1` (the page's naming, see Open Points), in every script and every call that takes `p`, `q`, `T`; never sweep them.
- Module 3 (denoising): `A = I`, data `y = x + w`, image is a 256 x 256 crop of `kodim23.pgm` on [0, 1]. Modules 1 and 2 need no data.
- `kodim23.pgm` is in this folder (copied from `../lab5/`; source: https://cabouman.github.io/grad_labs/labs/resources/kodim23.pgm)

Settings per hand-in item:

| Item | Task | Experiment | Start | `sigma_x` | Other | Sweeps |
|---|---|---|---|---|---|---|
| D1 | 3a | Gibbs samples from the GMRF prior | `x = 0` | 0.05, 0.01, 0.2 | — | 200 each |
| D2 | 3b | GMRF: mean and std of `x - mean(x)` per sweep | — | — | — | 500 |
| D3, D4 | 6a | Metropolis samples from the QGGMRF prior | `x = 0` | 0.05 | `sigma_prop` = 0.002, 0.02, 0.2 | 300 each |
| D5 | 6b | QGGMRF sample at the best `sigma_prop`, beside the D1 GMRF sample | — | 0.05 | best `sigma_prop` | — |
| D6, D7 | 7a | Posterior sampling, denoising | — | 0.05 | `sigma_w` = 0.05 | 100 burn-in + 400 kept |
| D8 | 8a | Posterior energy from two starts | `x = y` and `x = 0` | 0.05 | `sigma_w` = 0.05 | 500 each |

## Hand-In Items

All items are required.

- **D1** (Task 3a): three GMRF samples, each with its display range stated. Two sentences: what changed with `sigma_x`, and one specific way the images do not look like a photograph.
- **D2** (Task 3b): plots of the image mean per sweep and of the standard deviation of `x - mean(x)` per sweep. Two sentences: which quantity converged, which did not, and which part of eq. (1) is responsible. Also say what was done about it before making the D1 images.
- **D3** (Task 6a): three QGGMRF samples side by side, acceptance rate printed under each.
- **D4** (Task 6a): one energy-vs-sweep plot with all three runs. Three sentences: which width worked best, what went wrong in the other two, and what acceptance rate to aim for next time.
- **D5** (Task 6b): GMRF and QGGMRF samples side by side. Two sentences on the difference, tied to the large-`|Delta|` shape of `rho` in eq. (4) and to Lab 4's reason for preferring the QGGMRF.
- **D6** (Task 7a): five images, all on [0, 1]: clean crop, noisy `y`, one posterior sample, posterior mean, MAP estimate. Report the RMSE of the last three against the clean image.
- **D7** (Task 7a): pixelwise standard deviation image with its display range stated. Two sentences on where the posterior is least certain and why.
- **D8** (Task 8a): energy for the two starting points on one figure. Three sentences: roughly how many sweeps until they agree, why agreement between two starts is better evidence than one flattening curve, and whether 100 burn-in sweeps was enough.
- **D9** (Step 9): answers to five questions, a few sentences each: (1) roughness of a posterior sample vs the MAP; (2) why the posterior mean has lower RMSE (Lecture 4 estimator theory); (3) the Gibbs sampler as a coordinatewise Hastings-Metropolis sampler, and why its acceptance is always 1 under eq. (6); (4) which pixel pair a two-color checkerboard would update illegally and what would go wrong; (5) one use of an uncertainty image that the reconstruction alone does not support.

## Open Points (not settled by the lab page summary; read the page before coding)

Settled by reading the page in full:

- QGGMRF values: the page says `q = 2, p = 1.2, T = 0.1`, with eq. (4) written as `rho(D) = |D|^p / (p sigma_x^p) * r / (1 + r)`, `r = |D / (T sigma_x)|^(q-p)`. This is quadratic for small `|D|` and `|D|^1.2` for large `|D|`. Lab 4 used the same formula with `p = 2, q = 1.2, T = 1` and required `1 <= q < p <= 2` for convexity, so the page's `q = 2, p = 1.2` may be a swap of `p` and `q`, and its `T` differs from Lab 4's. **Decided by the user (2026-12-14): use the page's values literally, `p = 1.2, q = 2.0, T = 0.1`.** `lab7._qggmrf_rho` matches `lab4.rho` for either ordering and is finite at `D = 0` (`lab4.rho` returns NaN there when `q < p`).
- `g` is the Lab 3 array `[[1,2,1],[2,0,2],[1,2,1]] / 12`, with zero padding at the boundary (`c_s` = 1 interior, 8/12 edge, 5/12 corner).
- The page says to compute the D6 MAP estimate "with your Lab 3 code", so importing from `lab3.py` in the experiment script is expected.

Still not stated on the page (choose, and state the choice in the report):

- `sigma_x` and the starting image for Task 3b (D2). Natural choice: `sigma_x = 0.05` from `x = 0`, continuing Task 3a.
- The location of the 256 x 256 crop of `kodim23.pgm`.

## Report Organization

**Report file:** `lab7_report.pdf` (single consolidated report)

Do NOT create separate PDFs for each task that begins with "D" (e.g., D1, D2, etc.). Instead, write all sections to the same LaTeX document `lab7_report.tex` and compile to the unified `lab7_report.pdf`.

Structure:
- First page carries the name, the GitHub repo link, and the random seed
- Each task gets a `\section*{}` in the same document, items in order D1 to D9
- Update and recompile lab7_report.tex incrementally

**Do not write any extra explanation in the report.** Each task contains only what its hand-in item asks for (the requested numbers, figures, and sentences). No notation section, no setup or method description, no derivations, and no extra tables or commentary.

Submission: the PDF plus `lab7.py` as a plain `.py` file, committed under `lab7` and pushed before submitting on Brightspace.

## Visualization Standards

### Grayscale Colormaps

**Inverted grayscale**: Use `'gray_r'` (reversed grayscale) for standard image visualization. In this colormap:
- Dark pixels represent large values
- Light pixels represent small values
- This follows the convention where high intensity = darkness

State the display range wherever a hand-in item asks for it (D1, D7); D6 images are all shown on [0, 1].

### Difference Image Colormaps

For difference images, use a custom colormap that:
- Maps 0 (zero difference) to gray (0.5 on the original [0, 1] scale)
- Uses diverging colors: negative differences in cool tones, positive in warm tones
- Centers at zero for intuitive interpretation of symmetry

Implementation: Use `matplotlib.colors.TwoSlopeNorm` or a custom diverging colormap centered at the middle value.

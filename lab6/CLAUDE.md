# Computational Imaging Lab 6: The EM Algorithm

Lab page: https://cabouman.github.io/grad_labs/labs-60141/lab6/index.html

## Environment

Use the `sp26_compimaging` conda environment for everything in this lab (scripts, notebooks kernel, package installs). It is this machine's equivalent of the `labs` environment the lab page refers to.

- Interpreter: `/Users/yauckwilliam/miniconda3/envs/sp26_compimaging/bin/python`
- Run scripts with `conda run -n sp26_compimaging python <script>.py` or the interpreter path above
- Install packages into this env only
- Do not use the default `python` on PATH (pyenv 3.12.7); it has no `torch`

## Ground Rules (from the lab page)

- Use the `labs` conda environment from Lab 2 (here: `sp26_compimaging`, see above). All code in Python, using numpy or PyTorch.
- Every experiment on the lab page is fully specified: the data, the initialization, and the number of iterations. Follow it exactly, so the numbers can be compared with everyone else's.
- Seed every random number generator with the seed the step gives, for example `rng = np.random.default_rng(0)`. State in the report which generator was used.
- Each function comes with checks. Run them. If a check fails, the code is wrong, and it must be fixed.
- Keep the code in the `image-processing-labs` repository, in a directory named `lab6`.

**Directing an AI well.** Implement one specification at a time, together with the equations from the lab page that it implements. Then compare the code line by line against those equations. Code that runs without an error message is not the same as code that is correct, and this lab has two failure modes that produce no error message at all. Step 7 of the lab page names them.

**Write down what you expect, before you run.** A few steps ask for a prediction of the result first. Do not run those steps until the prediction is written down. Being wrong costs nothing. Not noticing a wrong prediction is the habit this lab is built to break.

## Report Organization

**Report file:** `lab6_report.pdf` (single consolidated report)

Do NOT create separate PDFs for each task that begins with "D" (e.g., D1, D2, etc.). Instead, write all sections to the same LaTeX document `lab6_report.tex` and compile to the unified `lab6_report.pdf`.

Structure:
- Each task gets a `\section*{}` in the same document
- Update and recompile lab6_report.tex incrementally
- Use `\usepackage{comp_imaging}` (`comp_imaging.sty`, which inputs `symbol_list.tex`; both are in this folder). Build with `latexmk -pdf lab6_report.tex`
- Figures go in `pix/`, logs and numeric outputs in `outputs/`

**Do not write any extra explanation in the report.** Each task contains only what its hand-in item asks for (the requested numbers, figures, and sentences). No notation section, no setup or method description, no derivations beyond those a hand-in item asks for, and no extra tables or commentary.

## Visualization Standards

### Grayscale Colormaps

**Inverted grayscale**: Use `'gray_r'` (reversed grayscale) for standard image visualization. In this colormap:
- Dark pixels represent large values
- Light pixels represent small values
- This follows the convention where high intensity = darkness

### Difference Image Colormaps

For difference images, use a custom colormap that:
- Maps 0 (zero difference) to gray (0.5 on the original [0, 1] scale)
- Uses diverging colors: negative differences in cool tones, positive in warm tones
- Centers at zero for intuitive interpretation of symmetry

Implementation: Use `matplotlib.colors.TwoSlopeNorm` or a custom diverging colormap centered at the middle value.

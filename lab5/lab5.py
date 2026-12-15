import sys
from pathlib import Path

import torch

# Make lab3/lab3.py and lab4/lab4.py importable from lab5/
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "lab3"))
sys.path.insert(0, str(_ROOT / "lab4"))

from lab3 import forward, adjoint, load_pgm, load_kernel  # noqa: E402,F401
from lab4 import reconstruct, true_gradient, optimal_step_size  # noqa: E402


def kernel_dft(a, shape):
    """Return the DFT of the blur kernel, sized to the image.

    Embed the odd-sized kernel in a zero array of the image shape and roll
    it so the kernel center lands at index (0,0).  Then
    ifft2(fft2(u) * a_hat).real equals forward(u, a) from Lab 3, and
    ifft2(a_hat.conj() * fft2(u)).real equals adjoint(u, a).

    a        (Ka, Kb) float64 tensor, odd sized
    shape    (H, W), the image shape
    returns  (H, W) complex128 tensor
    """
    H, W = shape
    Ka, Kb = a.shape
    ac = torch.zeros(shape, dtype=a.dtype)
    ac[:Ka, :Kb] = a
    ac = torch.roll(ac, shifts=(-(Ka // 2), -(Kb // 2)), dims=(0, 1))
    return torch.fft.fft2(ac)


def prox_data(v, y, a_hat, sigma_w, sigma_p):
    """Return F(v), the proximal map of the forward model term.

    Uses the update form F(v) = v + M^{-1} (1/sigma_w^2) A^t (y - A v),
    with M = (1/sigma_w^2) A^t A + (1/sigma_p^2) I, entirely in the DFT domain.

    v        (H, W) float64 tensor, the anchor point
    y        (H, W) float64 tensor, the measured data
    a_hat    (H, W) complex128 tensor from kernel_dft
    sigma_w  float, the noise standard deviation
    sigma_p  float, the forward-model proximal parameter
    returns  (H, W) float64 tensor
    """
    denom = a_hat.abs() ** 2 / sigma_w ** 2 + 1.0 / sigma_p ** 2   # M in the DFT
    Av = torch.fft.ifft2(a_hat * torch.fft.fft2(v)).real          # A v
    resid_hat = torch.fft.fft2(y - Av)                            # DFT(y - A v)
    corr = torch.fft.ifft2(a_hat.conj() * resid_hat
                           / sigma_w ** 2 / denom).real
    return v + corr


def denoise_qggmrf(v, sigma_n, sigma_x, p, q, T, num_iters):
    """Return H(v), the MAP denoiser of equation (7).

    v          (H, W) float64 tensor, the noisy image (the anchor)
    sigma_n    float, the noise level the denoiser assumes
    sigma_x    float, the prior scale
    p, q, T    floats, the QGGMRF parameters of equation (8)
    num_iters  int, outer majorization iterations
    returns    (H, W) float64 tensor
    """
    # Equation (7) is the Lab 4 MAP cost with A = I, y = v and sigma_w = sigma_n.
    # A 1x1 dkernel of value 1 makes forward() and adjoint() the identity, so the
    # Lab 4 solver applies unchanged: each iteration builds the surrogate at the
    # current image and takes one steepest-descent step of exact surrogate size.
    a_identity = torch.ones((1, 1), dtype=torch.float64)
    # The Lab 4 functions call torch.pow on the parameters, so pass them as tensors.
    sigma_n, sigma_x, p, q, T, omega = (
        torch.as_tensor(c, dtype=torch.float64) for c in (sigma_n, sigma_x, p, q, T, 1.0))
    x, _ = reconstruct(v, a_identity, sigma_n, sigma_x, p, q, T, num_iters, omega)
    return x


def pnp_admm(y, a_hat, denoiser, sigma_w, sigma_p, num_iters):
    """Run the PnP-ADMM loop of Step 3.

    y          (H, W) float64 tensor, the measured data
    a_hat      (H, W) complex128 tensor from kernel_dft
    denoiser   a function taking one (H, W) tensor and returning one, which
               plays the role of H.  Its own noise level sigma_n is baked in
               (build it as, e.g., lambda z: denoise_qggmrf(z, sigma_n, ...)).
    sigma_w    float, the noise standard deviation
    sigma_p    float, the forward-model proximal parameter (used by F)
    num_iters  int
    returns    (x, history), the final image and a list of the values of
               ||x - v|| / ||x|| at each iteration
    """
    u = torch.zeros_like(y)
    v = y.clone()
    history = []
    for _ in range(num_iters):
        x = prox_data(v - u, y, a_hat, sigma_w, sigma_p)   # x = F(v - u)
        v = denoiser(x + u)                                # v = H(x + u)
        u = u + (x - v)
        history.append((torch.linalg.norm(x - v) / torch.linalg.norm(x)).item())
    return x, history


def pnp_qggmrf_map(y, a_hat, sigma_w, sigma_p, sigma_n, sigma_x, p, q, T,
                   num_iters, inner_iters):
    """Run PnP-ADMM whose denoiser is the QGGMRF proximal map.

    F uses sigma_p; the QGGMRF proximal map H uses sigma_n, and its inner solve
    is warm-started from the previous iteration's output.  When sigma_n = sigma_p
    the two proximal maps share one penalty and the equilibrium is the Lab 4 MAP
    estimate.  When they differ, the equilibrium minimizes
    f(x) + (sigma_n^2 / sigma_p^2) h(x), a reweighted balance.

    y           (H, W) float64 tensor, the measured data
    a_hat       (H, W) complex128 tensor from kernel_dft
    sigma_w     float, the noise standard deviation
    sigma_p     float, the forward-model proximal parameter (F)
    sigma_n     float, the denoiser proximal parameter (H)
    sigma_x     float, the QGGMRF prior scale (the Lab 4 value)
    p, q, T     floats, the QGGMRF parameters
    num_iters   int, outer PnP iterations
    inner_iters int, steepest-descent iterations inside the QGGMRF prox
    returns     (x, history), the final image and the list of
                ||x - v|| / ||x|| at each iteration
    """
    # The Lab 4 functions call torch.pow on the parameters, so pass them as tensors.
    sigma_n_t, sigma_x_t, p_t, q_t, T_t = (
        torch.as_tensor(c, dtype=torch.float64) for c in (sigma_n, sigma_x, p, q, T))
    # With a 1x1 kernel of value 1 the Lab 4 cost is the cost of equation (7):
    # QGGMRF prior plus (1 / (2 sigma_n^2)) ||z - anchor||^2.
    a_identity = torch.ones((1, 1), dtype=torch.float64)

    u = torch.zeros_like(y)
    v = y.clone()
    history = []
    for _ in range(num_iters):
        x = prox_data(v - u, y, a_hat, sigma_w, sigma_p)   # x = F(v - u)

        # v = H(x + u): steepest descent on equation (7) with the exact surrogate
        # step size.  The inner solve starts from v, the denoiser output of the
        # previous outer iteration (warm start), not from the anchor x + u.
        anchor = x + u
        for _ in range(inner_iters):
            g = true_gradient(v, anchor, a_identity, sigma_n_t, sigma_x_t, p_t, q_t, T_t)
            alpha = optimal_step_size(v, g, a_identity, sigma_n_t, sigma_x_t, p_t, q_t, T_t)
            v = v - alpha * g

        u = u + (x - v)
        history.append((torch.linalg.norm(x - v) / torch.linalg.norm(x)).item())
    return x, history


_drunet = None   # the pretrained DRUNet, loaded by the first call of denoise_dnn


def denoise_dnn(v, sigma_n):
    """Return a DRUNet denoising of v, as an agent for pnp_admm.

    The pretrained grayscale DRUNet of deepinv is loaded on the first call and
    kept for later calls.  The labs run in float64, so the model is forced to
    float32 with .float(); otherwise its weights load as float64 and the
    noise-level channel does not match the input.

    v        (H, W) float64 tensor in [0, 1], the noisy image
    sigma_n  float, the noise level the denoiser assumes, on the [0, 1] scale
    returns  (H, W) float64 tensor
    """
    global _drunet
    if _drunet is None:
        import deepinv as dinv
        _drunet = dinv.models.DRUNet(in_channels=1, out_channels=1,
                                     pretrained="download").float().eval()
    with torch.no_grad():
        out = _drunet(v.to(torch.float32)[None, None], float(sigma_n))
    return out[0, 0].to(torch.float64)

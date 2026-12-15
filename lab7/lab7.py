import torch
import torch.nn.functional as F


def neighbor_stats(x):
    """Return the neighbor sums and neighbor weights of the GMRF prior.

    Uses the fixed 3 x 3 array g and the 8-point neighborhood of Lab 3,
    with zero padding, so that pixels on the boundary have fewer
    neighbors.

    x        (H, W) float64 tensor
    returns  (nbr_sum, c), each (H, W) float64, where
             nbr_sum[s] = sum over r in ds of g[s-r] x[r]
             c[s]       = sum over r in ds of g[s-r]
    """
    g = torch.tensor([
        [1.0, 2.0, 1.0],
        [2.0, 0.0, 2.0],
        [1.0, 2.0, 1.0]
    ], dtype=torch.float64, device=x.device) / 12.0
    g_kernel = g.unsqueeze(0).unsqueeze(0)

    # padding=1 pads with zeros, so off-image neighbors contribute nothing
    # to either sum. g is symmetric, so correlation equals convolution.
    nbr_sum = F.conv2d(x.unsqueeze(0).unsqueeze(0), g_kernel, padding=1)
    c = F.conv2d(torch.ones_like(x).unsqueeze(0).unsqueeze(0), g_kernel, padding=1)

    return nbr_sum.squeeze(0).squeeze(0), c.squeeze(0).squeeze(0)


def gibbs_sweep_gmrf(x, sigma_x):
    """Run one Gibbs sweep for the GMRF prior of equation (1).

    Updates all four color classes in turn, each as one array operation,
    drawing each pixel from the conditional of equation (2). The classes
    are the four combinations of row parity and column parity, so no two
    pixels of one class are 8-point neighbors. Noise comes from the global
    torch random generator.

    x        (H, W) float64 tensor, the current sample
    sigma_x  float
    returns  (H, W) float64 tensor, the sample after one sweep
    """
    x = x.clone()

    for i in range(2):
        for j in range(2):
            # Recompute from the current x, so this class sees the values
            # the earlier classes have just drawn.
            nbr_sum, c = neighbor_stats(x)
            mu = nbr_sum[i::2, j::2] / c[i::2, j::2]
            std = sigma_x / torch.sqrt(c[i::2, j::2])
            x[i::2, j::2] = mu + std * torch.randn_like(mu)

    return x


def _qggmrf_rho(delta, sigma_x, p, q, T):
    """Return the QGGMRF potential of equation (4), elementwise.

    Uses the form rho = |delta|^p / (p sigma_x^p) / (1 + r^(p-q)) with
    r = |delta / (T sigma_x)|, which is equation (4) with numerator and
    denominator divided by r^(q-p). This form is finite at delta = 0 for
    either ordering of p and q.

    delta    float64 tensor of any shape
    sigma_x  float, the prior scale
    p, q, T  float, the QGGMRF parameters
    returns  float64 tensor of the same shape as delta
    """
    abs_delta = delta.abs()
    r = abs_delta / (T * sigma_x)
    return abs_delta ** p / (p * sigma_x ** p) / (1.0 + r ** (p - q))


def qggmrf_delta_energy(x, w, sigma_x, p, q, T):
    """Return the per-pixel energy change of equation (7).

    Computes, for every pixel s at once, the change in the QGGMRF energy
    of equation (3) that would result from replacing x[s] by w[s] with
    every other pixel held at its value in x. Uses the 3 x 3 array g and
    the 8-point neighborhood of Lab 3; neighbors that fall outside the
    image contribute nothing.

    x, w     (H, W) float64 tensors, current and proposed values
    sigma_x  float, the prior scale
    p, q, T  float, the QGGMRF parameters of equation (4)
    returns  (H, W) float64 tensor
    """
    H, W = x.shape
    delta_energy = torch.zeros_like(x)

    # One array operation per neighbor offset (a, b), with r = s + (a, b).
    # The slices keep only the pixels s whose neighbor r is inside the image.
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            if a == 0 and b == 0:
                continue
            g = (1.0 if a != 0 and b != 0 else 2.0) / 12.0
            s = (slice(max(0, -a), H - max(0, a)), slice(max(0, -b), W - max(0, b)))
            r = (slice(max(0, a), H - max(0, -a)), slice(max(0, b), W - max(0, -b)))
            delta_energy[s] += g * (_qggmrf_rho(w[s] - x[r], sigma_x, p, q, T)
                                    - _qggmrf_rho(x[s] - x[r], sigma_x, p, q, T))

    return delta_energy


def metropolis_sweep_qggmrf(x, sigma_x, p, q, T, sigma_prop):
    """Run one coordinatewise Metropolis sweep for the QGGMRF prior.

    Updates all four color classes in turn.  For each class, proposes
    with equation (5), scores with equation (7), and accepts with
    equation (6). Random numbers come from the global torch generator.

    x           (H, W) float64 tensor, the current sample
    sigma_x     float, the prior scale
    p, q, T     float, the QGGMRF parameters of equation (4)
    sigma_prop  float, the standard deviation of the proposal
    returns     (x_new, accept_rate), the sample after one sweep and the
                fraction of the pixels whose proposal was accepted
    """
    x = x.clone()
    num_accepted = 0

    for i in range(2):
        for j in range(2):
            # Propose for this class only; w equals x everywhere else.
            w = x.clone()
            w[i::2, j::2] += sigma_prop * torch.randn_like(w[i::2, j::2])

            delta_energy = qggmrf_delta_energy(x, w, sigma_x, p, q, T)[i::2, j::2]

            # Accept with probability min(1, exp(-delta_energy)), in the log domain.
            accept = torch.log(torch.rand_like(delta_energy)) < -delta_energy
            x[i::2, j::2] = torch.where(accept, w[i::2, j::2], x[i::2, j::2])
            num_accepted += accept.sum().item()

    return x, num_accepted / x.numel()


def qggmrf_energy(x, sigma_x, p, q, T):
    """Return the QGGMRF energy u(x) of equation (3).

    Sums b_{s,r} rho(x_s - x_r) over every unordered pair of 8-point
    neighbors inside the image, each pair counted once, with the 3 x 3
    array g of Lab 3.

    x        (H, W) float64 tensor
    sigma_x  float, the prior scale
    p, q, T  float, the QGGMRF parameters of equation (4)
    returns  float, the energy
    """
    # One representative offset per pair direction, with its weight g.
    energy = (2.0 / 12.0) * _qggmrf_rho(x[:, 1:] - x[:, :-1], sigma_x, p, q, T).sum()
    energy = energy + (2.0 / 12.0) * _qggmrf_rho(x[1:, :] - x[:-1, :], sigma_x, p, q, T).sum()
    energy = energy + (1.0 / 12.0) * _qggmrf_rho(x[1:, 1:] - x[:-1, :-1], sigma_x, p, q, T).sum()
    energy = energy + (1.0 / 12.0) * _qggmrf_rho(x[1:, :-1] - x[:-1, 1:], sigma_x, p, q, T).sum()
    return energy.item()


def gibbs_sweep_posterior(x, y, sigma_w, sigma_x):
    """Run one Gibbs sweep for the denoising posterior of equation (8).

    Updates all four color classes in turn, drawing each pixel from the
    conditional of equation (9). Noise comes from the global torch random
    generator.

    x        (H, W) float64 tensor, the current sample
    y        (H, W) float64 tensor, the noisy data
    sigma_w  float, the noise standard deviation
    sigma_x  float, the prior scale
    returns  (H, W) float64 tensor
    """
    x = x.clone()

    for i in range(2):
        for j in range(2):
            # Recompute from the current x, so this class sees the values
            # the earlier classes have just drawn.
            nbr_sum, c = neighbor_stats(x)
            precision = 1.0 / sigma_w ** 2 + c[i::2, j::2] / sigma_x ** 2
            mu = (y[i::2, j::2] / sigma_w ** 2 + nbr_sum[i::2, j::2] / sigma_x ** 2) / precision
            x[i::2, j::2] = mu + torch.randn_like(mu) / torch.sqrt(precision)

    return x


def posterior_energy(x, y, sigma_w, sigma_x):
    """Return the posterior energy u(x) of equation (8).

    The data term plus the GMRF prior term, the latter summed over every
    unordered pair of 8-point neighbors inside the image, each pair counted
    once, with the 3 x 3 array g of Lab 3.

    x        (H, W) float64 tensor
    y        (H, W) float64 tensor, the noisy data
    sigma_w  float, the noise standard deviation
    sigma_x  float, the prior scale
    returns  float, the energy
    """
    data = ((y - x) ** 2).sum() / (2.0 * sigma_w ** 2)
    pairs = (2.0 / 12.0) * ((x[:, 1:] - x[:, :-1]) ** 2).sum()
    pairs = pairs + (2.0 / 12.0) * ((x[1:, :] - x[:-1, :]) ** 2).sum()
    pairs = pairs + (1.0 / 12.0) * ((x[1:, 1:] - x[:-1, :-1]) ** 2).sum()
    pairs = pairs + (1.0 / 12.0) * ((x[1:, :-1] - x[:-1, 1:]) ** 2).sum()
    return (data + pairs / (2.0 * sigma_x ** 2)).item()


def posterior_statistics(y, sigma_w, sigma_x, num_burn, num_keep):
    """Sample the posterior and accumulate its first two moments.

    Runs num_burn sweeps and discards them, then runs num_keep more,
    accumulating the pixelwise mean and standard deviation over the kept
    sweeps. The chain starts from x = y. The standard deviation divides by
    num_keep (not num_keep - 1).

    y          (H, W) float64 tensor, the noisy data
    sigma_w    float, the noise standard deviation
    sigma_x    float, the prior scale
    num_burn   int, number of sweeps discarded
    num_keep   int, number of sweeps accumulated
    returns  (mean, std, energy_history), two (H, W) float64 tensors and
             a list of length num_burn + num_keep holding the energy of
             equation (8) after every sweep
    """
    x = y.clone()
    total = torch.zeros_like(y)
    total_sq = torch.zeros_like(y)
    energy_history = []

    for k in range(num_burn + num_keep):
        x = gibbs_sweep_posterior(x, y, sigma_w, sigma_x)
        energy_history.append(posterior_energy(x, y, sigma_w, sigma_x))
        if k >= num_burn:
            total += x
            total_sq += x ** 2

    mean = total / num_keep
    std = torch.sqrt(torch.clamp(total_sq / num_keep - mean ** 2, min=0.0))
    return mean, std, energy_history

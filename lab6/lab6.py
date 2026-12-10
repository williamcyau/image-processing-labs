"""ECE 60141 Lab 6: The EM Algorithm. Functions only; experiments run from d*.py."""
from pathlib import Path

import math

import numpy as np
import torch

DATA_FILE = Path(__file__).resolve().parent / "data.npz"
DTYPE = torch.float64

# True mixture parameters of Step 4, equations (9) and (10).
TRUE_PI = torch.tensor([0.4, 0.4, 0.2], dtype=DTYPE)
TRUE_MU = torch.tensor([[2.0, 2.0], [-2.0, -2.0], [5.5, 2.0]], dtype=DTYPE)
TRUE_R = torch.tensor([[[1.0, 0.1], [0.1, 1.0]],
                       [[1.0, -0.1], [-0.1, 1.0]],
                       [[1.0, 0.2], [0.2, 0.5]]], dtype=DTYPE)


def generate_data(N, pi, mu, R, rng):
    """Draw N samples from a Gaussian mixture (Step 4).

    All N labels are drawn first, x_n ~ pi, then y_n ~ N(mu[x_n], R[x_n]) is
    drawn for n = 0, ..., N-1 in order, all from the one generator rng. The
    sampling uses the numpy generator the lab page prescribes; the results are
    returned as torch tensors.

    Inputs:
        N:   number of samples.
        pi:  component weights, shape (M,).
        mu:  component means, shape (M, p).
        R:   component covariances, shape (M, p, p).
        rng: a numpy Generator, e.g. np.random.default_rng(0).
    Returns:
        y: samples, float64 tensor, shape (N, p).
        x: true labels in {0, ..., M-1}, int64 tensor, shape (N,).
    """
    pi, mu, R = (np.asarray(a, dtype=np.float64) for a in (pi, mu, R))
    M, p = mu.shape
    x = rng.choice(M, size=N, p=pi)
    y = np.empty((N, p))
    for n in range(N):
        y[n] = rng.multivariate_normal(mu[x[n]], R[x[n]])
    return torch.from_numpy(y), torch.from_numpy(x)


def save_data(y, x, path=DATA_FILE):
    """Save samples y, shape (N, p), and labels x, shape (N,), to an .npz file."""
    np.savez(path, y=np.asarray(y), x=np.asarray(x))


def load_data(path=DATA_FILE):
    """Load the data set of Step 4.

    Returns y, float64 tensor of shape (N, p), and x, int64 tensor of shape (N,).
    """
    d = np.load(path)
    return torch.from_numpy(d["y"]), torch.from_numpy(d["x"])


def log_gaussian(Y, means, covariances):
    """Log of the Gaussian density of equation (1), for every sample and component.

    Inputs:
        Y:           samples, shape (N, p).
        means:       component means, shape (M, p).
        covariances: component covariances, shape (M, p, p), positive definite.
    Returns:
        log p(y_n | theta_m), float64 tensor of shape (N, M).
    """
    p = Y.shape[1]
    L = torch.linalg.cholesky(covariances)                       # (M, p, p), R_m = L L^t
    diff = (Y[None, :, :] - means[:, None, :]).transpose(1, 2)   # (M, p, N)
    z = torch.linalg.solve_triangular(L, diff, upper=False)      # (M, p, N), z = L^{-1}(y - mu)
    maha = (z ** 2).sum(dim=1).T                                 # (N, M)
    log_det = 2.0 * torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(dim=1)   # (M,)
    return -0.5 * (p * math.log(2.0 * math.pi) + log_det[None, :] + maha)


def e_step(Y, weights, means, covariances):
    # posterior class probabilities P_{n,m}, equation (6)
    # Y (N,p), weights (M,), means (M,p), covariances (M,p,p)
    # returns P, shape (N,M)
    log_num = torch.log(weights)[None, :] + log_gaussian(Y, means, covariances)   # (N, M)
    log_den = torch.logsumexp(log_num, dim=1, keepdim=True)                       # (N, 1)
    return torch.exp(log_num - log_den)

def m_step(Y, P):
    # expected statistics (7) and updated parameters (8)
    # Y (N,p), P (N,M); add 1e-6 * I to each covariance
    # returns weights (M,), means (M,p), covariances (M,p,p)
    N, p = Y.shape
    N_bar = P.sum(dim=0)                                  # (M,),     N_bar_m = sum_n P[n,m]
    b_bar = P.T @ Y                                       # (M,p),    b_bar_m = sum_n y_n P[n,m]
    S_bar = torch.einsum("nm,ni,nj->mij", P, Y, Y)        # (M,p,p),  S_bar_m = sum_n y_n y_n^t P[n,m]

    weights = N_bar / N
    means = b_bar / N_bar[:, None]
    covariances = (S_bar / N_bar[:, None, None]
                   - means[:, :, None] * means[:, None, :]
                   + 1e-6 * torch.eye(p, dtype=Y.dtype))
    return weights, means, covariances


def log_likelihood(Y, weights, means, covariances):
    # the log likelihood of equation (3); returns a float
    log_joint = torch.log(weights)[None, :] + log_gaussian(Y, means, covariances)   # (N, M), log(pi_m p(y_n|theta_m))
    return torch.logsumexp(log_joint, dim=1).sum().item()                           # sum_n log sum_m, equation (3)


def run_em(Y, weights, means, covariances, num_iterations):
    # num_iterations of e_step then m_step
    # returns weights, means, covariances, and the list of log
    # likelihoods recorded after each iteration
    log_likelihoods = [log_likelihood(Y, weights, means, covariances)]   # at the initial parameters
    for _ in range(num_iterations):
        P = e_step(Y, weights, means, covariances)
        weights, means, covariances = m_step(Y, P)
        log_likelihoods.append(log_likelihood(Y, weights, means, covariances))
    return weights, means, covariances, log_likelihoods


def match_components(means, true_means):
    # one-to-one pairing of estimated and true components (Step 8)
    # means (M,p), true_means (M,p)
    # returns perm, a list of length M: estimated component perm[m] is paired with
    # true component m, chosen over all M! orderings to minimize the total mean distance
    from itertools import permutations
    dist = torch.cdist(true_means, means)                 # (M,M), dist[m,k] = ||true_m - est_k||
    M = len(true_means)
    return list(min(permutations(range(M)),
                    key=lambda perm: sum(dist[m, perm[m]].item() for m in range(M))))


def mdl(Y, weights, means, covariances):
    # the MDL value of equations (12) and (13); returns a float
    N, p = Y.shape
    M = len(weights)
    L = M * (1 + p + (p + 1) * p / 2) - 1                                  # equation (13)
    return -log_likelihood(Y, weights, means, covariances) + 0.5 * L * math.log(N * p)


def merge_closest(Y, weights, means, covariances):
    # finds the closest pair (14), merges it with (15) and (16)
    # returns the order M-1 weights, means, covariances
    N = Y.shape[0]
    M = len(weights)
    log_det = torch.logdet(covariances)                                    # (M,)
    best = None
    for l in range(M):
        for m in range(l + 1, M):
            pi_lm = weights[l] + weights[m]                                # (15)
            mu_lm = (weights[l] * means[l] + weights[m] * means[m]) / pi_lm            # (p,)
            dl, dm = means[l] - mu_lm, means[m] - mu_lm                    # (p,)
            R_lm = (weights[l] * (covariances[l] + torch.outer(dl, dl))    # (16), (p,p)
                    + weights[m] * (covariances[m] + torch.outer(dm, dm))) / pi_lm
            log_det_lm = torch.logdet(R_lm)
            d = (0.5 * N * weights[l] * (log_det_lm - log_det[l])          # (14)
                 + 0.5 * N * weights[m] * (log_det_lm - log_det[m])).item()
            if best is None or d < best[0]:
                best = (d, l, m, pi_lm, mu_lm, R_lm)
    _, l, m, pi_lm, mu_lm, R_lm = best
    # The merged component takes the place of l; m is removed; the others carry over.
    keep = [k for k in range(M) if k != m]
    weights, means, covariances = weights.clone(), means.clone(), covariances.clone()
    weights[l], means[l], covariances[l] = pi_lm, mu_lm, R_lm
    return weights[keep], means[keep], covariances[keep]


def estimate_order(Y, max_order, initial_means, num_iterations):
    # the search loop: for M from max_order down to 1, run_em then
    #   merge_closest, recording mdl(M) at each order
    # returns, for each M, the MDL value and the parameters, and the
    #   per-iteration MDL values for the D11 plot
    #
    # Y (N,p), initial_means (max_order,p). Starts from weights 1/max_order and R_m = I.
    # Returns:
    #   mdl_by_order: dict, M -> MDL(M) after the EM run at order M (float)
    #   parameters:   dict, M -> (weights (M,), means (M,p), covariances (M,p,p)) after that run
    #   trace:        list with one entry per order, from max_order down to 1, each a tuple
    #                 (M, iterations, values): iterations is the list of cumulative EM
    #                 iteration counts and values the MDL at each. The first point of an
    #                 entry is the MDL right after the merge into order M (or at the
    #                 initialization, for max_order), so it shares its iteration count
    #                 with the last point of the entry before it.
    N, p = Y.shape
    weights = torch.full((max_order,), 1.0 / max_order, dtype=Y.dtype)
    means = initial_means.clone()
    covariances = torch.eye(p, dtype=Y.dtype).repeat(max_order, 1, 1)

    mdl_by_order, parameters, trace = {}, {}, []
    done = 0                                                # EM iterations run so far
    for M in range(max_order, 0, -1):
        weights, means, covariances, lls = run_em(Y, weights, means, covariances, num_iterations)
        penalty = 0.5 * (M * (1 + p + (p + 1) * p / 2) - 1) * math.log(N * p)   # (12), (13)
        trace.append((M, list(range(done, done + num_iterations + 1)),
                      [-ll + penalty for ll in lls]))
        done += num_iterations
        mdl_by_order[M] = mdl(Y, weights, means, covariances)
        parameters[M] = (weights, means, covariances)
        if M > 1:
            weights, means, covariances = merge_closest(Y, weights, means, covariances)
    return mdl_by_order, parameters, trace

"""D4 (Step 7): the four checks of e_step, m_step, log_likelihood, and run_em.

Run from lab6/ with the sp26_compimaging environment:
    python d4.py | tee outputs/d4.log
"""
import math

import torch

from lab6 import (DTYPE, TRUE_PI, TRUE_MU, TRUE_R, load_data,
                  e_step, m_step, log_likelihood, run_em)

FAR_POINT = (1000.0, -1000.0)   # far from all three component means
NUM_ITERATIONS = 20

Y, x = load_data()
N, p = Y.shape
M = len(TRUE_PI)

# Check 1: e_step. Rows sum to one, including at a far point.
Y_far = torch.cat([Y, torch.tensor([FAR_POINT], dtype=DTYPE)])
P = e_step(Y_far, TRUE_PI, TRUE_MU, TRUE_R)
print("Check 1: e_step at the true parameters, 500 samples plus the far point", FAR_POINT)
print(f"  max |row sum - 1|      = {(P.sum(dim=1) - 1).abs().max().item():.3e}")
print(f"  number of NaN entries  = {torch.isnan(P).sum().item()}")
print(f"  P at the far point     = {P[-1].tolist()}")

# Check 2: m_step. Hard assignments reproduce the labeled ML estimates (5).
P_hard = torch.nn.functional.one_hot(x, M).to(DTYPE)
weights, means, covariances = m_step(Y, P_hard)
eye = torch.eye(p, dtype=DTYPE)
err_w = err_mu = err_R = err_R_eps = 0.0
for m in range(M):
    Ym = Y[x == m]
    fraction = len(Ym) / N
    mean = Ym.mean(dim=0)
    cov = (Ym - mean).T @ (Ym - mean) / len(Ym)
    err_w = max(err_w, abs(weights[m].item() - fraction))
    err_mu = max(err_mu, (means[m] - mean).abs().max().item())
    err_R = max(err_R, (covariances[m] - cov).abs().max().item())
    err_R_eps = max(err_R_eps, (covariances[m] - cov - 1e-6 * eye).abs().max().item())
print("Check 2: m_step with hard assignments from the true labels")
print(f"  max |weights - class fractions|                  = {err_w:.3e}")
print(f"  max |means - class sample means|                 = {err_mu:.3e}")
print(f"  max |covariances - class sample covariances|     = {err_R:.3e}")
print(f"  max |covariances - (sample covariance + 1e-6 I)| = {err_R_eps:.3e}")

# Check 3: log_likelihood. M = 1 against a direct Gaussian log density.
mu1 = Y.mean(dim=0)
R1 = (Y - mu1).T @ (Y - mu1) / N
d = Y - mu1
direct = (-0.5 * (p * math.log(2 * math.pi) + torch.log(torch.linalg.det(R1))
                  + ((d @ torch.linalg.inv(R1)) * d).sum(dim=1))).sum().item()
ll = log_likelihood(Y, torch.ones(1, dtype=DTYPE), mu1[None], R1[None])
print("Check 3: log_likelihood with M = 1 (sample mean and covariance of all the data)")
print(f"  log_likelihood     = {ll:.10f}")
print(f"  direct evaluation  = {direct:.10f}")
print(f"  |difference|       = {abs(ll - direct):.3e}")

# Check 4: run_em. Nondecreasing log likelihood; stays near the truth.
weights, means, covariances, lls = run_em(Y, TRUE_PI, TRUE_MU, TRUE_R, NUM_ITERATIONS)
steps = torch.tensor(lls, dtype=DTYPE).diff()
print(f"Check 4: run_em, {NUM_ITERATIONS} iterations, initialized at the true parameters")
print(f"  log likelihood: initial = {lls[0]:.6f}, final = {lls[-1]:.6f}")
print(f"  smallest change between iterations = {steps.min().item():+.3e}")
print(f"  largest decrease                   = {max(0.0, -steps.min().item()):.3e}")
print(f"  max |weights - true|     = {(weights - TRUE_PI).abs().max().item():.4f}")
print(f"  max |means - true|       = {(means - TRUE_MU).abs().max().item():.4f}")
print(f"  max |covariances - true| = {(covariances - TRUE_R).abs().max().item():.4f}")

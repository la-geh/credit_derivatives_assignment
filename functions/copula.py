"""
---------------------------------------------------------
Functions for fitting a Gaussian copula and simulating joint survival
of several names with constant default intensities.
Authors: lageh
Created: December 2026
---------------------------------------------------------
"""
import numpy as np
from scipy.stats import norm, rankdata


def default_prob(cds, T=5.0, rec=0.4):
    """T-year default probability from a CDS spread (decimal), constant hazard rate."""
    return 1 - np.exp(-T * cds / (1 - rec))


def pseudo_uniform(x):
    """Turn each column into pseudo-uniform numbers in (0, 1): rank / (n + 1)."""
    return rankdata(x, axis=0) / (len(x) + 1)


def fit_gaussian_copula(u):
    """Correlation matrix of the Gaussian copula fitted to pseudo-uniforms u."""
    return np.corrcoef(norm.ppf(u), rowvar=False)


def simulate_survival(lambdas, C, n_sim, T=5.0, seed=42):
    """Simulate which names survive until T. Returns an (n_sim x names) True/False table."""
    rng = np.random.default_rng(seed)
    A = np.linalg.cholesky(C)
    Z = rng.standard_normal((n_sim, len(lambdas)))
    X = Z @ A.T
    U = norm.cdf(X)
    return lambdas * T < -np.log(1 - U)
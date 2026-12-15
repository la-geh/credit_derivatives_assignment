"""
---------------------------------------------------------
Functions for bootstrapping piecewise-constant default intensities from CDS spreads.
Authors: lageh
Created: December 2026
---------------------------------------------------------
"""
import numpy as np
from scipy.optimize import brentq


def survival(t, lambdas, mat):
    """Survival probability Q(tau > t) for piecewise-constant intensities.
    lambdas[k] applies on the interval (mat[k-1], mat[k]], with mat[-1] = 0."""
    edges = np.concatenate([[0.0], mat[:len(lambdas)]])   # 0, 0.5, 1, 2, ...
    Gamma = np.zeros(len(t))
    for k in range(len(lambdas)):
        time_in_k = np.clip(t, edges[k], edges[k + 1]) - edges[k]
        Gamma += lambdas[k] * time_in_k
    return np.exp(-Gamma)

def cds_value(lam, lambdas_known, s, T_k, t, P, mat, delta, lgd):
    """Premium leg minus protection leg of the CDS with maturity T_k,
    when the newest intensity is lam (all earlier ones are known)."""
    m = t <= T_k + 1e-9                                  # payment dates up to T_k
    Q = survival(t[m], lambdas_known + [lam], mat)
    Q_prev = np.concatenate([[1.0], Q[:-1]])             # Q(t_{i-1}), with Q(0) = 1
    premium = s * delta * np.sum(P[m] * Q)
    protection = lgd * np.sum(P[m] * (Q_prev - Q))
    return premium - protection


def bootstrap_intensities(spreads, t, P, mat, delta=0.5, lgd=0.6):
    """Bootstrap one name's piecewise-constant intensities, one maturity at a time."""
    lambdas = []
    for k in range(len(mat)):
        lam_k = brentq(cds_value, 1e-10, 5.0,
                       args=(lambdas, spreads[k], mat[k], t, P, mat, delta, lgd))
        lambdas.append(lam_k)
    return np.array(lambdas)
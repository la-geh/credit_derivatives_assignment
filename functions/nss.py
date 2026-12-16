"""
---------------------------------------------------------
Functions for the zero-coupon bond curve: Nelson-Siegel-Svensson (NSS) model
for the swap rates and bootstrap of the discount factors from par swap rates.
Authors: lageh
Created: November 2026
---------------------------------------------------------
"""
import numpy as np

def nss(T, b0, b1, b2, b3, tau1, tau2):
    """
    Nelson-Siegel-Svensson (NSS) model function for fitting yield curves.

    Parameters:
        T (float or np.ndarray): Time to maturity.
        b0 (float): Level: long-run rate, r(T) -> b0 as T -> infinity.
        b1 (float): Slope: short rate is b0 + b1.
        b2 (float): First curvature (hump/dip), located around tau1.
        b3 (float): Second curvature (hump/dip), located around tau2.
        tau1 (float): Decay/location parameter for the b1 and b2 terms (> 0).
        tau2 (float): Decay/location parameter for the b3 term (> 0).

    Returns:
        float or np.ndarray: The calculated yield(s) for the given maturity/maturities.
    """

    if np.any(T <= 0):
        raise ValueError("NSS is undefined at T <= 0 (division by T/tau).")
    if tau1 <= 0 or tau2 <= 0:
        raise ValueError("tau1 and tau2 must be positive.")

    f1 = (1 - np.exp(-T / tau1)) / (T / tau1)
    f2 = (1 - np.exp(-T / tau2)) / (T / tau2)
    return (b0
            + b1 * f1
            + b2 * (f1 - np.exp(-T / tau1))
            + b3 * (f2 - np.exp(-T / tau2)))


def bootstrap(S):
    """
    Parameters
    ----------
    S : array-like, shape (n,): Annual par swap rates for consecutive maturities (S_1, ..., S_n).

    Returns
    -------
    P : numpy.ndarray, shape (n,): Discount factors P(0,1), ..., P(0,n).
    """
    P = np.zeros(len(S))
    for n in range(len(S)):
        P[n] = (1 - S[n] * P[:n].sum()) / (1 + S[n])
    return P
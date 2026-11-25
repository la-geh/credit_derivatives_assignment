"""
---------------------------------------------------------
Bootstrap discount factors from par swap rates.
Authors: lageh
Created: November 2026
---------------------------------------------------------
"""

import numpy as np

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
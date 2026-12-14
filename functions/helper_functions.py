"""
---------------------------------------------------------
Collection of helper functions for bootstrapping a zero-coupon
bond curve from Euribor swap rates using the Nelson-Siegel-Svensson (NSS) model.
SSE: Sum of squared errors between model and market rates.
Authors: lageh
Created: November 2026
---------------------------------------------------------
"""
import sys
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from functions.nss import nss

def convert_years(label):
    """
    Convert a tenor label (e.g., "15Y" for 15 years, "6M" for 6 months) to a float representing years.

    Args:
        label (str): Tenor label ending with 'Y' (years) or 'M' (months).

    Returns:
        float: The number of years represented by the label.
    """
    number = float(label[:-1])   # "15Y" -> 15.0
    unit = label[-1]             # "15Y" -> "Y"
    if unit == "M":
        return number / 12
    return number


def sse(params, T, r):
    """
    Calculate the sum of squared errors (SSE) between model rates and market rates.

    Args:
        params (array-like): Parameters for the NSS model.
        T (array-like): Array of maturities (in years).
        r (array-like): Array of observed market rates.

    Returns:
        float: The sum of squared errors between model and market rates.
    """
    model = nss(T, *params)
    return np.sum(((model - r) * 1e4) ** 2)

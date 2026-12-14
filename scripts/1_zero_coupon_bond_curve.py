"""
---------------------------------------------------------
Script to calibrate the Nelson-Siegel-Svensson (NSS) model to the Euribor swap
curve (19/11/2026), interpolate annual swap rates 1Y-30Y and bootstrap the
risk-free zero-coupon bond curve.
Writes the figures and output/discount_curve.csv.
Authors: lageh
Created: November 2026
---------------------------------------------------------
"""

# --- LOAD LIBRARIES ------------------------------------
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# --- LOAD CUSTOM FUNCTIONS -----------------------------
sys.path.append(str(Path(__file__).resolve().parent.parent))
from functions.nss import nss
from functions.helper_functions import convert_years, sse
from functions.bootstrap import bootstrap
from plots.plot_functions import plot_nss_fit, plot_discount_curve, plot_zero_vs_swap


def do_task():
    # --- PRELIMINARIES ---------------------------------
    root = Path(__file__).resolve().parent.parent
    input_file = root / "input" / "market_data3.xlsx"
    output_dir = root / "output"
    output_dir.mkdir(exist_ok=True)

    calib_param = {
        # bounds:  b0, b1, b2, b3, tau1, tau2
        "bounds": [(0, 0.10), (-0.10, 0.10), (-0.20, 0.20), (-0.20, 0.20), (0.05, 5), (5, 30)],
        "tau1_starts": [0.5, 1, 2, 4],
        "tau2_starts": [6, 10, 20],
    }

    # --- LOAD AND CLEAN DATA ---------------------------
    df = pd.read_excel(input_file, sheet_name="swap curve", header=None)
    df = df.iloc[3:21, [0, 3]]                  # rows 1M-30Y, column D (19/11/2026)
    df.columns = ["label", "rate"]
    T = np.array([convert_years(x) for x in df["label"]])
    r = df["rate"].to_numpy(dtype=float) / 100

    # --- CALIBRATE NSS (multi-start) -------------------
    best = None
    for tau1_start in calib_param["tau1_starts"]:
        for tau2_start in calib_param["tau2_starts"]:
            x0 = [0.03, -0.005, 0, 0, tau1_start, tau2_start]
            res = minimize(sse, x0, args=(T, r), method="L-BFGS-B",
                           bounds=calib_param["bounds"])
            if best is None or res.fun < best.fun:
                best = res
    if best is None:
        raise RuntimeError("NSS minimization failed: no solution found.")
    params = best.x

    # --- INTERPOLATE SWAP RATES 1Y-30Y -----------------
    years = np.arange(1, 31)
    S = nss(years, *params)
    T_full = np.linspace(0.05, 30, 500)         # smooth grid for plotting

    # --- BOOTSTRAP -------------------------------------
    P = bootstrap(S)                            # 1Y-30Y from par swap rates
    T_short = T[:4]                             # 1M-9M: market zero rates,
    P_short = 1 / (1 + r[:4] * T_short)

    T_all = np.concatenate([T_short, years])
    P_all = np.concatenate([P_short, P])
    zero_cc = -np.log(P_all) / T_all

    # --- OUTPUT: CONSOLE -------------------------------
    print("NSS parameters (b0, b1, b2, b3, tau1, tau2):", np.round(params, 6))
    print(f"SSE: {best.fun:.3e}   max error: {np.max(np.abs(nss(T, *params) - r)) * 1e4:.2f} bp")
    print()
    results = pd.DataFrame({"T": T_all, "P(0,T)": P_all, "zero rate (%)": zero_cc * 100})
    print(results.round(5).to_string(index=False))

    # --- OUTPUT: FIGURES -------------------------------
    plot_nss_fit(T, r, T_full, params, output_dir / "fig1_nss_fit.png")
    plot_discount_curve(T_all, P_all, output_dir / "fig2_discount_curve.png")
    plot_zero_vs_swap(T_all, zero_cc, years, S, T, r, output_dir / "fig3_zero_vs_swap.png")

    # --- OUTPUT: CSV FILE ------------------------------
    results.to_csv(output_dir / "discount_curve.csv", index=False)


if __name__ == "__main__":
    do_task()
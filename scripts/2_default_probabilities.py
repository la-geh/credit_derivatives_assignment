"""
---------------------------------------------------------
Script to bootstrap piecewise-constant default intensities from the CDS
spread curves (19/11/2026) and compute risk-neutral survival and default
probabilities.
Authors: lageh
Created: December 2026
---------------------------------------------------------
"""

# --- LOAD LIBRARIES ------------------------------------
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

# --- LOAD CUSTOM FUNCTIONS -----------------------------
sys.path.append(str(Path(__file__).resolve().parent.parent))
from functions.cds import survival, bootstrap_intensities, cds_value
from plots.plot_functions import plot_cds_spreads, plot_intensities, plot_default_probabilities

def do_task():
    # --- PRELIMINARIES ---------------------------------
    root = Path(__file__).resolve().parent.parent
    input_file = root / "input" / "market_data3.xlsx"
    output_dir = root / "output"

    # --- LOAD DATA -------------------------------------
    df = pd.read_excel(input_file, sheet_name="CDS spread_2026", header=None)
    names = df.iloc[1, 2:8].tolist()
    mat = df.iloc[2:12, 1].to_numpy(dtype=float)
    spreads = df.iloc[2:12, 2:8].to_numpy(dtype=float) / 1e4  # convert bps to decimal

    curve = pd.read_csv(output_dir / "discount_curve.csv")

    # --- PAYMENT GRID AND DISCOUNT FACTORS -------------
    delta = 0.5  # semiannual payments
    t = np.arange(delta, 30 + delta, delta)       # 0.5, 1.0, ..., 30.0
    P = CubicSpline(curve["T"], curve["P(0,T)"])(t)

    # --- BOOTSTRAP ALL NAMES ---------------------------
    lambdas = {}
    survival_prob = {}
    for j, name in enumerate(names):
        lam = bootstrap_intensities(spreads[:, j], t, P, mat)
        lambdas[name] = lam
        survival_prob[name] = survival(mat, lam, mat)

    lam_table = pd.DataFrame(lambdas, index=mat) * 100
    surv_table = pd.DataFrame(survival_prob, index=mat) * 100
    default_table = 100 - surv_table

    # --- CHECK: MODEL SPREADS VS MARKET SPREADS ---------
    max_err = 0.0
    for j, name in enumerate(names):
        lam = lambdas[name]
        for k in range(len(mat)):
            m = t <= mat[k] + 1e-9
            Q = survival(t[m], lam, mat)
            Q_prev = np.concatenate([[1.0], Q[:-1]])
            s_model = 0.6 * np.sum(P[m] * (Q_prev - Q)) / (delta * np.sum(P[m] * Q))
            max_err = max(max_err, abs(s_model - spreads[k, j]) * 1e4)   # in bp
    print(f"\nMax |model spread - market spread|: {max_err:.2e} bp")
    # --- OUTPUT ----------------------------------------
    print("Intensities (%):")
    print(lam_table.round(2))
    print("\nDefault probabilities Q(tau <= T) (%):")
    print(default_table.round(2))

    lam_table.to_csv(output_dir / "cds_intensities.csv")
    default_table.to_csv(output_dir / "cds_default_probabilities.csv")
    surv_table.to_csv(output_dir / "cds_survival_probabilities.csv")

    # --- OUTPUT: FIGURES -------------------------------
    t_plot = np.linspace(0, 30, 301)
    default_curves = {name: 1 - survival(t_plot, lambdas[name], mat) for name in names}

    plot_cds_spreads(mat, spreads, names, output_dir / "fig4_cds_spreads.png")
    plot_intensities(mat, lam_table, output_dir / "fig5_intensities.png")
    plot_default_probabilities(t_plot, default_curves, output_dir / "fig6_default_probabilities.png")


if __name__ == "__main__":
    do_task()
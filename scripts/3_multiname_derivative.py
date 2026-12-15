"""
---------------------------------------------------------
Script to price a 5-year multiname credit derivative (pays 1 EUR if no name
in the pool defaults) by Monte Carlo with a Gaussian copula fitted to the
time series of CDS spreads.
Authors: lageh
Created: December 2026
---------------------------------------------------------
"""

# --- LOAD LIBRARIES ------------------------------------
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, multivariate_normal

# --- LOAD CUSTOM FUNCTIONS -----------------------------
sys.path.append(str(Path(__file__).resolve().parent.parent))
from functions.copula import default_prob, pseudo_uniform, fit_gaussian_copula, simulate_survival
from plots.plot_functions import plot_cds_history, plot_correlation, plot_convergence

def do_task():
    # --- PRELIMINARIES ---------------------------------
    root = Path(__file__).resolve().parent.parent
    input_file = root / "input" / "CDS_time_series.xlsx"
    output_dir = root / "output"

    T = 5.0
    rec = 0.4
    P05 = 0.95
    n_sim = 1_000_000

    # --- LOAD DATA -------------------------------------
    cds = pd.read_excel(input_file, skiprows=range(1, 8), index_col=0, parse_dates=True).astype(float).sort_index()
    names = cds.columns.tolist()

    # --- FIT THE GAUSSIAN COPULA -----------------------
    pd_series = default_prob(cds.to_numpy() / 1e4, T, rec)
    u = pseudo_uniform(pd_series)
    C = fit_gaussian_copula(u)

    # --- HAZARD RATES FROM THE LAST SPREAD -------------
    lambdas = cds.iloc[-1].to_numpy() / 1e4 / (1 - rec)
    p = 1 - np.exp(-lambdas * T)

    # --- MONTE CARLO -----------------------------------
    alive = simulate_survival(lambdas, C, n_sim, T)
    payoff = alive.all(axis=1)
    fv = P05 * payoff.mean()
    se = P05 * payoff.std(ddof=1) / np.sqrt(n_sim)

    fv_exact = P05 * multivariate_normal(cov=C).cdf(-norm.ppf(p))

    # --- BENCHMARKS ------------------------------------
    fv_indep = P05 * np.prod(1 - p)
    fv_perfect = P05 * np.min(1 - p)

    # --- OUTPUT ----------------------------------------
    corr_table = pd.DataFrame(C, index=names, columns=names)
    name_table = pd.DataFrame({"CDS (bp)": cds.iloc[-1].to_numpy(),
                               "lambda (%)": lambdas * 100,
                               "PD 5Y (%)": p * 100,
                               "PD 5Y simulated (%)": (1 - alive.mean(axis=0)) * 100}, index=names)
    print("Copula correlation matrix:")
    print(corr_table.round(3))
    print("\nSingle names:")
    print(name_table.round(3))
    print(f"\nP(no default)       : {payoff.mean():.4f}")
    print(f"FV Monte Carlo      : {fv:.4f}  (std error {se:.5f})")
    print(f"95% interval        : [{fv - 1.96 * se:.4f}, {fv + 1.96 * se:.4f}]")
    print(f"FV Gaussian CDF     : {fv_exact:.4f}")
    print(f"FV independence     : {fv_indep:.4f}")
    print(f"FV perfect dependence: {fv_perfect:.4f}")

    corr_table.to_csv(output_dir / "copula_correlation.csv")
    name_table.to_csv(output_dir / "multiname_single_names.csv")

    # --- OUTPUT: FIGURES -------------------------------
    n = np.unique(np.logspace(2, np.log10(n_sim), 300).astype(int))
    q = np.cumsum(payoff)[n - 1] / n                         # running average after n simulations
    half_width = 1.96 * P05 * np.sqrt(q * (1 - q) / n)

    plot_cds_history(cds, output_dir / "fig7_cds_history.png")
    plot_correlation(C, names, output_dir / "fig8_copula_correlation.png")
    plot_convergence(n, P05 * q, half_width, fv_exact, output_dir / "fig9_mc_convergence.png")


if __name__ == "__main__":
    do_task()
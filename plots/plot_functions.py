"""
---------------------------------------------------------
Plotting functions for the zero-coupon bond curve (Exercise 1).
Authors: lageh
Created: November 2026
---------------------------------------------------------
"""
import matplotlib.pyplot as plt
from functions import cds
from functions.nss import nss

# same colours for all figures
plt.rcParams["axes.prop_cycle"] = plt.cycler(
    color=["#14613F", "#D9A441", "#5FAE7B", "#C4622D", "#8A8F98", "#2B2D2F"])


def plot_nss_fit(T, r, T_full, params, save_path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})

    ax1.plot(T_full, nss(T_full, *params) * 100, label="NSS fit")
    ax1.scatter(T, r * 100, color="black", zorder=3, label="Market (19/11/2026)")
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("Euribor swap curve: market vs. Nelson-Siegel-Svensson fit")
    ax1.legend()
    ax1.grid(alpha=0.3)

    errors_bp = (nss(T, *params) - r) * 1e4
    ax2.bar(T, errors_bp, width=0.15)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xlabel("Maturity (years)")
    ax2.set_ylabel("Error (bp)")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_discount_curve(T_all, P_all, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(T_all, P_all, marker="o", markersize=4)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("P(0, T)")
    ax.set_title("Bootstrapped risk-free discount curve (19/11/2026)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_zero_vs_swap(T_all, zero_cc, years, S, T, r, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(T_all, zero_cc * 100, marker="o", markersize=4, label="Zero rate (cont. comp.)")
    ax.plot(years, S * 100, linestyle="--", label="Swap rate (NSS)")
    ax.scatter(T, r * 100, color="black", zorder=3, s=15, label="Market quotes")
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Rate (%)")
    ax.set_title("Zero rates vs. swap rates")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_cds_spreads(mat, spreads, names, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for j, name in enumerate(names):
        ax.plot(mat, spreads[:, j] * 1e4, marker="o", markersize=4, label=name)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("CDS spread (bp)")
    ax.set_title("CDS spread curves (19/11/2026)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_intensities(mat, lam_table, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    edges = [0.0] + list(mat)
    for name in lam_table.columns:
        lam = lam_table[name].to_numpy()
        ax.stairs(lam, edges, label=name, linewidth=1.5, baseline=None)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Default intensity λ (%)")
    ax.set_title("Bootstrapped piecewise-constant default intensities")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_default_probabilities(t_plot, default_curves, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, curve in default_curves.items():
        ax.plot(t_plot, curve * 100, label=name)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Q(τ ≤ t) (%)")
    ax.set_title("Risk-neutral default probabilities")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

def plot_cds_history(cds, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    daily = cds.asfreq("B")
    for name in daily.columns:
        ax.plot(daily.index, daily[name], linewidth=1.2, label=name)
    ax.set_xlabel("Date")
    ax.set_ylabel("5Y CDS spread (bp)")
    ax.set_title("5Y CDS spreads of the pool")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_correlation(C, names, save_path):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(C, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center",
                    color="white" if C[i, j] > 0.6 else "black")
    fig.colorbar(im, label="Correlation")
    ax.set_title("Fitted Gaussian copula correlation matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_convergence(n, fv, half_width, fv_exact, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(n, fv, label="Monte Carlo")
    ax.fill_between(n, fv - half_width, fv + half_width, alpha=0.25, label="95% confidence interval")
    ax.axhline(fv_exact, color="black", linestyle="--", linewidth=1, label="Gaussian CDF (numerical integration)")
    ax.set_xscale("log")
    ax.set_xlabel("Number of simulations")
    ax.set_ylabel("Fair value (EUR)")
    ax.set_title("Convergence of the Monte Carlo fair value")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


#def plot_mc_rate(n_grid, rmse, slopes, save_path):
#    _, ax = plt.subplots(figsize=(8, 5))
#    for method in rmse:
#        ax.loglog(n_grid, rmse[method], marker="o", markersize=4,
#                  label=f"{method} (slope {slopes[method]:.2f})")
#    ref = rmse["Plain"][0] * (n_grid / n_grid[0]) ** (-0.5)
#    ax.loglog(n_grid, ref, color="black", linestyle="--", linewidth=1, label="Theory: slope -0.50")
#    ax.set_xlabel("Number of simulations N")
#    ax.set_ylabel("RMSE of the fair value (EUR)")
#    ax.set_title("Monte Carlo convergence rate")
#    ax.legend()
#    ax.grid(alpha=0.3)
#    plt.tight_layout()
#    plt.savefig(save_path, dpi=200)
#    plt.close()
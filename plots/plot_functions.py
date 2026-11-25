"""
---------------------------------------------------------
Plotting functions for the zero-coupon bond curve (Exercise 1).
Authors: lageh
Created: November 2026
---------------------------------------------------------
"""
import matplotlib.pyplot as plt
from functions.nss import nss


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
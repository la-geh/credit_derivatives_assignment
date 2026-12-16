# Credit Derivatives Assignment

Python code for the assignment of the course *Credit and Weather Derivatives*
(Prof. Marco Di Francesco, University of Bologna).

## Assignments

| | Assignment | Method | Script | Functions |
|---|---|---|---|---|
| 1 | Risk-free zero-coupon bond curve | Nelson-Siegel-Svensson fit of the Euribor swap curve, then bootstrap of the discount factors | `scripts/1_zero_coupon_bond_curve.py` | `nss.py`, `helper_functions.py` |
| 2 | Default probabilities from CDS spreads | Bootstrap of piecewise-constant default intensities for six companies | `scripts/2_default_probabilities.py` | `cds.py` |
| 3 | Multiname credit derivative | Gaussian copula fitted to CDS spreads, Monte Carlo pricing with constant hazard rates | `scripts/3_multiname_derivative.py` | `copula.py` |

## Main results (19/11/2026)

- **Assignment 1:** the NSS curve fits the market rates with a root mean squared error of 2.7 bp; P(0,10) = 0.710 and P(0,30) = 0.391.
- **Assignment 2:** 5-year default probabilities range from 3.9% (Banco Santander) to 15.9% (Schaeffler).
- **Assignment 3:** the fair value of the derivative is 0.818 EUR (95% confidence interval: 0.8175 to 0.8187).

## Structure

```
functions/   model functions
plots/       plotting functions
scripts/     one script per assignment
input/       market data (not included)
output/      figures and result tables, created by the scripts (not included)
```

## How to run

Requires Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib` and `openpyxl`:

```
pip install numpy scipy pandas matplotlib openpyxl
```

Place `market_data3.xlsx` and `CDS_time_series.xlsx` in `input/`, then run from the project folder:

```
python scripts/1_zero_coupon_bond_curve.py
python scripts/2_default_probabilities.py
python scripts/3_multiname_derivative.py
```

Run script 1 first: script 2 uses its discount curve.
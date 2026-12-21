# Convergence rate and rate-aware subsampling variance

Nonlinear scenario. Oracle: 60 datasets at each n in [50, 100, 200, 400]. Subsampling: 30 datasets, B = 100 subsamples at m = 50, 100, 150 of n = 200 subjects.

## Oracle rate: Var(estimate) across datasets vs number of subjects

|  | s2b (refit) | s2e (midpoint) | ICC (midpoint) |
|---|---|---|---|
| beta (Var ~ n^-2beta) | 1.023 | 0.596 | 0.669 |
| beta 95% CI lo | 0.700 | 0.448 | 0.541 |
| beta 95% CI hi | 1.229 | 0.752 | 0.790 |
| Var n=50 (x1e-4) | 772.934 | 532.710 | 61.297 |
| mean n=50 | 0.471 | 1.138 | 0.282 |
| Var n=100 (x1e-4) | 182.533 | 279.158 | 26.042 |
| mean n=100 | 0.350 | 1.058 | 0.246 |
| Var n=200 (x1e-4) | 29.235 | 79.635 | 10.689 |
| mean n=200 | 0.302 | 1.033 | 0.226 |
| Var n=400 (x1e-4) | 12.621 | 51.506 | 3.744 |
| mean n=400 | 0.287 | 1.053 | 0.214 |

beta = 0.5 is the parametric (1/n) rate that delete-d and bootstrap scaling assume.

## Variance corrections at n = 200, per dataset

SD ratio: sqrt(mean estimated variance / oracle Var at n = 200); 1 = calibrated.

|  | s2b (refit) | s2e (midpoint) | ICC (midpoint) |
|---|---|---|---|
| full bootstrap | 1.464 | 1.350 | 1.092 |
| delete-d m=50 | 2.246 | 1.443 | 1.197 |
| delete-d m=100 | 1.666 | 1.449 | 1.125 |
| delete-d m=150 | 1.830 | 1.471 | 1.277 |
| rate fit | 4.589 | 2.850 | 2.499 |
| rate fit + seed term | 0.723 | 1.251 | 0.856 |
| oracle beta | 1.037 | 1.275 | 0.963 |

Coverage of theta - bias +/- 1.96 sqrt(V), bias from the m = 100 subsamples (nominal 0.95):

|  | s2b (refit) | s2e (midpoint) | ICC (midpoint) |
|---|---|---|---|
| full bootstrap | 1.000 | 1.000 | 0.967 |
| delete-d m=50 | 1.000 | 1.000 | 1.000 |
| delete-d m=100 | 1.000 | 1.000 | 1.000 |
| delete-d m=150 | 1.000 | 1.000 | 0.967 |
| rate fit | 0.867 | 0.967 | 0.967 |
| rate fit + seed term | 0.600 | 0.933 | 0.800 |
| oracle beta | 0.900 | 0.967 | 0.933 |

Per-dataset fitted beta (quartiles): s2b (refit) 0.89 / 1.07 / 1.34 (oracle 1.02); s2e (midpoint) 0.38 / 0.59 / 0.69 (oracle 0.60); ICC (midpoint) 0.39 / 0.60 / 0.77 (oracle 0.67)

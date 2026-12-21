# What an lmer fit adds

Nonlinear scenario unless stated.

## Last-layer REML: lmer(y ~ H + (1|subject)), H = last hidden layer

60 datasets (n = 200), paired with the oracle datasets (refit identical in 60 of 60).
Truth: s2e = 1, s2b = 0.25, ICC = 0.2. Mean (SD across datasets).

|  | s2e | s2b | ICC |
|---|---|---|---|
| ML refit, f fixed | 0.939 (0.066) | 0.302 (0.054) | 0.242 (0.033) |
| midpoint (s2e) | 1.033 (0.089) | 0.302 (0.054) | 0.226 (0.033) |
| last-layer ML | 0.914 (0.063) | 0.263 (0.044) | 0.223 (0.031) |
| last-layer REML | 0.927 (0.064) | 0.267 (0.044) | 0.224 (0.031) |

Active last-layer features: median 27 (range 22-31). REML minus ML s2e: mean 0.0128; midpoint minus refit s2e: mean 0.0935, so REML removes 14% of the gap the midpoint closes.

## Parametric bootstrap from the offset-LMM fit (retrain at the same n)

30 datasets, B = 100. Generator: f_hat, s2b = refit, s2e = midpoint.
SD ratio = sqrt(mean bootstrap variance / oracle Var at n = 200, 60 datasets); 1 = calibrated.

|  | s2b (refit) | s2e (midpoint) | ICC (midpoint) |
|---|---|---|---|
| SD ratio | 0.890 | 0.851 | 0.906 |

Coverage of the truth (nominal 0.95):

|  | s2b (refit) | s2e (midpoint) | ICC (midpoint) |
|---|---|---|---|
| percentile | 0.667 | 0.933 | 0.733 |
| basic | 0.967 | 0.867 | 0.967 |
| normal, bias-corrected | 0.967 | 0.900 | 0.967 |

Bias: actual (estimate - truth), parametric-bootstrap estimate (mean* - generator), and the bias-corrected mean:

|  | actual bias | bootstrap bias | corrected mean |
|---|---|---|---|
| s2b (refit) | 0.046 | 0.032 | 0.264 |
| s2e (midpoint) | 0.025 | -0.005 | 1.031 |
| ICC (midpoint) | 0.024 | 0.019 | 0.205 |

## Parametric bootstrap with the last-layer generator, by scenario

Generator: [1, H] beta_hat from last-layer REML, s2b from last-layer REML, s2e midpoint. Retrain at n = 200. Oracle: 60 fresh datasets per scenario (lastlayer stage). Coverage: basic / bias-corrected normal / percentile (nominal 0.95).

### nonlinear (truth s2e = 1, s2b = 0.25; 40 datasets, B = 100; oracle 60)

|  | s2b refit | s2b last-layer | s2e midpoint | ICC midpoint | ICC last-layer + midpoint |
|---|---|---|---|---|---|
| mean (oracle) | 0.302 | 0.267 | 1.033 | 0.226 | 0.206 |
| oracle SD | 0.054 | 0.044 | 0.089 | 0.033 | 0.030 |
| SD ratio | 0.862 | 0.893 | 0.873 | 0.898 | 0.885 |
| actual bias | 0.045 | 0.013 | 0.039 | 0.021 | 0.002 |
| bootstrap bias | 0.033 | 0.010 | 0.003 | 0.019 | 0.006 |
| corrected mean | 0.262 | 0.253 | 1.036 | 0.202 | 0.197 |
| coverage basic | 0.875 | 0.925 | 0.900 | 0.875 | 0.900 |
| coverage bc-normal | 0.975 | 0.950 | 0.850 | 0.950 | 0.925 |
| coverage percentile | 0.850 | 0.950 | 0.875 | 0.900 | 0.925 |

### linear (truth s2e = 1, s2b = 0.25; 40 datasets, B = 100; oracle 60)

|  | s2b refit | s2b last-layer | s2e midpoint | ICC midpoint | ICC last-layer + midpoint |
|---|---|---|---|---|---|
| mean (oracle) | 0.270 | 0.258 | 0.972 | 0.217 | 0.210 |
| oracle SD | 0.042 | 0.042 | 0.072 | 0.030 | 0.031 |
| SD ratio | 1.007 | 0.879 | 0.899 | 0.964 | 0.853 |
| actual bias | 0.017 | 0.007 | -0.022 | 0.014 | 0.008 |
| bootstrap bias | 0.023 | 0.008 | -0.004 | 0.015 | 0.006 |
| corrected mean | 0.244 | 0.249 | 0.982 | 0.199 | 0.203 |
| coverage basic | 0.900 | 0.950 | 0.875 | 0.950 | 0.950 |
| coverage bc-normal | 0.950 | 0.950 | 0.900 | 1.000 | 0.950 |
| coverage percentile | 0.975 | 0.975 | 0.875 | 0.925 | 0.950 |

### null (truth s2e = 1, s2b = 0; 40 datasets, B = 100; oracle 60)

|  | s2b refit | s2b last-layer | s2e midpoint | ICC midpoint | ICC last-layer + midpoint |
|---|---|---|---|---|---|
| mean (oracle) | 0.043 | 0.019 | 1.022 | 0.040 | 0.018 |
| oracle SD | 0.024 | 0.013 | 0.067 | 0.021 | 0.012 |
| SD ratio | 0.928 | 1.184 | 1.102 | 0.925 | 1.136 |
| actual bias | 0.044 | 0.021 | 0.050 | 0.039 | 0.019 |
| bootstrap bias | 0.033 | 0.016 | -0.004 | 0.029 | 0.015 |
| corrected mean | 0.011 | 0.005 | 1.053 | 0.010 | 0.005 |
| coverage basic | 0.750 | 0.975 | 0.875 | 0.700 | 0.950 |
| coverage bc-normal | 0.875 | 0.950 | 0.850 | 0.875 | 0.950 |
| coverage percentile | 0.050 | 0.225 | 0.875 | 0.050 | 0.225 |

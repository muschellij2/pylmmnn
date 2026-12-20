# Remedies for Wald undercoverage with a learned f

Nominal 95%%. Target = attainable value (true value for simulated cells). Coverage with Monte Carlo SE; mean interval width; "est" = mean point estimate (bootstrap bias-corrected for bcnorm).

## actigraphy (40 datasets, B=40, K=5)

| quantity | target | method | est | coverage (MCSE) | width |
|---|---|---|---|---|---|
| residual | 1.030 | wald | 0.870 | 0.10 (0.05) | 0.114 |
| residual | 1.030 | crossfit | 1.268 | 0.00 (0.00) | 0.166 |
| residual | 1.030 | basic | 0.870 | 0.90 (0.05) | 0.379 |
| residual | 1.030 | bcnorm | 0.977 | 0.93 (0.04) | 0.412 |
| residual | 1.030 | pct | 0.870 | 0.10 (0.05) | 0.307 |
| group0 | 0.252 | wald | 0.312 | 0.60 (0.08) | 0.159 |
| group0 | 0.252 | crossfit | 0.289 | 0.88 (0.05) | 0.166 |
| group0 | 0.252 | basic | 0.312 | 0.82 (0.06) | 0.151 |
| group0 | 0.252 | bcnorm | 0.276 | 0.82 (0.06) | 0.165 |
| group0 | 0.252 | pct | 0.312 | 0.38 (0.08) | 0.199 |
| icc:group0 | 0.196 | wald | 0.264 | 0.28 (0.07) | 0.102 |
| icc:group0 | 0.196 | crossfit | 0.186 | 0.97 (0.02) | 0.090 |
| icc:group0 | 0.196 | basic | 0.264 | 0.75 (0.07) | 0.102 |
| icc:group0 | 0.196 | bcnorm | 0.221 | 0.75 (0.07) | 0.112 |
| icc:group0 | 0.196 | pct | 0.264 | 0.03 (0.02) | 0.127 |

usable bootstrap replicates per dataset: min 40, median 40

## g_m4_s025_bal (40 datasets, B=40, K=5)

| quantity | target | method | est | coverage (MCSE) | width |
|---|---|---|---|---|---|
| residual | 1.000 | wald | 0.960 | 0.07 (0.04) | 0.309 |
| residual | 1.000 | crossfit | 1.515 | 0.00 (0.00) | 0.487 |
| residual | 1.000 | basic | 0.960 | 0.75 (0.07) | 1.296 |
| residual | 1.000 | bcnorm | 1.114 | 0.85 (0.06) | 1.559 |
| residual | 1.000 | pct | 0.960 | 0.93 (0.04) | 0.957 |
| group0 | 0.250 | wald | 0.319 | 0.78 (0.07) | 0.336 |
| group0 | 0.250 | crossfit | 0.257 | 0.95 (0.03) | 0.417 |
| group0 | 0.250 | basic | 0.319 | 0.68 (0.07) | 0.343 |
| group0 | 0.250 | bcnorm | 0.317 | 0.78 (0.07) | 0.359 |
| group0 | 0.250 | pct | 0.319 | 0.78 (0.07) | 0.324 |
| icc:group0 | 0.200 | wald | 0.265 | 0.62 (0.08) | 0.208 |
| icc:group0 | 0.200 | crossfit | 0.144 | 1.00 (0.00) | 0.204 |
| icc:group0 | 0.200 | basic | 0.265 | 0.85 (0.06) | 0.291 |
| icc:group0 | 0.200 | bcnorm | 0.234 | 0.95 (0.03) | 0.316 |
| icc:group0 | 0.200 | pct | 0.265 | 0.85 (0.06) | 0.319 |

usable bootstrap replicates per dataset: min 40, median 40

## g_m4_s025_unbal (40 datasets, B=40, K=5)

| quantity | target | method | est | coverage (MCSE) | width |
|---|---|---|---|---|---|
| residual | 1.000 | wald | 0.897 | 0.23 (0.07) | 0.287 |
| residual | 1.000 | crossfit | 1.548 | 0.00 (0.00) | 0.493 |
| residual | 1.000 | basic | 0.897 | 0.78 (0.07) | 1.323 |
| residual | 1.000 | bcnorm | 1.049 | 0.85 (0.06) | 1.589 |
| residual | 1.000 | pct | 0.897 | 0.88 (0.05) | 1.011 |
| group0 | 0.250 | wald | 0.301 | 0.93 (0.04) | 0.327 |
| group0 | 0.250 | crossfit | 0.259 | 0.95 (0.03) | 0.430 |
| group0 | 0.250 | basic | 0.301 | 0.88 (0.05) | 0.376 |
| group0 | 0.250 | bcnorm | 0.307 | 0.90 (0.05) | 0.890 |
| group0 | 0.250 | pct | 0.301 | 0.93 (0.04) | 0.316 |
| icc:group0 | 0.200 | wald | 0.273 | 0.53 (0.08) | 0.213 |
| icc:group0 | 0.200 | crossfit | 0.144 | 1.00 (0.00) | 0.205 |
| icc:group0 | 0.200 | basic | 0.273 | 0.85 (0.06) | 0.314 |
| icc:group0 | 0.200 | bcnorm | 0.244 | 1.00 (0.00) | 0.356 |
| icc:group0 | 0.200 | pct | 0.273 | 0.82 (0.06) | 0.324 |

usable bootstrap replicates per dataset: min 39, median 40

# S4 comparator: GPBoost on the raw curves

Same datasets as results/summary.md (run_sim.py points; 200 subjects x 10 days). cover = coverage of nominal 95% log-scale Wald intervals from GPBoost's standard errors; GPBoost gives no ICC interval. f MSE: in-sample error of the boosted mean against the true g.

## Scenario `nonlinear` (truth s2e = 1.00, s2b = 0.25, ICC = 0.200; 40 datasets)

|  | mean s2e | mean s2b | mean ICC | RMSE s2e | RMSE s2b | RMSE ICC | cover s2e | cover s2b | f MSE |
|---|---|---|---|---|---|---|---|---|---|
| linear functional LMM (GPModel, ML) | 1.341 | 0.445 | 0.248 | 0.347 | 0.210 | 0.056 | 0.00 | 0.05 |  |
| GPBoost, tuned boosting | 0.793 | 0.335 | 0.300 | 0.254 | 0.120 | 0.127 | 0.15 | 0.53 | 0.222 |

## Scenario `linear` (truth s2e = 1.00, s2b = 0.25, ICC = 0.200; 40 datasets)

|  | mean s2e | mean s2b | mean ICC | RMSE s2e | RMSE s2b | RMSE ICC | cover s2e | cover s2b | f MSE |
|---|---|---|---|---|---|---|---|---|---|
| linear functional LMM (GPModel, ML) | 0.974 | 0.244 | 0.200 | 0.046 | 0.030 | 0.021 | 0.80 | 0.97 |  |
| GPBoost, tuned boosting | 0.837 | 0.279 | 0.250 | 0.174 | 0.051 | 0.057 | 0.03 | 0.80 | 0.099 |

## Scenario `null` (truth s2e = 1.00, s2b = 0.00, ICC = 0.000; 40 datasets)

|  | mean s2e | mean s2b | mean ICC | RMSE s2e | RMSE s2b | RMSE ICC | cover s2e | cover s2b | f MSE |
|---|---|---|---|---|---|---|---|---|---|
| linear functional LMM (GPModel, ML) | 1.360 | 0.208 | 0.130 | 0.365 | 0.223 | 0.137 | 0.00 | 0.00 |  |
| GPBoost, tuned boosting | 0.796 | 0.043 | 0.055 | 0.257 | 0.051 | 0.072 | 0.10 | 0.00 | 0.167 |

With s2b = 0 (null) a log-scale interval cannot cover the truth, so its s2b coverage is 0 by construction.

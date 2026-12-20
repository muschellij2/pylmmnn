# Wald intervals for variance components: f learned vs f known (oracle)

Nominal 95%. bias = mean estimate - target; SD = empirical SD of estimates; SE = mean Wald SE (SE/SD < 1: intervals too narrow). MC SE of coverage in parentheses.

## actigraphy (101 datasets)

| quantity | f | target | bias | SD | mean SE | SE/SD | coverage | width |
|---|---|---|---|---|---|---|---|---|
| residual | learned | 1.000 | -0.114 | 0.109 | 0.030 | 0.27 | 0.218 (0.041) | 0.116 |
| residual | oracle | 1.000 | -0.001 | 0.032 | 0.033 | 1.03 | 0.950 (0.022) | 0.131 |
| group0 | learned | 0.250 | +0.071 | 0.077 | 0.041 | 0.54 | 0.634 (0.048) | 0.163 |
| group0 | oracle | 0.250 | +0.002 | 0.035 | 0.035 | 1.00 | 0.970 (0.017) | 0.140 |
| icc:group0 | learned | 0.200 | +0.065 | 0.040 | 0.026 | 0.66 | 0.337 (0.047) | 0.102 |
| icc:group0 | oracle | 0.200 | +0.001 | 0.023 | 0.024 | 1.00 | 0.960 (0.019) | 0.093 |
| residual (attainable) | learned | 1.030 | -0.144 | 0.109 | 0.030 | 0.27 | 0.119 (0.032) | 0.116 |
| residual (attainable) | oracle | 1.030 | -0.031 | 0.032 | 0.033 | 1.03 | 0.871 (0.033) | 0.131 |
| group0 (attainable) | learned | 0.252 | +0.069 | 0.077 | 0.041 | 0.54 | 0.634 (0.048) | 0.163 |
| group0 (attainable) | oracle | 0.252 | -0.000 | 0.035 | 0.035 | 1.00 | 0.960 (0.019) | 0.140 |
| icc:group0 (attainable) | learned | 0.196 | +0.069 | 0.040 | 0.026 | 0.66 | 0.287 (0.045) | 0.102 |
| icc:group0 (attainable) | oracle | 0.196 | +0.005 | 0.023 | 0.024 | 1.00 | 0.960 (0.019) | 0.093 |

best epoch: median 22 (10th pct 15)

## binom_m10_s1 (101 datasets)

| quantity | f | target | bias | SD | mean SE | SE/SD | coverage | width |
|---|---|---|---|---|---|---|---|---|
| group0 | learned | 1.000 | -0.149 | 0.198 | 0.217 | 1.09 | 0.931 (0.025) | 0.885 |
| group0 | oracle | 1.000 | -0.048 | 0.244 | 0.235 | 0.96 | 0.931 (0.025) | 0.958 |
| icc:group0 | learned | 0.233 | -0.029 | 0.038 | 0.041 | 1.07 | 0.931 (0.025) | 0.162 |
| icc:group0 | oracle | 0.233 | -0.011 | 0.044 | 0.042 | 0.96 | 0.931 (0.025) | 0.166 |

best epoch: median 10 (10th pct 3)

## g_m10_s025_bal (102 datasets)

| quantity | f | target | bias | SD | mean SE | SE/SD | coverage | width |
|---|---|---|---|---|---|---|---|---|
| residual | learned | 1.000 | -0.112 | 0.174 | 0.042 | 0.24 | 0.294 (0.045) | 0.164 |
| residual | oracle | 1.000 | +0.002 | 0.050 | 0.047 | 0.94 | 0.941 (0.023) | 0.185 |
| group0 | learned | 0.250 | +0.018 | 0.057 | 0.051 | 0.89 | 0.941 (0.023) | 0.203 |
| group0 | oracle | 0.250 | -0.002 | 0.045 | 0.050 | 1.10 | 0.971 (0.017) | 0.199 |
| icc:group0 | learned | 0.200 | +0.034 | 0.041 | 0.035 | 0.86 | 0.765 (0.042) | 0.138 |
| icc:group0 | oracle | 0.200 | -0.002 | 0.031 | 0.033 | 1.08 | 0.971 (0.017) | 0.130 |

best epoch: median 37 (10th pct 21)

## g_m10_s025_unbal (102 datasets)

| quantity | f | target | bias | SD | mean SE | SE/SD | coverage | width |
|---|---|---|---|---|---|---|---|---|
| residual | learned | 1.000 | -0.171 | 0.103 | 0.039 | 0.38 | 0.147 (0.035) | 0.153 |
| residual | oracle | 1.000 | -0.001 | 0.051 | 0.047 | 0.92 | 0.922 (0.027) | 0.185 |
| group0 | learned | 0.250 | +0.018 | 0.051 | 0.051 | 1.00 | 0.941 (0.023) | 0.203 |
| group0 | oracle | 0.250 | +0.003 | 0.047 | 0.051 | 1.07 | 0.951 (0.021) | 0.205 |
| icc:group0 | learned | 0.200 | +0.044 | 0.036 | 0.036 | 1.02 | 0.745 (0.043) | 0.142 |
| icc:group0 | oracle | 0.200 | +0.001 | 0.031 | 0.034 | 1.08 | 0.941 (0.023) | 0.133 |

best epoch: median 41 (10th pct 26)

## g_m10_s10_bal (102 datasets)

| quantity | f | target | bias | SD | mean SE | SE/SD | coverage | width |
|---|---|---|---|---|---|---|---|---|
| residual | learned | 1.000 | -0.045 | 0.184 | 0.045 | 0.25 | 0.363 (0.048) | 0.177 |
| residual | oracle | 1.000 | +0.002 | 0.050 | 0.047 | 0.94 | 0.941 (0.023) | 0.185 |
| group0 | learned | 1.000 | -0.013 | 0.153 | 0.153 | 1.00 | 0.951 (0.021) | 0.609 |
| group0 | oracle | 1.000 | -0.010 | 0.150 | 0.154 | 1.03 | 0.961 (0.019) | 0.614 |
| icc:group0 | learned | 0.500 | +0.009 | 0.053 | 0.040 | 0.77 | 0.853 (0.035) | 0.157 |
| icc:group0 | oracle | 0.500 | -0.006 | 0.041 | 0.041 | 0.99 | 0.971 (0.017) | 0.159 |

best epoch: median 29 (10th pct 16)

## g_m10_s10_unbal (102 datasets)

| quantity | f | target | bias | SD | mean SE | SE/SD | coverage | width |
|---|---|---|---|---|---|---|---|---|
| residual | learned | 1.000 | -0.114 | 0.111 | 0.042 | 0.38 | 0.304 (0.046) | 0.164 |
| residual | oracle | 1.000 | -0.001 | 0.052 | 0.047 | 0.91 | 0.922 (0.027) | 0.185 |
| group0 | learned | 1.000 | -0.006 | 0.147 | 0.154 | 1.05 | 0.941 (0.023) | 0.614 |
| group0 | oracle | 1.000 | +0.007 | 0.147 | 0.158 | 1.07 | 0.951 (0.021) | 0.628 |
| icc:group0 | learned | 0.500 | +0.028 | 0.044 | 0.041 | 0.93 | 0.892 (0.031) | 0.157 |
| icc:group0 | oracle | 0.500 | -0.000 | 0.037 | 0.041 | 1.10 | 0.961 (0.019) | 0.160 |

best epoch: median 34 (10th pct 21)

## g_m4_s025_bal (102 datasets)

| quantity | f | target | bias | SD | mean SE | SE/SD | coverage | width |
|---|---|---|---|---|---|---|---|---|
| residual | learned | 1.000 | +0.006 | 0.385 | 0.082 | 0.21 | 0.196 (0.039) | 0.323 |
| residual | oracle | 1.000 | -0.005 | 0.073 | 0.081 | 1.11 | 0.971 (0.017) | 0.320 |
| group0 | learned | 0.250 | +0.058 | 0.095 | 0.082 | 0.87 | 0.824 (0.038) | 0.339 |
| group0 | oracle | 0.250 | +0.007 | 0.073 | 0.074 | 1.02 | 0.931 (0.025) | 0.309 |
| icc:group0 | learned | 0.200 | +0.051 | 0.086 | 0.053 | 0.61 | 0.706 (0.045) | 0.207 |
| icc:group0 | oracle | 0.200 | +0.004 | 0.050 | 0.052 | 1.03 | 0.951 (0.021) | 0.205 |

best epoch: median 34 (10th pct 9)

## g_m4_s025_unbal (102 datasets)

| quantity | f | target | bias | SD | mean SE | SE/SD | coverage | width |
|---|---|---|---|---|---|---|---|---|
| residual | learned | 1.000 | -0.068 | 0.360 | 0.076 | 0.21 | 0.245 (0.043) | 0.297 |
| residual | oracle | 1.000 | +0.002 | 0.080 | 0.081 | 1.01 | 0.961 (0.019) | 0.319 |
| group0 | learned | 0.250 | +0.045 | 0.084 | 0.079 | 0.94 | 0.912 (0.028) | 0.331 |
| group0 | oracle | 0.250 | +0.001 | 0.067 | 0.075 | 1.13 | 0.980 (0.014) | 0.315 |
| icc:group0 | learned | 0.200 | +0.060 | 0.089 | 0.054 | 0.61 | 0.637 (0.048) | 0.212 |
| icc:group0 | oracle | 0.200 | -0.001 | 0.048 | 0.053 | 1.09 | 0.980 (0.014) | 0.208 |

best epoch: median 39 (10th pct 9)

## g_m4_s10_bal (102 datasets)

| quantity | f | target | bias | SD | mean SE | SE/SD | coverage | width |
|---|---|---|---|---|---|---|---|---|
| residual | learned | 1.000 | +0.059 | 0.392 | 0.086 | 0.22 | 0.284 (0.045) | 0.340 |
| residual | oracle | 1.000 | -0.005 | 0.073 | 0.081 | 1.11 | 0.971 (0.017) | 0.320 |
| group0 | learned | 1.000 | -0.007 | 0.197 | 0.179 | 0.91 | 0.892 (0.031) | 0.718 |
| group0 | oracle | 1.000 | +0.011 | 0.169 | 0.179 | 1.06 | 0.980 (0.014) | 0.717 |
| icc:group0 | learned | 0.500 | -0.004 | 0.088 | 0.050 | 0.57 | 0.725 (0.044) | 0.195 |
| icc:group0 | oracle | 0.500 | +0.001 | 0.048 | 0.051 | 1.05 | 0.951 (0.021) | 0.196 |

best epoch: median 33 (10th pct 9)

## g_m4_s10_unbal (102 datasets)

| quantity | f | target | bias | SD | mean SE | SE/SD | coverage | width |
|---|---|---|---|---|---|---|---|---|
| residual | learned | 1.000 | +0.052 | 0.348 | 0.086 | 0.25 | 0.304 (0.046) | 0.337 |
| residual | oracle | 1.000 | +0.002 | 0.081 | 0.082 | 1.01 | 0.961 (0.019) | 0.321 |
| group0 | learned | 1.000 | -0.018 | 0.202 | 0.183 | 0.91 | 0.922 (0.027) | 0.734 |
| group0 | oracle | 1.000 | -0.002 | 0.167 | 0.183 | 1.10 | 0.980 (0.014) | 0.734 |
| icc:group0 | learned | 0.500 | -0.007 | 0.083 | 0.052 | 0.62 | 0.755 (0.043) | 0.201 |
| icc:group0 | oracle | 0.500 | -0.004 | 0.049 | 0.052 | 1.07 | 0.961 (0.019) | 0.202 |

best epoch: median 29 (10th pct 9)

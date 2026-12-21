# Validation of the variance refit, restore_best_weights and Poisson GLMM

1000 fits, 0 failed. Truth: the generating variance. Oracle: full-data ML/Laplace refit with the true f as offset (equals lmer/glmer). SGD: the minibatch estimate. Refit: the package estimate. Mean (SD) over replicates.

## gauss1: gaussian, qs=(100,), s2b=(0.5,), s2e=1.0

| restore | n | epochs | best<last | s2b0 SGD | s2b0 refit | s2b0 oracle | s2e SGD | s2e refit | s2e oracle | RE cor | f MSE (test X) | test loss RE | test loss no RE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| True | 100 | 42.2 | 100% | 0.784 (0.097) | 0.512 (0.153) | 0.489 (0.081) | 1.030 (0.041) | 0.907 (0.138) | 0.993 (0.047) | 0.895 (0.020) | 0.225 (0.152) | 1.298 (0.133) | 1.697 (0.227) |
| False | 100 | 42.2 | 0% | 0.714 (0.102) | 0.509 (0.149) | 0.489 (0.081) | 0.985 (0.058) | 0.818 (0.094) | 0.993 (0.047) | 0.896 (0.020) | 0.215 (0.135) | 1.293 (0.120) | 1.689 (0.207) |

Paired restore=True minus False (100 reps): test loss RE +0.0046 (SE 0.0049); f MSE +0.0102 (SE 0.0059).

restore=True: s2b0 sgd bias +0.284 RMSE 0.300; s2b0 refit bias +0.012 RMSE 0.153; s2b0 oracle bias -0.011 RMSE 0.082; s2b0 refit-oracle +0.023 (SD 0.123); s2e sgd bias +0.030 RMSE 0.051; s2e refit bias -0.093 RMSE 0.166; s2e oracle bias -0.007 RMSE 0.047.

restore=False: s2b0 sgd bias +0.214 RMSE 0.238; s2b0 refit bias +0.009 RMSE 0.149; s2b0 oracle bias -0.011 RMSE 0.082; s2b0 refit-oracle +0.020 (SD 0.118); s2e sgd bias -0.015 RMSE 0.060; s2e refit bias -0.182 RMSE 0.205; s2e oracle bias -0.007 RMSE 0.047.

## gauss2: gaussian, qs=(50, 40), s2b=(0.5, 0.3), s2e=1.0

| restore | n | epochs | best<last | s2b0 SGD | s2b0 refit | s2b0 oracle | s2b1 SGD | s2b1 refit | s2b1 oracle | s2e SGD | s2e refit | s2e oracle | RE cor | f MSE (test X) | test loss RE | test loss no RE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| True | 100 | 40.9 | 100% | 0.722 (0.105) | 0.502 (0.100) | 0.504 (0.101) | 0.571 (0.111) | 0.274 (0.074) | 0.299 (0.078) | 0.966 (0.061) | 0.922 (0.068) | 1.000 (0.037) | 0.955 (0.011) | 0.179 (0.076) | 1.199 (0.124) | 1.934 (0.241) |
| False | 100 | 40.9 | 0% | 0.646 (0.112) | 0.500 (0.100) | 0.504 (0.101) | 0.454 (0.097) | 0.263 (0.071) | 0.299 (0.078) | 0.890 (0.067) | 0.870 (0.054) | 1.000 (0.037) | 0.954 (0.011) | 0.186 (0.061) | 1.209 (0.124) | 1.939 (0.232) |

Paired restore=True minus False (100 reps): test loss RE -0.0104 (SE 0.0032); f MSE -0.0068 (SE 0.0046).

restore=True: s2b0 sgd bias +0.222 RMSE 0.246; s2b0 refit bias +0.002 RMSE 0.100; s2b0 oracle bias +0.004 RMSE 0.101; s2b0 refit-oracle -0.002 (SD 0.027); s2b1 sgd bias +0.271 RMSE 0.293; s2b1 refit bias -0.026 RMSE 0.078; s2b1 oracle bias -0.001 RMSE 0.078; s2b1 refit-oracle -0.025 (SD 0.020); s2e sgd bias -0.034 RMSE 0.070; s2e refit bias -0.078 RMSE 0.104; s2e oracle bias +0.000 RMSE 0.037.

restore=False: s2b0 sgd bias +0.146 RMSE 0.184; s2b0 refit bias +0.000 RMSE 0.100; s2b0 oracle bias +0.004 RMSE 0.101; s2b0 refit-oracle -0.003 (SD 0.025); s2b1 sgd bias +0.154 RMSE 0.183; s2b1 refit bias -0.037 RMSE 0.080; s2b1 oracle bias -0.001 RMSE 0.078; s2b1 refit-oracle -0.036 (SD 0.019); s2e sgd bias -0.110 RMSE 0.129; s2e refit bias -0.130 RMSE 0.141; s2e oracle bias +0.000 RMSE 0.037.

## pois1: poisson, qs=(100,), s2b=(0.3,)

| restore | n | epochs | best<last | s2b0 SGD | s2b0 refit | s2b0 oracle | RE cor | f MSE (test X) | test loss RE | test loss no RE |
|---|---|---|---|---|---|---|---|---|---|---|
| True | 100 | 30.8 | 100% | 0.821 (0.126) | 0.354 (0.125) | 0.296 (0.046) | 0.912 (0.017) | 0.121 (0.101) | 1.369 (0.124) | 2.233 (0.398) |
| False | 100 | 30.8 | 0% | 0.723 (0.124) | 0.300 (0.048) | 0.296 (0.046) | 0.911 (0.017) | 0.086 (0.027) | 1.374 (0.123) | 2.088 (0.246) |

Paired restore=True minus False (100 reps): test loss RE -0.0052 (SE 0.0061); f MSE +0.0345 (SE 0.0099).

restore=True: s2b0 sgd bias +0.521 RMSE 0.536; s2b0 refit bias +0.054 RMSE 0.136; s2b0 oracle bias -0.004 RMSE 0.046; s2b0 refit-oracle +0.058 (SD 0.115).

restore=False: s2b0 sgd bias +0.423 RMSE 0.440; s2b0 refit bias +0.000 RMSE 0.048; s2b0 oracle bias -0.004 RMSE 0.046; s2b0 refit-oracle +0.004 (SD 0.021).

## pois2: poisson, qs=(50, 40), s2b=(0.3, 0.2)

| restore | n | epochs | best<last | s2b0 SGD | s2b0 refit | s2b0 oracle | s2b1 SGD | s2b1 refit | s2b1 oracle | RE cor | f MSE (test X) | test loss RE | test loss no RE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| True | 100 | 44.2 | 100% | 0.572 (0.184) | 0.307 (0.073) | 0.300 (0.060) | 0.505 (0.208) | 0.183 (0.051) | 0.200 (0.043) | 0.965 (0.009) | 0.114 (0.091) | 1.385 (0.157) | 2.970 (0.726) |
| False | 100 | 44.2 | 0% | 0.470 (0.159) | 0.297 (0.063) | 0.300 (0.060) | 0.374 (0.191) | 0.167 (0.044) | 0.200 (0.043) | 0.963 (0.010) | 0.116 (0.041) | 1.436 (0.171) | 2.910 (0.614) |

Paired restore=True minus False (100 reps): test loss RE -0.0506 (SE 0.0063); f MSE -0.0014 (SE 0.0081).

restore=True: s2b0 sgd bias +0.272 RMSE 0.328; s2b0 refit bias +0.007 RMSE 0.074; s2b0 oracle bias -0.000 RMSE 0.060; s2b0 refit-oracle +0.008 (SD 0.038); s2b1 sgd bias +0.305 RMSE 0.370; s2b1 refit bias -0.017 RMSE 0.054; s2b1 oracle bias -0.000 RMSE 0.043; s2b1 refit-oracle -0.016 (SD 0.033).

restore=False: s2b0 sgd bias +0.170 RMSE 0.232; s2b0 refit bias -0.003 RMSE 0.064; s2b0 oracle bias -0.000 RMSE 0.060; s2b0 refit-oracle -0.002 (SD 0.015); s2b1 sgd bias +0.174 RMSE 0.258; s2b1 refit bias -0.033 RMSE 0.054; s2b1 oracle bias -0.000 RMSE 0.043; s2b1 refit-oracle -0.032 (SD 0.023).

## binom1: binomial, qs=(100,), s2b=(1.0,)

| restore | n | epochs | best<last | s2b0 SGD | s2b0 refit | s2b0 oracle | RE cor | f MSE (test X) | test loss RE | test loss no RE |
|---|---|---|---|---|---|---|---|---|---|---|
| True | 100 | 24.6 | 100% | 0.969 (0.050) | 0.874 (0.239) | 0.972 (0.262) | 0.788 (0.041) | 0.470 (0.144) | 0.615 (0.034) | 0.668 (0.030) |
| False | 100 | 24.6 | 0% | 0.961 (0.068) | 0.976 (0.271) | 0.972 (0.262) | 0.787 (0.042) | 0.522 (0.257) | 0.623 (0.043) | 0.679 (0.039) |

Paired restore=True minus False (100 reps): test loss RE -0.0080 (SE 0.0016); f MSE -0.0523 (SE 0.0196).

restore=True: s2b0 sgd bias -0.031 RMSE 0.059; s2b0 refit bias -0.126 RMSE 0.270; s2b0 oracle bias -0.028 RMSE 0.264; s2b0 refit-oracle -0.097 (SD 0.125).

restore=False: s2b0 sgd bias -0.039 RMSE 0.078; s2b0 refit bias -0.024 RMSE 0.272; s2b0 oracle bias -0.028 RMSE 0.264; s2b0 refit-oracle +0.004 (SD 0.121).


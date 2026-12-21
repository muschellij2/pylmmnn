# Validation of the variance refit, restore_best_weights and GLMM families

400 fits, 0 failed. Truth: the generating variance. Oracle: full-data ML/Laplace refit with the true f as offset (equals lmer/glmer; glmmTMB::nbinom2 for negbin). SGD: the minibatch estimate. Refit: the package estimate. Mean (SD) over replicates.

## probit1: binomial_probit, qs=(100,), s2b=(0.5,)

| restore | n | epochs | best<last | s2b0 SGD | s2b0 refit | s2b0 oracle | RE cor | f MSE (test X) | test loss RE | test loss no RE |
|---|---|---|---|---|---|---|---|---|---|---|
| True | 100 | 24.1 | 100% | 0.910 (0.062) | 0.511 (0.130) | 0.503 (0.103) | 0.828 (0.034) | 0.202 (0.064) | 0.603 (0.040) | 0.681 (0.035) |


restore=True: s2b0 sgd bias +0.410 RMSE 0.414; s2b0 refit bias +0.011 RMSE 0.131; s2b0 oracle bias +0.003 RMSE 0.103; s2b0 refit-oracle +0.007 (SD 0.082).

## probit2: binomial_probit, qs=(50, 40), s2b=(0.5, 0.3)

| restore | n | epochs | best<last | s2b0 SGD | s2b0 refit | s2b0 oracle | s2b1 SGD | s2b1 refit | s2b1 oracle | RE cor | f MSE (test X) | test loss RE | test loss no RE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| True | 100 | 25.6 | 100% | 0.897 (0.082) | 0.540 (0.137) | 0.490 (0.110) | 0.838 (0.093) | 0.311 (0.090) | 0.300 (0.085) | 0.912 (0.020) | 0.239 (0.111) | 0.553 (0.054) | 0.697 (0.057) |


restore=True: s2b0 sgd bias +0.397 RMSE 0.405; s2b0 refit bias +0.040 RMSE 0.143; s2b0 oracle bias -0.010 RMSE 0.111; s2b0 refit-oracle +0.050 (SD 0.074); s2b1 sgd bias +0.538 RMSE 0.546; s2b1 refit bias +0.011 RMSE 0.091; s2b1 oracle bias -0.000 RMSE 0.085; s2b1 refit-oracle +0.011 (SD 0.032).

## nb1: negbin, qs=(100,), s2b=(0.3,)

| restore | n | epochs | best<last | s2b0 SGD | s2b0 refit | s2b0 oracle | theta SGD | theta refit | theta oracle | RE cor | f MSE (test X) | test loss RE | test loss no RE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| True | 100 | 37.7 | 100% | 0.752 (0.135) | 0.307 (0.058) | 0.301 (0.055) | 1.285 (0.177) | 3.220 (1.717) | 2.027 (0.196) | 0.838 (0.030) | 0.153 (0.076) | 2.687 (0.316) | 3.256 (0.449) |


restore=True: s2b0 sgd bias +0.452 RMSE 0.472; s2b0 refit bias +0.007 RMSE 0.058; s2b0 oracle bias +0.001 RMSE 0.055; s2b0 refit-oracle +0.006 (SD 0.024); theta sgd median 1.27 (truth 2.0), bias -0.715; theta refit median 2.87 (truth 2.0), bias +1.220; theta oracle median 2.02 (truth 2.0), bias +0.027.

## nb2: negbin, qs=(50, 40), s2b=(0.3, 0.2)

| restore | n | epochs | best<last | s2b0 SGD | s2b0 refit | s2b0 oracle | s2b1 SGD | s2b1 refit | s2b1 oracle | theta SGD | theta refit | theta oracle | RE cor | f MSE (test X) | test loss RE | test loss no RE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| True | 100 | 44.6 | 100% | 0.559 (0.130) | 0.293 (0.065) | 0.295 (0.065) | 0.498 (0.146) | 0.169 (0.050) | 0.197 (0.054) | 1.568 (0.189) | 3.037 (0.623) | 2.022 (0.157) | 0.923 (0.017) | 0.195 (0.078) | 2.817 (0.410) | 4.037 (0.810) |


restore=True: s2b0 sgd bias +0.259 RMSE 0.290; s2b0 refit bias -0.007 RMSE 0.065; s2b0 oracle bias -0.005 RMSE 0.065; s2b0 refit-oracle -0.002 (SD 0.016); s2b1 sgd bias +0.298 RMSE 0.332; s2b1 refit bias -0.031 RMSE 0.058; s2b1 oracle bias -0.003 RMSE 0.054; s2b1 refit-oracle -0.028 (SD 0.018); theta sgd median 1.59 (truth 2.0), bias -0.432; theta refit median 2.99 (truth 2.0), bias +1.037; theta oracle median 2.02 (truth 2.0), bias +0.022.


# LMMNN

## Integrating Random Effects in Deep Neural Networks

This is the working directory for our [JMLR 2023](https://jmlr.org/papers/v24/22-0501.html) and [NeurIPS 2021](https://papers.nips.cc/paper/2021/hash/d35b05a832e2bb91f110d54e34e2da79-Abstract.html) papaers.

For full implementation details see the papers and supplemental material.

## Installation

```
pip install git+https://github.com/gsimchoni/lmmnn
pip install "lmmnn[baselines,sim] @ git+https://github.com/gsimchoni/lmmnn"   # + competitor methods and simulate.py
```

## Usage

```python
from lmmnn import LMMNN

# random intercepts (one or more crossed grouping variables)
m = LMMNN(mode="intercepts", hidden_units=(100, 50, 25, 12), dropout=0.25, epochs=100)
m.fit(X_train, y_train, groups=df_train[["school", "teacher"]])
m.variance_components_          # {'residual': ..., 'school': ..., 'teacher': ...}
m.random_effects_               # BLUPs, one pandas Series per grouping variable
y_hat = m.predict(X_test, groups=df_test[["school", "teacher"]])   # unseen levels get b = 0
y_hat, sd = m.predict(X_test, groups=df_test[["school", "teacher"]], return_std=True)  # sd of Z b
m.random_effects_var_           # posterior variances of the BLUPs (lme4's condVar)

# longitudinal: random intercept + random slope on time, with their correlation
LMMNN(mode="slopes", slope_degree=1, estimate_cors=["01"]).fit(X, y, groups=subject, time=t)

# spatial Gaussian-process random effect; predict() kriges to new coordinates
LMMNN(mode="spatial").fit(X, y, coords=lonlat)

# binary outcome, logistic random intercepts; predict() returns P(y = 1)
LMMNN(mode="glmm").fit(X, y01, groups=cluster)
LMMNN(mode="glmm").fit(X, y01, groups=df[["school", "teacher"]])   # crossed: Laplace approximation
# for unseen levels predict() averages over their random effects (the population mean);
# new_groups="zero" gives g^-1(f) with b = 0 instead, as lme4's predict(allow.new.levels = TRUE)
```

The GLMM loss is the Laplace approximation (the quantity `lme4::glmer(nAGQ = 1)` maximises; tested against
glmer), with one or several crossed grouping variables, and the random effects are conditional modes (what
`lme4::ranef` returns). The paper's fixed 5-point Gauss-Hermite rule for one grouping variable, which the
original `reg_nn_*` functions still use, is not adaptive: once a cluster has more than a few dozen rows the
posterior of its random effect is narrower than the grid, and the predicted effects snap to grid points.

Because the loss is evaluated per minibatch, the variance estimates learnt during training are noisy and
biased, in a direction that depends on the data and the batching (summed batch losses are not the full-data
likelihood when a group spans batches or factors are crossed). So by default
(`refit_variances=True`) the variances are re-estimated after training on the full training data with f(X) held
fixed, by maximising the Laplace likelihood (what glmer does with f(X) as an offset), and the random effects are
then predicted with them. In a simulation with true variances 0.76 and 2.15 (glmer with the true f: 0.83, 2.09),
the minibatch estimates (trained to convergence) were 0.64 and 1.22 and the refit gave 0.83 and 2.08; test AUC
was 0.82 either way, versus 0.66 when only one random effect was modelled. That is one simulation. In 100 replicated
simulations per scenario (nonlinear f, `simulations/pr_validation`), the minibatch random-intercept variances were
biased *upward* for Gaussian (+0.15 to +0.28) and Poisson (+0.17 to +0.52) responses and slightly downward for
binomial (-0.03 to -0.04). The refit was within 0.04 on average of the refit with the true f (equivalent to
lmer/glmer) in every scenario when the final network was kept; restoring a network from a very early epoch
made it worse while the validation rows were whole held-out groups.

The same refit is the default for Gaussian random intercepts: after training, the residual and random-intercept
variances are re-estimated by maximum likelihood on the full training data with f(X) held fixed
(`lme4::lmer(REML = FALSE)` with f(X) as an offset). The variances learnt by SGD lag the network, so when early
stopping ends training they have usually not converged: in one simulated example the SGD estimate of a random
intercept variance of 0.25 was still 0.54 at the best validation epoch, while the full-data estimate given that
epoch's f was 0.24. Early stopping now restores the best epoch's weights (`restore_best_weights=True`) instead of
keeping a network that has overfit for `patience` more epochs. The SGD estimates are kept in
`sigma2_e_minibatch_` and `sigma2_b_minibatch_`, their trajectory per epoch in `variance_history_`, and their
relative distance from the refit in `variance_gap_`; with `refit_variances=False` a warning is raised when that
distance exceeds `variance_tol` (20%).

**Slopes and spatial modes have no full-data refit yet**: their variances, correlations (`rho_`) and kernel
parameters are the minibatch (SGD) estimates, with the biases above, and `sigma2_b_minibatch_` equals
`sigma2_b_`. Both models are Gaussian with f(X) fixed, so the same exact refit is possible (random slopes:
block-diagonal Woodbury per group; spatial: the dense location kernel, feasible up to a few thousand locations).

`LMMNN` wraps the `NLL` Keras layer (`from lmmnn import NLL`), which can also be used directly in custom
architectures. The research functions used for the papers (`lmmnn.nn.reg_nn_lmm`, also covering the
`survival`, `spatial_embedded` and `spatial_and_categoricals` modes and non-linear g(Z), plus the competitor
methods) are unchanged.

## Reproducing the papers

For running the simulations use the `simulate.py` file, like so:

```
python simulate.py --conf conf_files/conf_random_intercepts.yaml --out res.csv
```

The `--conf` attribute accepts a yaml file such as `conf_random_intercepts.yaml` which you can change.

To run various real data experiments see the jupyter notebooks in the notebooks folder. We cannot unfortunately attach the actual datasets, see papers for details.

For using LMMNN with your own data use the `NLL` loss layer as shown in notebooks and simulation.

## Requirements and tests

Tested with TensorFlow 2.15 (Keras 2) through current TensorFlow releases (Keras 3), NumPy 1.x and 2.x, pandas 1.x and 2.x.
Core dependencies: `tensorflow`, `numpy`, `scipy`, `pandas`, `scikit-learn`; extras `[sim]` (`pyyaml`) for `simulate.py`,
`[baselines]` (`torch`, `gpytorch`, `lifelines`) for the DKL/SVDKL baselines and the survival C-index, `[test]` (`pytest`).

```
pytest                              # unit tests, incl. equivalence with the original NLL layer
python tools/smoke_configs.py       # every conf_files/*.yaml and method at a small scale
```

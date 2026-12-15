# LMMNN

## Integrating Random Effects in Deep Neural Networks

This is the working directory for our [JMLR 2023](https://jmlr.org/papers/v24/22-0501.html) and [NeurIPS 2021](https://papers.nips.cc/paper/2021/hash/d35b05a832e2bb91f110d54e34e2da79-Abstract.html) papaers.

For full implementation details see the papers and supplemental material.

## Installation

```
pip install git+https://github.com/muschellij2/lmmnn
# extras: [baselines] (torch, gpytorch, lifelines) for the competitor methods, [sim] for simulate.py, [test]
```

Requires TensorFlow >= 2.16 (Keras 3).

## Usage

```python
from lmmnn import LMMNN

# random intercepts (one or more crossed grouping variables)
m = LMMNN(mode="intercepts", hidden_units=(100, 50, 25, 12), dropout=0.25, epochs=100)
m.fit(X_train, y_train, groups=df_train[["school", "teacher"]])
m.variance_components_          # {'residual': ..., 'school': ..., 'teacher': ...}
m.random_effects_               # BLUPs, one pandas Series per grouping variable
y_hat = m.predict(X_test, groups=df_test[["school", "teacher"]])   # unseen levels get b = 0

# longitudinal: random intercept + random slope on time, with their correlation
LMMNN(mode="slopes", slope_degree=1, estimate_cors=["01"]).fit(X, y, groups=subject, time=t)

# spatial Gaussian-process random effect; predict() kriges to new coordinates
LMMNN(mode="spatial").fit(X, y, coords=lonlat)

# binary outcome, logistic random intercept; predict() returns P(y = 1)
LMMNN(mode="glmm").fit(X, y01, groups=cluster)
```

The `NLL` Keras layer (`from lmmnn import NLL`) is also exported for building custom architectures,
and the research code below (`reg_nn_lmm`, other modes such as `survival` and `spatial_embedded`,
and the competitor methods) is still available in `lmmnn.nn`.

Run the tests with `pytest`.

## Reproducing the papers

For running the simulations use the `simulate.py` file, like so:

```
python simulate.py --conf conf_files/conf_random_intercepts.yaml --out res.csv
```

The `--conf` attribute accepts a yaml file such as `conf_random_intercepts.yaml` which you can change.

To run various real data experiments see the jupyter notebooks in the notebooks folder. We cannot unfortunately attach the actual datasets, see papers for details.

For using LMMNN with your own data use the `NLL` loss layer as shown in notebooks and simulation.

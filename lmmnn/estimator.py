"""Scikit-learn style interface to LMMNN (Simchoni & Rosset, JMLR 2023)."""
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.base import BaseEstimator
from tensorflow import keras
from tensorflow.keras import Model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Input

import warnings

from lmmnn.calc_b_hat import (GLMM_FAMILIES, calc_b_hat, glmm_conditional_modes, glmm_marginal_mean,
                              glmm_posterior_var, glmm_refit_variances, lmm_posterior_var,
                              lmm_refit_variances)
from lmmnn.inference import (LOGISTIC_VARIANCE, PROBIT_VARIANCE, glmm_variance_cov, icc_table,
                              lmm_variance_cov, variance_table)
from lmmnn.layers import NLL
from lmmnn.nn import _as_input, add_layers_functional
from lmmnn.utils import get_dummies

MODES = ('intercepts', 'slopes', 'spatial', 'glmm')


class LMMNNWarning(RuntimeWarning):
    """Warnings about an LMMNN fit: an SGD variance at its lower bound, a solver
    that did not converge, or SGD variances far from the full-data refit.

    A subclass of ``RuntimeWarning``, so existing ``RuntimeWarning`` filters still
    apply; filter on this class to separate these from other libraries' warnings
    (their ``filename`` points at the caller, not at lmmnn)."""


def _as_2d_frame(a, prefix):
    if isinstance(a, pd.Series):
        return a.to_frame(name=a.name if a.name is not None else prefix + '0')
    if isinstance(a, pd.DataFrame):
        return a
    a = np.asarray(a)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return pd.DataFrame(a, columns=[prefix + str(k) for k in range(a.shape[1])])


class _VarianceHistory(keras.callbacks.Callback):
    """Record the NLL layer's variance components at the end of every epoch."""

    def on_train_begin(self, logs=None):
        self.rows = []

    def on_epoch_end(self, epoch, logs=None):
        sig2e, sig2bs, rhos, _ = self.model.get_layer('nll').get_vars()
        row = {'epoch': epoch + 1}
        if sig2e is not None:
            row['sigma2_e'] = float(sig2e)
        for k, v in enumerate(np.atleast_1d(np.asarray(sig2bs, dtype=np.float64))):
            row['sigma2_b%d' % k] = float(v)
        for k, v in enumerate(np.atleast_1d(np.asarray(rhos, dtype=np.float64)) if rhos is not None else []):
            row['rho%d' % k] = float(v)
        layer = self.model.get_layer('nll')
        if getattr(layer, 'theta', None) is not None:
            row['theta'] = float(layer.theta.numpy())
        self.rows.append(row)

    def frame(self):
        return pd.DataFrame(self.rows).set_index('epoch') if self.rows else pd.DataFrame()


class LMMNN(BaseEstimator):
    """Deep neural network with random effects, trained by minimising the
    mixed-model negative log-likelihood (LMMNN).

    The response is modelled as ``y = f(X) + Z b + e`` where ``f`` is a dense
    network, ``b ~ N(0, D)`` are random effects and ``e ~ N(0, sigma2_e I)``.
    ``f``'s weights and the variance components are fit jointly with SGD on the
    minibatch NLL; after training the random effects are predicted by their
    BLUP, ``b_hat = D Z' V^-1 (y - f(X))``. In 'glmm' mode ``predict`` returns,
    by default, the population mean for rows with levels unseen in training
    (integrating over their random effects); see ``predict(new_groups=...)``.

    Parameters
    ----------
    mode : {'intercepts', 'slopes', 'spatial', 'glmm'}
        * ``'intercepts'``: one or more crossed random intercepts (``groups``).
        * ``'slopes'``: longitudinal data; a random intercept per group plus random
          coefficients on ``time, time**2, ..., time**slope_degree``.
        * ``'spatial'``: Gaussian-process random effect over 2-D ``coords`` with
          kernel ``sigma2_b0 * exp(-d**2 / (2 * sigma2_b1))``.
        * ``'glmm'``: generalized linear mixed model with one or more (crossed)
          random intercepts; see ``family``. The loss is the Laplace
          approximation (as in ``lme4::glmer``) and the random effects are
          conditional modes (as ``lme4::ranef`` returns). The paper's fixed
          5-point Gauss-Hermite rule, still used by the original ``reg_nn_*``
          functions for one random intercept, snaps the random effects to its
          grid once clusters have more than a few dozen rows.
    family : {'binomial', 'binomial_probit', 'poisson', 'negbin'}
        ``'glmm'`` mode only: ``'binomial'`` for a 0/1 response (logit link),
        ``'binomial_probit'`` for a 0/1 response with the probit link,
        ``'poisson'`` for counts (log link), ``'negbin'`` for overdispersed counts
        (negative binomial NB2, log link, ``Var(y | b) = mu + mu**2 / theta``; the
        dispersion ``theta`` is learnt with the network and re-estimated by the
        refit). Ignored in other modes. For the non-canonical links (probit,
        negbin) the Laplace approximation uses the observed information, as
        glmmTMB does (lme4 uses the expected information, so its Laplace
        likelihood differs slightly).
    hidden_units : sequence of int
        Sizes of the hidden layers of ``f``.
    dropout : float or sequence of float or None
        Dropout after each hidden layer (a float is used for every layer).
    activation : str
    slope_degree : int
        ``'slopes'`` mode only: highest power of time with a random coefficient.
    estimate_cors : sequence of str
        ``'slopes'`` mode only: which correlations between random coefficients to
        estimate, e.g. ``['01']`` for intercept-slope. Others are fixed at 0.
    batch_size, epochs, patience, learning_rate, validation_split
        Training settings. Training data are sorted by group so each minibatch
        holds whole clusters (as in the paper). ``patience=None`` disables early
        stopping.
    validation_strategy : {'within_groups', 'whole_groups'}
        How the fraction ``validation_split`` of rows is held out for early
        stopping (levels of the first grouping factor; locations in 'spatial'
        mode). ``'within_groups'`` (default): rows drawn at random within
        groups, keeping at least one training row per group, so the network is
        judged on groups it has seen. ``'whole_groups'``: whole randomly chosen
        groups are held out, which assesses prediction for new groups; their
        validation loss can bottom out within a few epochs while f is still
        improving, so with ``restore_best_weights`` the restored network may be
        undertrained. In both cases the post-fit variance refit and the random
        effects use all rows, including the validation rows (their residuals
        are out of sample for f). With crossed factors only the first grouping
        factor is protected by 'within_groups': a level of another factor can
        end up with all its rows in validation. If no validation rows remain
        (e.g. every group of the first factor is a singleton) while
        ``validation_split > 0``, an ``LMMNNWarning`` is raised and early
        stopping monitors the training loss.
    restore_best_weights : bool
        With early stopping, return the weights (network and variance
        components) from the epoch with the best monitored loss rather than
        from the last epoch, which is ``patience`` epochs past it. Without this
        the network has overfit for ``patience`` more epochs, which pulls the
        in-sample residual variance down.
    max_n_blup : int
        In ``'spatial'`` mode, the BLUP uses a random subsample of at most this
        many training rows (it needs a dense n x n solve).
    refit_variances : bool
        ``'intercepts'`` and ``'glmm'`` modes: after training, re-estimate the
        variance components on the full training data with ``f(X)`` held fixed,
        then predict the random effects with them. In ``'intercepts'`` mode this
        maximises the exact Gaussian likelihood (``lme4::lmer(REML = FALSE)``
        with ``f(X)`` as an offset); in ``'glmm'`` mode the Laplace likelihood
        (``lme4::glmer``). The variances learnt by SGD lag the network: when
        early stopping ends training they have usually not converged, and the
        minibatch loss biases them, upward or downward depending on the data
        and batching. The SGD estimates are kept in ``sigma2_e_minibatch_`` /
        ``sigma2_b_minibatch_`` and their relative distance from the refit in
        ``variance_gap_``. **In 'slopes' and 'spatial' modes there is no refit
        yet:** ``sigma2_e_``, ``sigma2_b_``, ``rho_`` and ``spatial_params_``
        are the minibatch (SGD) estimates, and this argument has no effect.
    variance_tol : float
        With ``refit_variances=False``, warn when a variance learnt by SGD differs
        from the full-data estimate by more than this relative amount.
    random_state : int or None
        Seed for Keras / NumPy / TensorFlow.
    verbose : int
        Passed to Keras ``fit``.

    Attributes
    ----------
    sigma2_e_ : float or None (None for 'glmm')
    sigma2_b_ : dict mapping a random-effect name to its variance
    sigma2_e_minibatch_, sigma2_b_minibatch_ : the variances as learnt by SGD
        (equal to ``sigma2_e_`` / ``sigma2_b_`` unless ``refit_variances`` applied)
    theta_, theta_minibatch_ : float or None
        ``family='negbin'``: the dispersion theta (refit, and as learnt by SGD);
        None for other families and modes
    variance_gap_ : dict, relative difference ``|SGD - refit| / refit`` per
        variance component (modes with a refit; empty otherwise)
    variance_history_ : DataFrame of the SGD variance components at the end of
        each epoch (to see whether they had levelled off)
    best_epoch_ : epoch whose weights were kept (``n_epochs_`` if not restored)
    variance_cov_ : DataFrame or None
        Covariance of the log-variances from the observed information of the
        full-data refit, with f(X) treated as known ('intercepts' and 'glmm' with
        ``refit_variances=True``; None otherwise). ``variance_summary()`` turns it
        into standard errors and Wald intervals for the variances and ICCs.
    converged_ : dict
        Solver status after fitting: ``'random_effects'`` (always present:
        conditional modes converged; or the BLUP was exact, whether closed
        form, a dense solve, or conjugate gradients with a direct solve if they
        failed), ``'refit'`` ('intercepts' and 'glmm': the full-data variance
        refit reported success) and ``'laplace_loss'`` ('glmm': the minibatch
        Laplace modes had converged at the fitted parameters).
        ``solver_info_`` holds the details, including
        ``'random_effects_method'``. A warning (``LMMNNWarning``) is raised for
        any failure.
    laplace_max_step_ : float ('glmm' mode)
        Largest change in the Laplace mode over the last Newton step of the
        minibatch loss, re-evaluated at the fitted f and variances on the
        training (non-validation) rows in the same batches training used; a
        warning is raised above 1e-6.
    validation_index_ : row indices (into the ``X`` passed to ``fit``) of the
        validation rows; empty when ``validation_split`` is 0
    rho_ : dict of estimated correlations ('slopes' mode)
    spatial_params_ : dict with 'sigma2' and 'lengthscale2' ('spatial' mode)
    random_effects_ : predicted random effects (Series / DataFrame per mode)
    random_effects_var_ : posterior variances of the random effects, same layout
        as ``random_effects_`` ('intercepts' and 'glmm' modes; None otherwise).
        Gaussian: diag((Z'Z / sigma2_e + D^-1)^-1); 'glmm': the Laplace
        approximation diag((Z'WZ + D^-1)^-1) at the conditional modes (lme4's
        ``condVar``). They condition on the estimated variances and f(X). With
        crossed factors this takes a dense inverse over the levels of all factors
        but the largest; above 4000 such levels it falls back to sparse LU
        solves, one per level, which is slow. ``predict(return_std=True)`` and
        ``predict_random_effects(return_var=True)`` turn them into per-row
        variances; ``predict(new_groups=...)`` sets how 'glmm' predicts unseen
        levels.
    model_ : the Keras training model (includes the NLL layer)
    fixed_model_ : the Keras model for ``f(X)`` alone
    history_ : Keras History
    """

    def __init__(self, mode='intercepts', family='binomial', hidden_units=(100, 50, 25, 12), dropout=None,
                 activation='relu', slope_degree=1, estimate_cors=(), batch_size=100,
                 epochs=100, patience=10, learning_rate=0.001, validation_split=0.1,
                 validation_strategy='within_groups',
                 restore_best_weights=True, max_n_blup=10000, refit_variances=True,
                 variance_tol=0.2, random_state=None, verbose=0):
        self.mode = mode
        self.family = family
        self.hidden_units = hidden_units
        self.dropout = dropout
        self.activation = activation
        self.slope_degree = slope_degree
        self.estimate_cors = estimate_cors
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.learning_rate = learning_rate
        self.validation_split = validation_split
        self.validation_strategy = validation_strategy
        self.restore_best_weights = restore_best_weights
        self.max_n_blup = max_n_blup
        self.refit_variances = refit_variances
        self.variance_tol = variance_tol
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------ inputs
    def _check_X(self, X):
        if isinstance(X, (pd.DataFrame, pd.Series)):
            X = X.to_numpy()
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X

    def _encode_groups(self, groups, n, fit):
        if groups is None:
            raise ValueError("mode=%r requires `groups`" % self.mode)
        G = _as_2d_frame(groups, 'group')
        if G.shape[0] != n:
            raise ValueError("`groups` has %d rows, X has %d" % (G.shape[0], n))
        if fit:
            if self.mode == 'slopes' and G.shape[1] != 1:
                raise ValueError("mode=%r supports a single grouping variable" % self.mode)
            self.group_names_ = [str(c) for c in G.columns]
            if self.mode == 'glmm' and self.family == 'negbin' and 'theta' in self.group_names_:
                raise ValueError("a grouping factor cannot be named 'theta' with family='negbin' "
                                 "(the name of the dispersion parameter)")
            self.categories_ = [pd.Index(pd.unique(G.iloc[:, k])).sort_values() for k in range(G.shape[1])]
            for name, cats in zip(self.group_names_, self.categories_):
                if len(cats) < 2:
                    raise ValueError("grouping factor %r has %d level; a random effect needs at "
                                     "least 2" % (name, len(cats)))
        elif G.shape[1] != len(self.categories_):
            raise ValueError("`groups` must have %d columns" % len(self.categories_))
        # unseen levels -> -1
        return np.column_stack([self.categories_[k].get_indexer(G.iloc[:, k]) for k in range(G.shape[1])])

    def _check_time(self, time, n):
        if time is None:
            raise ValueError("mode='slopes' requires `time`")
        t = np.asarray(time, dtype=np.float64).reshape(-1)
        if t.shape[0] != n:
            raise ValueError("`time` has %d rows, X has %d" % (t.shape[0], n))
        return t

    def _check_coords(self, coords, n):
        if coords is None:
            raise ValueError("mode='spatial' requires `coords`")
        C = np.asarray(coords, dtype=np.float64)
        if C.ndim != 2 or C.shape[0] != n:
            raise ValueError("`coords` must be an (n_samples, n_dims) array")
        return C

    def _validation_mask(self, group):
        """Boolean mask of validation rows (see ``validation_strategy``)."""
        if self.validation_strategy not in ('within_groups', 'whole_groups'):
            raise ValueError("validation_strategy must be 'within_groups' or 'whole_groups'")
        n = group.shape[0]
        val = np.zeros(n, dtype=bool)
        if not self.validation_split:
            return val
        rng = np.random.default_rng(self.random_state)
        if self.validation_strategy == 'whole_groups':
            levels, counts = np.unique(group, return_counts=True)
            perm = rng.permutation(len(levels))
            # smallest prefix of shuffled groups reaching the fraction; never all groups
            k = int(np.searchsorted(np.cumsum(counts[perm]), n * self.validation_split)) + 1
            k = min(k, len(levels) - 1)
            return np.isin(group, levels[perm[:k]])
        val[rng.permutation(n)[:int(round(n * self.validation_split))]] = True
        # give back one row to any group left without training rows
        _, first = np.unique(group, return_index=True)
        n_train = np.bincount(np.unique(group, return_inverse=True)[1], weights=~val)
        val[first[n_train == 0]] = False
        return val

    def _check_laplace_convergence(self, layer, f, y, codes, sig2bs, tol=1e-6):
        """Re-evaluate the minibatch Laplace loss at the trained f and variances and
        record the largest last Newton step over batches (``laplace_max_step_``).
        Warns if a batch's mode had not converged within the loss's Newton steps."""
        from lmmnn.layers import glmm_laplace_nll
        steps = []
        bs = max(int(self.batch_size), 1)
        for s0 in range(0, len(y), bs):
            sl = slice(s0, s0 + bs)
            _, step = glmm_laplace_nll(y[sl], f[sl], [codes[sl, k] for k in range(codes.shape[1])],
                                       np.asarray(sig2bs, np.float64), n_iter=layer.laplace_iters,
                                       family=self.family, return_step=True, disp=self.theta_minibatch_)
            steps.append(float(step))
        self.laplace_max_step_ = max(steps) if steps else 0.0
        if self.laplace_max_step_ > tol:
            warnings.warn(
                "The Laplace mode of the training loss had not converged within %d Newton steps "
                "for some minibatches at the fitted parameters (largest last step %.3g). The "
                "variance refit and random effects use separate, checked full-data solvers."
                % (layer.laplace_iters, self.laplace_max_step_), LMMNNWarning, stacklevel=3)

    def _dropout_list(self):
        if self.dropout is None:
            return None
        if np.isscalar(self.dropout):
            return [float(self.dropout)] * len(self.hidden_units)
        return list(self.dropout)

    # --------------------------------------------------------------------- fit
    def fit(self, X, y, groups=None, time=None, coords=None):
        """Fit f and the variance components, then predict the random effects.

        X : (n, p) fixed-effect features. y : (n,) response (0/1 for 'glmm').
        groups : (n,) or (n, k) cluster labels ('intercepts', 'slopes', 'glmm').
        time : (n,) measurement times ('slopes'). coords : (n, 2) locations ('spatial').
        """
        if self.mode not in MODES:
            raise ValueError("mode must be one of %s" % (MODES,))
        if self.random_state is not None:
            keras.utils.set_random_seed(self.random_state)
        X = self._check_X(X)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        n = X.shape[0]
        if y.shape[0] != n:
            raise ValueError("X and y have different numbers of rows")
        if self.mode == 'glmm':
            if self.family not in GLMM_FAMILIES:
                raise ValueError("family must be one of %s" % (tuple(GLMM_FAMILIES),))
            if self.family in ('binomial', 'binomial_probit') and not np.isin(y, [0, 1]).all():
                raise ValueError("mode='glmm' with family=%r needs a 0/1 response" % self.family)
            if self.family in ('poisson', 'negbin') and (np.any(y < 0) or np.any(y != np.round(y))):
                raise ValueError("family=%r needs non-negative integer counts" % self.family)
        est_cors = list(self.estimate_cors) if self.mode == 'slopes' else []

        dist_matrix = None
        if self.mode == 'spatial':
            C = self._check_coords(coords, n)
            self.locations_, loc_idx = np.unique(C, axis=0, return_inverse=True)
            codes = loc_idx.reshape(-1, 1)
            dist_matrix = squareform(pdist(self.locations_)) ** 2
            n_sig2bs = 2
        else:
            codes = self._encode_groups(groups, n, fit=True)
            n_sig2bs = self.slope_degree + 1 if self.mode == 'slopes' else codes.shape[1]
        t = self._check_time(time, n) if self.mode == 'slopes' else None
        qs = [len(c) for c in self.categories_] if self.mode != 'spatial' else [len(self.locations_)]

        # sort so that clusters are contiguous within minibatches
        keys = [codes[:, k] for k in range(codes.shape[1])]
        if t is not None:
            keys.append(t)
        order = np.lexsort(keys[::-1])
        X, y, codes = X[order], y[order], codes[order]
        if t is not None:
            t = t[order]
        val = self._validation_mask(codes[:, 0])
        if self.validation_split and not val.any():
            warnings.warn(
                "validation_split=%g left no validation rows (validation_strategy=%r; e.g. every "
                "group of the first grouping factor is a singleton, or there is only one group), "
                "so early stopping uses the training loss." % (self.validation_split,
                                                              self.validation_strategy), LMMNNWarning, stacklevel=2)

        # network
        p = X.shape[1]
        X_input = Input(shape=(p,), name='X')
        y_input = Input(shape=(1,), name='y')
        Z_inputs = [Input(shape=(1,), dtype='int64', name='z%d' % k) for k in range(codes.shape[1])]
        if t is not None:
            Z_inputs.append(Input(shape=(1,), name='t'))
        hidden = add_layers_functional(X_input, list(self.hidden_units), self._dropout_list(), self.activation, p)
        f_out = Dense(1, name='f')(hidden)
        nll = NLL(self.mode, 1.0, np.ones(n_sig2bs, dtype=np.float32),
                  np.zeros(len(est_cors), dtype=np.float32), [], est_cors, False, dist_matrix,
                  family=self.family if self.mode == 'glmm' else 'binomial',
                  glmm_method='laplace', name='nll')(y_input, f_out, Z_inputs)
        model = Model(inputs=[X_input, y_input] + Z_inputs, outputs=nll)
        model.compile(optimizer=keras.optimizers.Adam(self.learning_rate), jit_compile=False)
        self.fixed_model_ = Model(inputs=X_input, outputs=f_out)
        # warm start (set by bootstrap_variances / test_random_effect on their refits only):
        # begin from a fitted model's weights, variance parameters included
        warm = getattr(self, '_warm_start_weights', None)
        if warm is not None:
            model.set_weights(warm)

        def _inputs(rows):
            out = [_as_input(X[rows]), _as_input(y[rows], np.float32)] + \
                  [_as_input(codes[rows, k], np.int64) for k in range(codes.shape[1])]
            if t is not None:
                out.append(_as_input(t[rows], np.float32))
            return out
        inputs = _inputs(~val)
        validation_data = (_inputs(val),) if val.any() else None
        tracker = _VarianceHistory()
        callbacks = [tracker]
        stopper = None
        if self.patience is not None:
            monitor = 'val_loss' if validation_data is not None else 'loss'
            stopper = EarlyStopping(monitor=monitor, patience=self.patience,
                                    restore_best_weights=self.restore_best_weights)
            callbacks.append(stopper)
        self.history_ = model.fit(inputs, None, batch_size=self.batch_size, epochs=self.epochs,
                                  validation_data=validation_data, callbacks=callbacks,
                                  shuffle=False, verbose=self.verbose)
        self.model_ = model
        self.n_epochs_ = len(self.history_.history['loss'])
        self.variance_history_ = tracker.frame()
        self.best_epoch_ = self.n_epochs_
        if stopper is not None and self.restore_best_weights:
            key = 'val_loss' if validation_data is not None else 'loss'
            self.best_epoch_ = int(np.nanargmin(self.history_.history[key])) + 1
            if self.best_epoch_ < self.n_epochs_:
                # Keras restores only when it stopped early; do it ourselves otherwise
                if getattr(stopper, 'best_weights', None) is not None and stopper.stopped_epoch == 0:
                    model.set_weights(stopper.best_weights)
        self.validation_index_ = np.sort(order[val])

        # variance components
        sig2e, sig2bs, rhos, extra = model.get_layer('nll').get_vars()
        theta = float(extra[0]) if self.mode == 'glmm' and self.family == 'negbin' else None
        self.theta_ = self.theta_minibatch_ = theta
        at_floor = [k for k, v in zip(range(np.size(sig2bs)), np.atleast_1d(sig2bs)) if v <= 1e-10]
        if sig2e is not None and float(sig2e) <= 1e-10:
            at_floor.append('residual')
        if at_floor:
            warnings.warn(
                "Variance(s) %s learnt by SGD fell to 1e-10 or below (the lower bound is 1e-18): "
                "an estimate of zero, reported as such%s." % (at_floor, '; the full-data refit re-estimates them'
                                                 if self.mode in ('intercepts', 'glmm') and self.refit_variances
                                                 else ''), LMMNNWarning, stacklevel=2)
        sig2bs = np.asarray(sig2bs, dtype=np.float64)
        self.sigma2_e_ = None if sig2e is None else float(sig2e)
        self.rho_ = {}
        if self.mode == 'spatial':
            self.sigma2_b_ = {}
            self.spatial_params_ = {'sigma2': float(sig2bs[0]), 'lengthscale2': float(sig2bs[1])}
        elif self.mode == 'slopes':
            g = self.group_names_[0]
            names = [g] + ['%s:time%s' % (g, '' if j == 1 else '^%d' % j) for j in range(1, n_sig2bs)]
            self.sigma2_b_ = dict(zip(names, sig2bs.tolist()))
            self.rho_ = {c: float(r) for c, r in zip(est_cors, np.atleast_1d(rhos))}
        else:
            self.sigma2_b_ = dict(zip(self.group_names_, sig2bs.tolist()))

        # full-data variance refit with f fixed, then the BLUP of the random effects
        f_tr = self._f(X)
        if self.mode == 'glmm':
            # the rows, order and batch boundaries training used
            self._check_laplace_convergence(model.get_layer('nll'), f_tr[~val], y[~val],
                                            codes[~val], sig2bs)
        self.sigma2_e_minibatch_ = self.sigma2_e_
        self.sigma2_b_minibatch_ = dict(self.sigma2_b_)
        self.variance_gap_ = {}
        z_list = [codes[:, k] for k in range(codes.shape[1])]
        refit = None
        info = {}
        if self.mode == 'intercepts':
            s2e_r, s2b_r, _ = lmm_refit_variances(z_list, qs, y, f_tr, sig2e, sig2bs, info=info)
            refit = dict(residual=s2e_r, **dict(zip(self.group_names_, s2b_r.tolist())))
            if self.refit_variances:
                sig2e, sig2bs = s2e_r, s2b_r
                self.sigma2_e_ = float(s2e_r)
        elif self.mode == 'glmm':
            if theta is not None:
                s2b_r, theta_r, _ = glmm_refit_variances(z_list, qs, y, f_tr, sig2bs, family=self.family,
                                                         info=info, theta_init=theta)
            else:
                s2b_r, _ = glmm_refit_variances(z_list, qs, y, f_tr, sig2bs, family=self.family, info=info)
            refit = dict(zip(self.group_names_, s2b_r.tolist()))
            if theta is not None:
                refit['theta'] = theta_r
                if theta_r > 1e5:
                    warnings.warn(
                        "The negative binomial dispersion theta reached %.3g (refit upper bound 1e6): "
                        "no overdispersion is detected beyond the random effects, and the model is "
                        "practically Poisson; family='poisson' gives the same fit." % theta_r,
                        LMMNNWarning, stacklevel=2)
            if self.refit_variances:
                sig2bs = s2b_r
                if theta is not None:
                    theta = self.theta_ = theta_r
        self.variance_cov_ = None
        if refit is not None and self.refit_variances:
            self._variance_information(z_list, qs, y, f_tr, refit)
        if refit is not None:
            sgd = dict(self.sigma2_b_minibatch_)
            if self.sigma2_e_minibatch_ is not None:
                sgd['residual'] = self.sigma2_e_minibatch_
            if self.theta_minibatch_ is not None:
                sgd['theta'] = self.theta_minibatch_
            self.variance_gap_ = {k: abs(sgd[k] - v) / max(v, 1e-8) for k, v in refit.items()}
            if self.refit_variances:
                self.sigma2_b_ = dict(zip(self.group_names_, np.asarray(sig2bs, dtype=np.float64).tolist()))
            else:
                worst = max(self.variance_gap_, key=self.variance_gap_.get)
                if self.variance_gap_[worst] > self.variance_tol:
                    warnings.warn(
                        "The variance components learnt by SGD had not converged when training "
                        "stopped: %r is %.3g, the full-data estimate with f(X) fixed is %.3g "
                        "(relative gap %.0f%%). Use refit_variances=True, or train longer with a "
                        "larger learning rate." % (worst, sgd[worst], refit[worst],
                                                    100 * self.variance_gap_[worst]),
                        LMMNNWarning, stacklevel=2)
        self.random_effects_var_ = None
        if self.mode == 'spatial':
            self._fit_spatial_blup(codes[:, 0], y - f_tr, dist_matrix, sig2bs)
        elif self.mode == 'glmm':
            b_hat = glmm_conditional_modes(z_list, qs, y, f_tr, sig2bs, family=self.family, info=info,
                                           theta=theta)
            self._set_random_effects(np.asarray(b_hat, dtype=np.float64).reshape(-1), qs)
            self._set_posterior_var(lambda: glmm_posterior_var(z_list, qs, y, f_tr, sig2bs, b_hat,
                                                                family=self.family, theta=theta), qs)
        else:
            X_df = pd.DataFrame({'z%d' % k: codes[:, k] for k in range(codes.shape[1])})
            if t is not None:
                X_df['t'] = t
            b_hat = calc_b_hat(X_df, pd.Series(y), f_tr, qs, None, sig2e, sig2bs, [], False, None,
                               None, self.mode, np.atleast_1d(rhos) if est_cors else [], est_cors, None, [],
                               self.max_n_blup, info=info)
            self._set_random_effects(np.asarray(b_hat, dtype=np.float64).reshape(-1), qs)
            if self.mode == 'intercepts':
                self._set_posterior_var(lambda: lmm_posterior_var(z_list, qs, sig2e, sig2bs), qs)
        self._record_convergence(info)
        return self

    def _variance_information(self, z_list, qs, y, f_tr, refit):
        """Observed information of the refit's likelihood: ``variance_cov_``, the
        covariance of the log-variances (f(X) treated as known)."""
        names = list(refit)
        theta = np.array([refit[k] for k in names], dtype=np.float64)
        try:
            if self.mode == 'intercepts':
                cov, ok = lmm_variance_cov(z_list, qs, y - f_tr, theta[0], theta[1:])
            elif 'theta' in refit:  # negbin: (variances..., theta), theta last
                cov, ok = glmm_variance_cov(z_list, qs, y, f_tr, theta[:-1], family=self.family,
                                            theta=theta[-1])
            else:
                cov, ok = glmm_variance_cov(z_list, qs, y, f_tr, theta, family=self.family)
        except Exception as e:  # noqa: BLE001  (inference must not break a fit)
            cov, ok = np.full((len(names), len(names)), np.nan), False
            warnings.warn("Could not compute standard errors for the variance components (%r)." % (e,),
                          LMMNNWarning, stacklevel=3)
        else:
            if not ok:
                warnings.warn("The information matrix of the variance refit is not positive definite; "
                              "standard errors are not available.", LMMNNWarning, stacklevel=3)
        self.variance_cov_ = pd.DataFrame(cov, index=names, columns=names)

    def variance_summary(self, level=0.95):
        """Variance components and ICCs with approximate standard errors and Wald
        intervals, from the observed information of the full-data refit.

        Available after fitting in 'intercepts' and 'glmm' modes with
        ``refit_variances=True``. Intervals are built on the log scale for
        variances and the logit scale for ICCs. **f(X) is treated as known**, as
        in Wald inference for a mixed model with a fixed offset: the intervals do
        not include the uncertainty from training the network, so they are too
        narrow when f is poorly determined (a bootstrap that retrains the network
        accounts for it). A variance estimated as 0 (at its bound) has no
        interval (NaN). The ICC of factor k is ``s2b_k / (sum_j s2b_j + s2e)``;
        for 'binomial' it is on the latent (logit) scale with residual variance
        pi^2 / 3; for 'binomial_probit' on the latent (probit) scale with residual
        variance 1; for 'poisson' and 'negbin' no ICC is reported, because the
        response-scale ICC depends on the mean. For 'negbin' a 'theta' row gives
        the dispersion with its interval (log scale), from the same information
        matrix (the variances and theta are estimated jointly).

        Returns a DataFrame indexed by name ('residual', each grouping factor,
        'theta', 'icc:<factor>') with columns estimate, std_error, lower, upper.
        """
        if getattr(self, 'variance_cov_', None) is None:
            raise ValueError("variance_summary() needs a fitted model in 'intercepts' or 'glmm' mode "
                             "with refit_variances=True")
        names = list(self.variance_cov_.index)
        cov = self.variance_cov_.to_numpy()
        vc = self.variance_components_
        theta = np.array([self.theta_ if k == 'theta' else vc[k] for k in names], dtype=np.float64)
        rows = variance_table(names, theta, cov, level)
        if self.mode == 'intercepts':
            rows += icc_table(self.group_names_, theta, cov, None, level)
        elif self.family == 'binomial':
            rows += icc_table(self.group_names_, theta, cov, LOGISTIC_VARIANCE, level)
        elif self.family == 'binomial_probit':
            rows += icc_table(self.group_names_, theta, cov, PROBIT_VARIANCE, level)
        out = pd.DataFrame(rows, columns=['name', 'estimate', 'std_error', 'lower', 'upper']).set_index('name')
        out.index.name = None
        return out

    def bootstrap_variances(self, X, y, groups, B=200, kind='parametric', level=0.95, random_state=None,
                            warm_start=False, n_jobs=1):
        """Bootstrap intervals for the variance components and ICCs that retrain
        the network, so they include the uncertainty from training f(X) that the
        Wald intervals of ``variance_summary()`` leave out.

        Opt-in and costly: B full fits (network and refit) with this estimator's
        settings. ``variance_summary()`` is unchanged and stays the default.

        X, y, groups : the data the model was fit on (the estimator does not keep
            them). ``groups`` must have the training levels, all of them.
        B : number of bootstrap fits.
        kind : {'parametric', 'cluster'}
            ``'parametric'`` simulates y* = f_hat(X) + Z b* (+ e*) from the fitted
            variances (for 'glmm', y* from the family, with theta for 'negbin'),
            keeping X and the grouping. ``'cluster'`` resamples levels of the
            grouping factor with replacement, with their rows (one grouping
            factor only).
        level : confidence level.
        random_state : seed for the resampling and for each refit's network.
        warm_start : bool
            Start each refit from this fit's weights (variance parameters
            included) instead of a fresh initialisation; early stopping then
            usually ends training after a few epochs. Faster, but a refit that
            starts at the fitted optimum may vary less than one trained from
            scratch, so its intervals may be narrower: not yet checked by
            simulation for intervals. For ``test_random_effect()`` it is known
            to hurt (see there). Default False (train from scratch).
        n_jobs : int
            Worker processes for the refits (-1: all cores). Each refit's seeds
            depend only on its index, so the result does not depend on n_jobs.
            Workers are started with 'spawn' and use one TensorFlow thread each.

        Available after fitting in 'intercepts' and 'glmm' modes with
        ``refit_variances=True``, as ``variance_summary()``.

        Returns a DataFrame indexed as ``variance_summary()``, with the estimate,
        the recommended interval (``lower``/``upper``, see below), the bootstrap
        bias-corrected estimate, ``n_boot`` (draws used) and three intervals, all formed on the log scale (variances, theta) or logit scale
        (ICCs) and mapped back: basic (``basic_lower``/``basic_upper``),
        bias-corrected normal (``normal_*``) and percentile (``percentile_*``). Draws
        at a variance's bound (0) are dropped from these, so ``n_boot`` can be below
        B; a row with fewer than 5 usable draws has no intervals. ``n_at_bound``
        counts the draws at the bound; ``boundary`` flags an estimate of 0 or more
        than (1 - level)/2 of the draws at the bound, and ``normal_fb_*`` is the
        normal interval with a boundary fallback: on the boundary, the percentile
        interval of all draws, zeros included, on the natural scale (lower limit
        possibly 0); otherwise the normal interval. ``lower``/``upper`` repeat
        ``normal_fb_*``, the recommended interval: in simulation it had the best
        worst-case coverage of the four for the random-effect variances and ICCs.
        Treat the residual-variance interval with caution when the network may
        overfit (the refits overfit too and the interval can miss badly), and
        expect some undercoverage for count families (about 0.82 for a Poisson
        random-effect variance at level 0.95).

        Sets ``bootstrap_draws_`` (DataFrame, one row per fit, NaN for a failed
        fit) and ``bootstrap_info_`` (kind, B, level, random_state, warm_start,
        n_failed, and n_warned: fits that raised a warning, which are kept).
        Warnings from the refits are not shown; failed refits are dropped with an
        LMMNNWarning.
        """
        from lmmnn.bootstrap import run_bootstrap
        return run_bootstrap(self, X, y, groups, B=B, kind=kind, level=level, random_state=random_state,
                             warm_start=warm_start, n_jobs=n_jobs)

    def test_random_effect(self, X, y, groups, factor=None, B=200, random_state=None, warm_start=False,
                           n_jobs=1):
        """Test H0: the variance of grouping factor ``factor`` is 0, by a parametric
        bootstrap of the likelihood ratio that retrains the network.

        The statistic is T = 2 (NLL_0 - NLL_1): the full-data likelihood (Gaussian;
        Laplace for 'glmm', as ``variance_summary()``) maximised over the variances
        with f_hat(X) as an offset, without (NLL_0) and with (NLL_1) the factor. Its
        null distribution is simulated: y* from the fitted mean with that factor's
        variance 0 and the other variance components (and s2e or theta) re-estimated
        under H0; the whole model, network included, is refit to each y* and T
        recomputed. So the test accounts for the network absorbing group signal or
        noise, which the usual asymptotic reference (a 50:50 mixture of chi2_0 and
        chi2_1, reported as ``p_value_chibar``) ignores: that p-value treats f as
        known.

        X, y, groups : the training data (all training levels). factor : name of the
            grouping factor to test (default: the first). B, random_state,
            warm_start, n_jobs : as in ``bootstrap_variances()``. Keep
            ``warm_start=False`` here: warm-started null refits vary less than the
            fit to the data, and in simulation (Gaussian, 30 groups, level 0.05)
            the warm-started test rejected a true null 10% of the time against 6%
            for refits from scratch.

        Available in 'intercepts' and 'glmm' modes with ``refit_variances=True``.
        Returns a Series: statistic, p_value = (1 + #{T* >= T}) / (n_boot + 1),
        p_value_chibar, n_boot (refits that succeeded), B. Sets
        ``random_effect_test_`` (the null draws, the null fit, n_failed, n_warned).
        """
        from lmmnn.bootstrap import run_re_test
        return run_re_test(self, X, y, groups, factor=factor, B=B, random_state=random_state,
                           warm_start=warm_start, n_jobs=n_jobs)

    def residual_variance_crossfit(self, X, y, groups, K=5, B=30, level=0.95, random_state=None,
                                   n_jobs=1):
        """Residual variance from a cross-fitted network, bias-corrected, with an
        interval: an alternative to the residual-variance row of
        ``bootstrap_variances()``, which can undercover badly.

        The in-sample residual variance is too small when the network fits part of
        the noise; a cross-fitted one (each row's f_hat from a network trained
        without it) is too large, by the variance the out-of-fold network adds.
        This estimates that excess and removes it (Mendez & Lohr 2011):

        1. Split the rows into K folds within each level of the first grouping
           factor; train K networks (this estimator's settings), each without one
           fold, giving out-of-fold f_oof. Refit the variances by full-data
           Gaussian ML with f_oof as offset: ``crossfit`` (s2e_cf) and s2b_cf.
        2. For b = 1..B, simulate y* = f_oof + Z b* + e* from (s2b_cf, s2e_cf),
           cross-fit again with the same folds, and record K_b = mean((f_oof -
           f_oof*)^2) and the cross-fit residual variance s2e*_b.
        3. ``estimate`` = s2e_cf - mean(K_b) (``K_hat``); the interval is
           log-normal, estimate * exp(+/- z * SD(s2e*) / estimate), with
           ``std_error`` = SD(s2e*).

        Cost: K (B + 1) network fits. Gaussian 'intercepts' mode with
        ``refit_variances=True``. In simulation (one grouping factor, K = 5,
        B = 30, 200 datasets per design, level 0.95) the interval covered 0.94
        and 0.95 in two designs with 4 rows per group where the
        ``bootstrap_variances()`` interval for s2e covered 0.75 and 0.76. With a
        misspecified network (the mean outside what it can represent) it covered
        0.80 of the attainable residual variance, below the bootstrap's 0.92: the
        estimate is biased down there. In a plasmode of an accelerometry study
        (2,000 participants, about 6 rows each, smooth mean learned well) it
        covered 0.00 where the bootstrap covered 0.94: K_hat was about twice the
        cross-fit estimate's upward bias, so the estimate fell below the truth in
        every dataset. Check it against ``bootstrap_variances()`` before relying
        on it. Not evaluated with crossed factors or when the network overfits. ``estimate`` can be negative (no interval then).

        X, y, groups : the training data (all training levels). K : folds. B :
        bootstrap replicates. level, random_state, n_jobs : as in
        ``bootstrap_variances()``. Seeds depend only on random_state, not n_jobs.

        Returns a Series: estimate, lower, upper, std_error, crossfit, K_hat,
        n_boot (positive bootstrap s2e* used for the SD), B, K. Sets
        ``crossfit_draws_`` (K_b and s2e*_b per replicate, NaN when a fit failed)
        and ``crossfit_info_`` (folds, f_oof, the cross-fit s2b, n_failed,
        n_warned).
        """
        from lmmnn.bootstrap import run_crossfit
        return run_crossfit(self, X, y, groups, K=K, B=B, level=level, random_state=random_state,
                            n_jobs=n_jobs)

    def _record_convergence(self, info):
        """Collect solver status into ``converged_`` (and ``solver_info_``); warn on failure."""
        self.solver_info_ = dict(info)
        conv = {}
        if hasattr(self, 'laplace_max_step_'):
            conv['laplace_loss'] = bool(self.laplace_max_step_ <= 1e-6)
        if 'refit_success' in info:
            conv['refit'] = info['refit_success']
        if 'modes_converged' in info:
            conv['random_effects'] = info['modes_converged']
        # how the random effects were computed; every mode records their status
        if self.mode == 'glmm':
            method = 'newton'
        elif self.mode == 'spatial':
            method = 'dense_direct'
        elif 'blup_cg_info' in info:
            method = 'conjugate_gradient' + ('+sparse_direct' if info.get('blup_direct_fallback') else '')
        else:
            method = 'closed_form'
        self.solver_info_['random_effects_method'] = method
        if method != 'newton':
            # closed form, dense solve, or CG (whose failure is followed by an exact
            # sparse solve): the BLUP is exact
            conv['random_effects'] = True
        self.converged_ = conv
        if info.get('refit_success') is False:
            warnings.warn("The full-data variance refit did not report convergence (%s); the "
                          "variance estimates may be inaccurate." % info.get('refit_message'),
                          LMMNNWarning, stacklevel=3)
        if info.get('modes_converged') is False:
            warnings.warn("The conditional modes of the random effects did not converge in %d "
                          "Newton steps." % info.get('modes_iterations', 0), LMMNNWarning, stacklevel=3)
        if info.get('blup_direct_fallback'):
            warnings.warn("Conjugate gradients did not converge for the BLUP (flag %d); used a "
                          "sparse direct solve instead." % info['blup_cg_info'], LMMNNWarning, stacklevel=3)

    def _fit_spatial_blup(self, loc_idx, resid, dist_matrix, sig2bs):
        n = resid.shape[0]
        rng = np.random.default_rng(self.random_state)
        samp = np.sort(rng.choice(n, self.max_n_blup, replace=False)) if n > self.max_n_blup else np.arange(n)
        q = len(self.locations_)
        Z = get_dummies(loc_idx[samp], q)
        D = sig2bs[0] * np.exp(-dist_matrix / (2 * sig2bs[1]))
        V = (Z @ (Z @ D).T).T + np.eye(len(samp)) * self.sigma2_e_
        # u = Z' V^-1 r; b(s) = k(s, locations) u, which equals D u at the training locations
        self._spatial_u = Z.T @ np.linalg.solve(V, resid[samp])
        self.random_effects_ = pd.DataFrame(self.locations_, columns=['coord%d' % k for k in range(self.locations_.shape[1])])
        self.random_effects_['b'] = D @ self._spatial_u

    def _set_random_effects(self, b_hat, qs):
        if self.mode == 'slopes':
            q = qs[0]
            cols = ['intercept'] + ['time' if j == 1 else 'time^%d' % j for j in range(1, self.slope_degree + 1)]
            self.random_effects_ = pd.DataFrame(b_hat.reshape((len(cols), q)).T, index=self.categories_[0], columns=cols)
        else:
            self.random_effects_ = self._per_factor(b_hat, qs)

    def _set_posterior_var(self, compute, qs):
        """Set ``random_effects_var_``; a failure warns and leaves it None."""
        try:
            self.random_effects_var_ = self._per_factor(compute(), qs)
        except Exception as e:  # noqa: BLE001  (posterior variances must not break a fit)
            warnings.warn("Could not compute posterior variances of the random effects (%r)." % (e,),
                          LMMNNWarning, stacklevel=3)

    def _per_factor(self, values, qs):
        """Split a stacked vector [factor 0 (qs[0]), factor 1, ...] into a Series per
        grouping factor (a dict of them with crossed factors, as ``random_effects_``)."""
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        out, start = {}, 0
        for name, cats, q in zip(self.group_names_, self.categories_, qs):
            out[name] = pd.Series(values[start:start + q], index=cats, name=name)
            start += q
        return out[self.group_names_[0]] if len(out) == 1 else out

    # ----------------------------------------------------------------- predict
    def _f(self, X):
        return self.fixed_model_.predict(_as_input(X), batch_size=max(self.batch_size, 1024), verbose=0).reshape(-1)

    def _random_part(self, n, groups=None, time=None, coords=None):
        """Per row: Z b_hat over the seen levels, the summed posterior variance of
        those levels' effects (None if unavailable) and the summed prior variance
        s2b_k of the factors whose level is unseen (0 for 'slopes' / 'spatial')."""
        zeros = np.zeros(n)
        if self.mode == 'spatial':
            C = self._check_coords(coords, n)
            K = self.spatial_params_['sigma2'] * np.exp(-cdist(C, self.locations_, 'sqeuclidean') / (2 * self.spatial_params_['lengthscale2']))
            return K @ self._spatial_u, None, zeros
        codes = self._encode_groups(groups, n, fit=False)
        if self.mode == 'slopes':
            t = self._check_time(time, n)
            B = self.random_effects_.to_numpy()
            seen = codes[:, 0] >= 0
            out = np.zeros(n)
            powers = np.vstack([t ** j for j in range(B.shape[1])]).T
            out[seen] = np.sum(B[codes[seen, 0]] * powers[seen], axis=1)
            return out, None, zeros
        def as_dict(a):
            return a if isinstance(a, dict) else {self.group_names_[0]: a}
        effects = as_dict(self.random_effects_)
        post = getattr(self, 'random_effects_var_', None)
        post = None if post is None else as_dict(post)
        zb, post_var, prior_var = np.zeros(n), np.zeros(n), np.zeros(n)
        for k, name in enumerate(self.group_names_):
            seen = codes[:, k] >= 0
            zb[seen] += effects[name].to_numpy()[codes[seen, k]]
            if post is not None:
                post_var[seen] += post[name].to_numpy()[codes[seen, k]]
            prior_var[~seen] += self.sigma2_b_[name]
        return zb, (post_var if post is not None else None), prior_var

    def _n_rows(self, X, groups, coords):
        if X is not None:
            return self._check_X(X).shape[0]
        if self.mode == 'spatial':
            return np.asarray(coords).shape[0]
        return _as_2d_frame(groups, 'group').shape[0]

    def _check_var_available(self, what):
        if self.mode not in ('intercepts', 'glmm') or getattr(self, 'random_effects_var_', None) is None:
            raise NotImplementedError("%s needs the posterior variances of the random effects, available "
                                      "in 'intercepts' and 'glmm' modes only (mode=%r)" % (what, self.mode))

    def predict_random_effects(self, X=None, groups=None, time=None, coords=None, return_var=False):
        """Z b_hat for new rows (on the linear-predictor scale); levels not seen in
        training get b = 0.

        return_var : bool
            Also return the per-row predictive variance of the random part Z b
            ('intercepts' and 'glmm' modes only; NotImplementedError otherwise):
            the sum over grouping factors of the level's posterior variance from
            ``random_effects_var_``, or of the prior variance ``sigma2_b_[k]`` for
            an unseen level. With crossed factors the posterior covariance between
            the effects of different factors is ignored (as lme4's per-term
            ``condVar``). The variances condition on the estimated variance
            components and on f(X): they omit the uncertainty in both.

        Returns ``zb`` or ``(zb, var)``.
        """
        if return_var:
            self._check_var_available('return_var')
        zb, post_var, prior_var = self._random_part(self._n_rows(X, groups, coords), groups, time, coords)
        if return_var:
            return zb, post_var + prior_var
        return zb

    def predict(self, X, groups=None, time=None, coords=None, include_random_effects=True,
                new_groups='marginal', return_std=False):
        """Predict f(X) + Z b_hat; for 'glmm', on the response scale (the
        probability that y = 1 for 'binomial' / 'binomial_probit', the mean count
        for 'poisson' / 'negbin').

        new_groups : {'marginal', 'zero'}
            'glmm' mode only, for rows with a level not seen in training (its
            random effect is unknown, b_k ~ N(0, sigma2_b_[k])). ``'marginal'``
            (default) returns the mean over the unseen factors' effects, the
            population mean for a new group: ``exp(eta + sum s2b_k / 2)`` for
            'poisson' and 'negbin', E[logistic(eta + u)], u ~ N(0, sum s2b_k), by 30-point
            Gauss-Hermite quadrature for 'binomial', and Phi(eta / sqrt(1 + sum s2b_k))
            for 'binomial_probit'. eta = f(X) plus the effects of
            the row's seen levels, so a row with one crossed level seen and one
            unseen integrates over the unseen factor only. ``'zero'`` sets unseen
            effects to 0 and returns g^-1(eta), the response of a typical (median)
            new group, as ``lme4::predict(allow.new.levels = TRUE)`` does; it is
            smaller than the population mean for 'poisson' and pulled away from
            0.5 relative to it for 'binomial'. Rows whose levels are all seen are
            the same under both. Other modes are linear in b, so both give f(X).
        return_std : bool
            Also return the per-row predictive standard deviation of the random
            part Z b, on the linear-predictor (link) scale; see
            ``predict_random_effects(return_var=True)``. 'intercepts' and 'glmm'
            modes only; needs ``include_random_effects=True``. It excludes the
            residual variance and the uncertainty in f(X) and in the variance
            estimates.

        Returns ``pred`` or ``(pred, std)``.
        """
        if new_groups not in ('marginal', 'zero'):
            raise ValueError("new_groups must be 'marginal' or 'zero'")
        if return_std:
            if not include_random_effects:
                raise ValueError("return_std=True needs include_random_effects=True")
            self._check_var_available('return_std')
        X = self._check_X(X)
        eta = self._f(X)
        std = None
        prior_var = np.zeros(eta.shape[0])
        if include_random_effects:
            zb, post_var, prior_var = self._random_part(X.shape[0], groups, time, coords)
            eta = eta + zb
            if return_std:
                std = np.sqrt(post_var + prior_var)
        if self.mode == 'glmm':
            if new_groups == 'marginal':
                pred = glmm_marginal_mean(eta, prior_var, family=self.family)
            else:
                pred = GLMM_FAMILIES[self.family]['mean'](eta)
        else:
            pred = eta
        return (pred, std) if return_std else pred

    @property
    def variance_components_(self):
        out = {}
        if self.sigma2_e_ is not None:
            out['residual'] = self.sigma2_e_
        out.update(self.sigma2_b_)
        if self.mode == 'spatial':
            out.update({'spatial_sigma2': self.spatial_params_['sigma2'],
                        'spatial_lengthscale2': self.spatial_params_['lengthscale2']})
        out.update({'rho_' + k: v for k, v in self.rho_.items()})
        return out

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Layer


class _Clip(keras.constraints.Constraint):
    """Clip a weight to ``[min_value, max_value]``.

    Keras 3 releases before 3.13 accept only ``Constraint`` instances (not
    plain callables) as weight constraints; 3.12 is the newest Keras that
    supports Python 3.10.
    """

    def __init__(self, min_value, max_value=np.inf):
        self.min_value = min_value
        self.max_value = max_value

    def __call__(self, w):
        return tf.clip_by_value(w, self.min_value, self.max_value)

    def get_config(self):
        return {"min_value": self.min_value, "max_value": self.max_value}


def _corr_cholesky(raw, pairs, n):
    """Rows of the lower Cholesky factor L of a correlation matrix R = L L^T.

    Row r is v / |v| with v_r = 1; for c < r, v_c is the free parameter
    raw[pairs[(c, r)]] if that correlation is estimated, otherwise it is solved
    from sum_{k <= c} v_k L_ck = 0 so that R_cr is exactly 0. Every positive-
    definite correlation matrix with those zeros is reached (v = L_r / L_rr), and
    every raw vector gives one. Works on NumPy arrays and TF tensors.
    """
    sqrt = np.sqrt if isinstance(raw, np.ndarray) else tf.sqrt
    L = []
    for r in range(n):
        v = []
        for c in range(r):
            if (c, r) in pairs:
                v.append(raw[pairs[(c, r)]])
            else:
                v.append(-sum(v[k] * L[c][k] for k in range(c)) / L[c][c] if c else 0.0)
        v.append(1.0)
        norm = sqrt(sum(x * x for x in v))
        L.append([x / norm for x in v])
    return L


def _raw_to_rhos(raw, pairs, n):
    L = _corr_cholesky(raw, pairs, n)
    out = [None] * len(pairs)
    for (c, r), k in pairs.items():
        out[k] = sum(L[r][i] * L[c][i] for i in range(c + 1))
    return np.array(out) if isinstance(raw, np.ndarray) else tf.stack(out)


def _parse_cor_pairs(est_cors, rhos, n):
    """Map est_cors entries such as '01' to ``{(c, r): k}``, checking them."""
    if len(rhos) != len(est_cors):
        raise ValueError("rhos and est_cors must have the same length, got %d and %d"
                         % (len(rhos), len(est_cors)))
    pairs = {}
    for k, pair in enumerate(est_cors):
        pair = str(pair)
        if len(pair) != 2 or not pair.isdigit() or not 0 <= int(pair[0]) < int(pair[1]) < n:
            raise ValueError("est_cors entries must be two digits 'cr' with 0 <= c < r < %d "
                             "(e.g. '01'), got %r" % (n, pair))
        key = (int(pair[0]), int(pair[1]))
        if key in pairs:
            raise ValueError("est_cors entries must be unique, %r is repeated" % pair)
        pairs[key] = k
    return pairs


def _rhos_to_raw(rhos, pairs, n):
    """Inverse of _raw_to_rhos: raw = L_rc / L_rr from the Cholesky factor of R."""
    rhos = np.asarray(rhos, dtype=np.float64).reshape(-1)
    R = np.eye(n)
    for (c, r), k in pairs.items():
        R[c, r] = R[r, c] = rhos[k]
    try:
        L = np.linalg.cholesky(R)
    except np.linalg.LinAlgError:
        raise ValueError("the initial correlations do not form a positive-definite matrix")
    raw = np.zeros(len(pairs))
    for (c, r), k in pairs.items():
        raw[k] = L[r, c] / L[r, r]
    return raw.astype(np.float32)


def _clip_min(min_value):
    return _Clip(min_value)


def _binomial_W(eta):
    p = tf.sigmoid(eta)
    return p * (1 - p)


_LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)
_LOG_NDTR_CUT = -20.0


def _log_ndtr(x):
    """log Phi(x); TensorFlow has no log_ndtr. log(erfc(-x / sqrt 2) / 2) for
    -20 <= x <= 0, log1p(-erfc(x / sqrt 2) / 2) for x > 0, and the asymptotic series
    of Mills' ratio below -20, where erfc loses relative accuracy. Each branch gets
    inputs clipped to its own range so that tf.where has finite gradients."""
    xn = tf.clip_by_value(x, _LOG_NDTR_CUT, 0.0)
    xp = tf.maximum(x, 0.0)
    xa = tf.minimum(x, _LOG_NDTR_CUT)
    neg = tf.math.log(0.5 * tf.math.erfc(-xn / np.sqrt(2.0)))
    pos = tf.math.log1p(-0.5 * tf.math.erfc(xp / np.sqrt(2.0)))
    r = 1.0 / xa ** 2
    series = 1 - r * (1 - 3 * r * (1 - 5 * r * (1 - 7 * r * (1 - 9 * r * (1 - 11 * r)))))
    asym = -0.5 * xa ** 2 - tf.math.log(-xa) - _LOG_SQRT_2PI + tf.math.log(series)
    return tf.where(x < _LOG_NDTR_CUT, asym, tf.where(x > 0, pos, neg))


def _probit_parts(y, eta):
    """s = 2y - 1, lambda = phi(s eta) / Phi(s eta) (inverse Mills ratio), log Phi(s eta)."""
    s = 2 * y - 1
    se = s * eta
    log_cdf = _log_ndtr(se)
    lam = tf.exp(-0.5 * se ** 2 - _LOG_SQRT_2PI - log_cdf)
    return s, se, lam, log_cdf


def _probit_W(y, eta, disp):
    # observed information -d^2 loglik / d eta^2 = lambda (lambda + s eta) > 0 (Phi is log-concave)
    _, se, lam, _ = _probit_parts(y, eta)
    return lam * (lam + se)


def _negbin_loglik(y, eta, theta):
    # NB2 with log link, written with softplus(eta - log theta) = log((theta + mu) / theta)
    log_theta = tf.math.log(theta)
    sp = tf.math.softplus(eta - log_theta)
    return (tf.math.lgamma(y + theta) - tf.math.lgamma(theta) - tf.math.lgamma(y + 1)
            - (theta + y) * sp + y * (eta - log_theta))


def _negbin_grad(y, eta, theta):
    # theta (y - mu) / (theta + mu) with r = mu / (theta + mu) = sigmoid(eta - log theta)
    r = tf.sigmoid(eta - tf.math.log(theta))
    return y - (y + theta) * r


def _negbin_W(y, eta, theta):
    # observed information theta mu (y + theta) / (theta + mu)^2 = (y + theta) r (1 - r),
    # > 0 for every y >= 0
    r = tf.sigmoid(eta - tf.math.log(theta))
    return (y + theta) * r * (1 - r)


# GLMM families: loglik(y, eta, disp) including constants (as lme4 / glmmTMB report
# it), its derivative grad(y, eta, disp) = d loglik / d eta, the observed information
# W(y, eta, disp) = -d^2 loglik / d eta^2 (the exact Laplace approximation; for the
# canonical links it equals the expected information and does not depend on y),
# the inverse link mean(eta), the number of dispersion parameters n_disp (disp is
# ignored when 0) and damp (cap the Newton move in eta: unbounded means).
GLMM_FAMILIES = {
    'binomial': dict(mean=tf.sigmoid,
                     grad=lambda y, eta, disp: y - tf.sigmoid(eta),
                     W=lambda y, eta, disp: _binomial_W(eta),
                     loglik=lambda y, eta, disp: y * eta - tf.math.softplus(eta),
                     n_disp=0, damp=False),
    'poisson': dict(mean=tf.exp,
                    grad=lambda y, eta, disp: y - tf.exp(eta),
                    W=lambda y, eta, disp: tf.exp(eta),
                    loglik=lambda y, eta, disp: y * eta - tf.exp(eta) - tf.math.lgamma(y + 1),
                    n_disp=0, damp=True),
    'binomial_probit': dict(mean=lambda eta: 0.5 * tf.math.erfc(-eta / np.sqrt(2.0)),
                            grad=lambda y, eta, disp: (lambda p: p[0] * p[2])(_probit_parts(y, eta)),
                            W=_probit_W,
                            loglik=lambda y, eta, disp: _probit_parts(y, eta)[3],
                            n_disp=0, damp=False),
    'negbin': dict(mean=tf.exp, grad=_negbin_grad, W=_negbin_W, loglik=_negbin_loglik,
                   n_disp=1, damp=True),
}

# bounds of the negative binomial dispersion theta in the minibatch loss
THETA_MIN, THETA_MAX = 1e-3, 1e4


def glmm_laplace_nll(y_true, y_pred, Z_idxs, sig2bs, n_iter=20, out_dtype=tf.float32, family='binomial',
                     return_step=False, disp=None):
    """Laplace approximation to the negative log-likelihood of a GLMM (family
    'binomial' with logit link, 'binomial_probit', 'poisson' with log link or
    'negbin', NB2 with log link and dispersion ``disp`` = theta, Var = mu + mu^2 / theta)
    with one or more (possibly crossed) random intercepts, for one minibatch.

    eta = y_pred + sum_k Z_k b_k, b_k ~ N(0, sig2bs[k] I). The random part
    a = Z b ~ N(0, Sigma), Sigma = sum_k sig2bs[k] Z_k Z_k', is integrated out
    with the Laplace approximation, found by Newton's method in observation space
    (Rasmussen & Williams 2006, Algorithm 3.1), so neither D^-1 nor a per-level
    design is needed. The Newton iterations are unrolled, so gradients include
    the dependence of the mode on f and the variance components. This is the
    quantity lme4::glmer(nAGQ = 1) evaluates (its deviance / 2) for the canonical
    links; for the non-canonical links (probit, negbin) W is the observed
    information, so this is the exact Laplace approximation that glmmTMB
    computes (lme4 uses the expected information there). Computed in float64
    and returned as ``out_dtype``.

    a = Sigma alpha is recomputed after every update of alpha, so the quadratic
    term alpha'a = a' Sigma^-1 a and the log-determinant (refactorised at the
    final a) always refer to the same iterate. With ``return_step=True`` also
    returns max |change in a| over the last Newton step: about 0 when the mode
    has converged (the estimator checks this after training).
    """
    dtype = tf.float64
    y = tf.reshape(tf.cast(y_true, dtype), [-1])
    f = tf.reshape(tf.cast(y_pred, dtype), [-1])
    n = tf.shape(y)[0]
    Sigma = tf.zeros([n, n], dtype)
    for k, Z_idx in enumerate(Z_idxs):
        z = tf.reshape(Z_idx, [-1])
        same = tf.cast(tf.equal(z[:, None], z[None, :]), dtype)
        Sigma += tf.cast(sig2bs[k], dtype) * same
    eye = tf.eye(n, dtype=dtype)

    fam = GLMM_FAMILIES[family]
    if fam['n_disp']:
        if disp is None:
            raise ValueError("family %r needs the dispersion parameter disp" % family)
        disp = tf.reshape(tf.cast(disp, dtype), [])

    def factor(a):
        g = fam['grad'](y, f + a, disp)
        W = fam['W'](y, f + a, disp)
        sW = tf.sqrt(W)
        L = tf.linalg.cholesky(eye + sW[:, None] * Sigma * sW[None, :])
        return g, W, sW, L

    a = tf.zeros([n], dtype)
    alpha = tf.zeros([n], dtype)
    step = tf.constant(np.inf, dtype)
    damp = fam['damp']
    for _ in range(n_iter):
        g, W, sW, L = factor(a)
        b = W * a + g
        v = tf.linalg.triangular_solve(L, (sW * tf.linalg.matvec(Sigma, b))[:, None], lower=True)
        alpha_new = b - sW * tf.reshape(tf.linalg.triangular_solve(L, v, lower=True, adjoint=True), [-1])
        if damp:
            # unbounded means (log link): a full Newton step from a poor start can
            # overflow exp(eta); cap the move in eta at 1 per iteration. The fixed
            # point is unchanged and a = Sigma alpha holds throughout.
            a_new = tf.linalg.matvec(Sigma, alpha_new)
            t = tf.minimum(tf.constant(1.0, dtype), 1.0 / (tf.reduce_max(tf.abs(a_new - a)) + 1e-12))
            alpha = alpha + t * (alpha_new - alpha)
        else:
            alpha = alpha_new
        a_prev = a
        a = tf.linalg.matvec(Sigma, alpha)
        step = tf.reduce_max(tf.abs(a - a_prev))
    _, _, _, L = factor(a)
    eta = f + a
    nll = (0.5 * tf.reduce_sum(alpha * a)
           - tf.reduce_sum(fam['loglik'](y, eta, disp))
           + tf.reduce_sum(tf.math.log(tf.linalg.diag_part(L))))
    if return_step:
        return tf.cast(nll, out_dtype), step
    return tf.cast(nll, out_dtype)


class NLL(Layer):
    """Negative Log Likelihood Loss Layer.

    Takes ``(y_true, y_pred, Z_idxs)``, adds the mixed-model negative log
    likelihood of the minibatch as a loss and returns ``y_pred`` unchanged.
    Variance components (and correlations / Weibull parameters) are trainable
    weights of this layer.
    """

    def __init__(self, mode, sig2e, sig2bs, rhos=[], weibull_init=[], est_cors=[],
                 Z_non_linear=False, dist_matrix=None, family='binomial', glmm_method='quadrature',
                 theta=1.0, **kwargs):
        super().__init__(**kwargs)
        self._init_config = dict(
            mode=mode, sig2e=None if sig2e is None else np.asarray(sig2e, np.float64).tolist(),
            sig2bs=np.asarray(sig2bs, np.float64).tolist(), rhos=np.asarray(rhos, np.float64).tolist(),
            weibull_init=np.asarray(weibull_init, np.float64).tolist(), est_cors=list(est_cors),
            Z_non_linear=bool(Z_non_linear),
            dist_matrix=None if dist_matrix is None else np.asarray(dist_matrix, np.float64).tolist(),
            family=family, glmm_method=glmm_method, theta=float(theta))
        if dist_matrix is not None:
            dist_matrix = np.asarray(dist_matrix, dtype=np.float32)  # also when rebuilt from a config list
        self.mode = mode
        if family not in GLMM_FAMILIES:
            raise ValueError("family must be one of %s" % (tuple(GLMM_FAMILIES),))
        if glmm_method not in ('quadrature', 'laplace'):
            raise ValueError("glmm_method must be 'quadrature' or 'laplace'")
        self.family = family
        # 'glmm', logistic, one random intercept. 'quadrature': the paper's fixed
        # 5-point Gauss-Hermite rule (inaccurate once clusters are large: the
        # posterior of b_i is narrower than the grid). 'laplace': the Laplace
        # approximation, as for several crossed random intercepts or the Poisson
        # family (the LMMNN estimator uses this).
        self.glmm_method = glmm_method
        self.Z_non_linear = Z_non_linear
        self.est_cors = list(est_cors)
        self.sig2bs = self._weight('sig2bs', sig2bs, _clip_min(1e-18))
        if self.mode in ['intercepts', 'slopes', 'spatial', 'spatial_embedded', 'spatial_and_categoricals']:
            self.sig2e = self._weight('sig2e', sig2e, _clip_min(1e-18))
            if self.mode in ['spatial', 'spatial_and_categoricals']:
                self.dist_matrix = tf.constant(dist_matrix, dtype=tf.float32)
                self.max_loc = dist_matrix.shape[1] - 1
                self.spatial_delta = int(0.0 * dist_matrix.shape[1])
        if self.mode == 'slopes' and len(self.est_cors) > 0:
            # correlations through an unconstrained Cholesky parameterisation of the
            # correlation matrix (see _correlations): always positive definite, with
            # correlations not in est_cors held at exactly 0
            self.n_re = int(np.asarray(sig2bs).size)
            self._cor_pairs = _parse_cor_pairs(self.est_cors, rhos, self.n_re)
            self.rhos_raw = self._weight('rhos_raw', _rhos_to_raw(rhos, self._cor_pairs, self.n_re), None)
        if self.mode == 'glmm':
            # one random intercept: 5-point Gauss-Hermite quadrature (as in the paper);
            # several (crossed) random intercepts: Laplace approximation
            self.nGQ = 5
            self.x_ks, self.w_ks = np.polynomial.hermite.hermgauss(self.nGQ)
            self.laplace_iters = 20
            if GLMM_FAMILIES[family]['n_disp']:
                # negative binomial dispersion, trained on the log scale
                self.log_theta = self._weight(
                    'log_theta', np.log(np.clip(theta, THETA_MIN, THETA_MAX)),
                    _Clip(float(np.log(THETA_MIN)), float(np.log(THETA_MAX))))
        if self.mode == 'survival':
            self.weibull_lambda = self._weight('weibull_lambda', weibull_init[0], _clip_min(1e-5))
            self.weibull_nu = self._weight('weibull_nu', weibull_init[1], _clip_min(1e-5))

    def get_config(self):
        """Constructor arguments (initial values; the trained values are weights),
        so the layer, and a model using it, can be rebuilt with from_config /
        keras.models.load_model(..., custom_objects={'NLL': NLL}). The distance
        matrix of the spatial modes is stored in full."""
        config = super().get_config()
        config.update(self._init_config)
        return config

    def _weight(self, name, value, constraint):
        value = np.asarray(value, dtype=np.float32)
        return self.add_weight(name=name, shape=value.shape,
                               initializer=keras.initializers.Constant(value),
                               constraint=constraint, trainable=True)

    @property
    def theta(self):
        """Negative binomial dispersion (None for families without one)."""
        if not hasattr(self, 'log_theta'):
            return None
        return tf.exp(self.log_theta)

    @property
    def rhos(self):
        """The estimated correlations, in ``est_cors`` order."""
        return _raw_to_rhos(self.rhos_raw, self._cor_pairs, self.n_re)

    def get_vars(self):
        if self.mode in ['intercepts', 'spatial', 'spatial_embedded', 'spatial_and_categoricals']:
            return self.sig2e.numpy(), self.sig2bs.numpy(), [], []
        if self.mode == 'glmm':
            # extra parameters: [theta] for the negative binomial family
            extra = [float(self.theta.numpy())] if hasattr(self, 'log_theta') else []
            return None, self.sig2bs.numpy(), [], extra
        if self.mode == 'survival':
            return None, self.sig2bs.numpy(), [], [self.weibull_lambda.numpy(), self.weibull_nu.numpy()]
        if hasattr(self, 'rhos_raw'):
            return self.sig2e.numpy(), self.sig2bs.numpy(), self.rhos.numpy(), []
        return self.sig2e.numpy(), self.sig2bs.numpy(), [], []

    def getZ(self, N, Z_idx, min_Z, max_Z):
        """Dense one-hot Z for the minibatch, columns min_Z..max_Z."""
        if self.Z_non_linear:
            return Z_idx
        Z_idx = tf.reshape(tf.cast(Z_idx, tf.int64), [-1])
        return tf.one_hot(Z_idx - min_Z, tf.cast(max_Z - min_Z + 1, tf.int32), dtype=tf.float32)

    def getD(self, min_Z, max_Z):
        idx = tf.range(min_Z, max_Z + 1)
        M = tf.gather(tf.gather(self.dist_matrix, idx, axis=0), idx, axis=1)
        return self.sig2bs[0] * tf.math.exp(-M / (2 * self.sig2bs[1]))

    def custom_loss_lm(self, y_true, y_pred, Z_idxs):
        N = tf.shape(y_true)[0]
        V = self.sig2e * tf.eye(N)
        if self.mode in ['intercepts', 'spatial_embedded', 'spatial_and_categoricals']:
            categoricals_loc = 1 if self.mode == 'spatial_and_categoricals' else 0
            for k, Z_idx in enumerate(Z_idxs[categoricals_loc:]):
                min_Z = tf.reduce_min(Z_idx)
                max_Z = tf.reduce_max(Z_idx)
                Z = self.getZ(N, Z_idx, min_Z, max_Z)
                sig2bs_loc = k
                if self.mode == 'spatial_and_categoricals':  # first 2 sig2bs go to kernel
                    sig2bs_loc += 2
                V += self.sig2bs[sig2bs_loc] * tf.matmul(Z, Z, transpose_b=True)
        if self.mode == 'slopes':
            min_Z = tf.reduce_min(Z_idxs[0])
            max_Z = tf.reduce_max(Z_idxs[0])
            Z0 = self.getZ(N, Z_idxs[0], min_Z, max_Z)
            t = tf.reshape(tf.cast(Z_idxs[1], tf.float32), [-1, 1])
            n_sig2bs = self.sig2bs.shape[0]
            Z_list = [Z0] + [(t ** k) * Z0 for k in range(1, n_sig2bs)]
            rhos = self.rhos if self.est_cors else None
            for k in range(n_sig2bs):
                for j in range(n_sig2bs):
                    if k == j:
                        sig = self.sig2bs[k]
                    else:
                        rho_symbol = ''.join(map(str, sorted([k, j])))
                        if rho_symbol not in self.est_cors:
                            continue
                        rho = rhos[self.est_cors.index(rho_symbol)]
                        sig = rho * tf.math.sqrt(self.sig2bs[k]) * tf.math.sqrt(self.sig2bs[j])
                    V += sig * tf.matmul(Z_list[j], Z_list[k], transpose_b=True)
        if self.mode in ['spatial', 'spatial_and_categoricals']:
            # kernel over the locations present in the batch only (not the whole
            # range of location codes between its min and max): same V, less memory
            locs, local = tf.unique(tf.reshape(tf.cast(Z_idxs[0], tf.int32), [-1]))
            M = tf.gather(tf.gather(self.dist_matrix, locs, axis=0), locs, axis=1)
            D = self.sig2bs[0] * tf.math.exp(-M / (2 * self.sig2bs[1]))
            Z = tf.one_hot(local, tf.shape(locs)[0], dtype=tf.float32)
            V += tf.matmul(Z, tf.matmul(D, Z, transpose_b=True))
        resid = y_true - y_pred
        if self.Z_non_linear:
            V_inv_y = tf.matmul(tf.linalg.inv(V), resid)
        else:
            V_inv_y = tf.linalg.solve(V, resid)
        loss2 = tf.matmul(resid, V_inv_y, transpose_a=True)
        _, loss1 = tf.linalg.slogdet(V)
        return 0.5 * tf.cast(N, tf.float32) * np.log(2 * np.pi) + 0.5 * loss1 + 0.5 * loss2

    def custom_loss_glm(self, y_true, y_pred, Z_idxs):
        """GLMM random-intercept NLL. Logistic with one random intercept:
        Gauss-Hermite quadrature per cluster in the minibatch (as in the paper),
        in log space with segment sums, unless glmm_method='laplace'. Several
        crossed random intercepts, or any other family: Laplace approximation."""
        if len(Z_idxs) > 1 or self.family != 'binomial' or self.glmm_method == 'laplace':
            return glmm_laplace_nll(y_true, y_pred, Z_idxs, self.sig2bs, self.laplace_iters,
                                    family=self.family, disp=self.theta)
        Z_idx = tf.reshape(tf.cast(Z_idxs[0], tf.int64), [-1])
        seg = Z_idx - tf.reduce_min(Z_idx)
        n_seg = tf.cast(tf.reduce_max(seg) + 1, tf.int32)
        y = tf.reshape(y_true, [-1])
        f = tf.reshape(y_pred, [-1])
        yf = tf.math.unsorted_segment_sum(y * f, seg, n_seg)            # (q,)
        ysum = tf.math.unsorted_segment_sum(y, seg, n_seg)              # (q,)
        s = np.sqrt(2.0) * tf.sqrt(self.sig2bs[0]) * tf.constant(self.x_ks, tf.float32)  # (nGQ,)
        log_gamma = tf.math.unsorted_segment_sum(tf.math.softplus(f[:, None] + s[None, :]), seg, n_seg)  # (q, nGQ)
        log_w = tf.constant(np.log(self.w_ks / np.sqrt(np.pi)), tf.float32)
        terms = yf[:, None] + ysum[:, None] * s[None, :] - log_gamma + log_w[None, :]
        # clusters absent from the batch contribute log(sum(w)/sqrt(pi)) = 0
        return -tf.reduce_sum(tf.reduce_logsumexp(terms, axis=1))

    def custom_loss_survival(self, y_true, y_pred, Z_idxs):
        N = tf.shape(y_true)[0]
        min_Z = tf.reduce_min(Z_idxs[0])
        max_Z = tf.reduce_max(Z_idxs[0])
        Z = self.getZ(N, Z_idxs[0], min_Z, max_Z)
        event = tf.cast(Z_idxs[1], tf.float32)
        Z_idx = tf.reshape(tf.cast(Z_idxs[0], tf.int64), [-1])
        event_sums = tf.math.unsorted_segment_sum(event, Z_idx - min_Z, tf.cast(max_Z - min_Z + 1, tf.int32))
        Hs = self.weibull_lambda * tf.math.pow(y_true, self.weibull_nu)
        hs = self.weibull_lambda * self.weibull_nu * tf.math.pow(y_true, self.weibull_nu - 1)
        sum_exps = tf.matmul(Z, Hs * tf.math.exp(y_pred), transpose_a=True)
        sig2b = self.sig2bs[0]
        l1 = tf.reduce_sum(event_sums * tf.math.log(sig2b) - tf.math.lgamma(1 / sig2b) + tf.math.lgamma(1 / sig2b + event_sums))
        l2 = tf.reduce_sum(-(1 / sig2b + event_sums) * tf.math.log(sum_exps * sig2b + 1))
        l3 = tf.reduce_sum(tf.matmul(Z, (y_pred + tf.math.log(hs)) * event, transpose_a=True))
        return -(l1 + l2 + l3)

    def compute_output_shape(self, *args, **kwargs):
        return (None, 1)

    def call(self, y_true, y_pred, Z_idxs):
        y_true = tf.cast(y_true, tf.float32)
        if self.mode == 'glmm':
            loss = self.custom_loss_glm(y_true, y_pred, Z_idxs)
        elif self.mode == 'survival':
            loss = self.custom_loss_survival(y_true, y_pred, Z_idxs)
        else:
            loss = self.custom_loss_lm(y_true, y_pred, Z_idxs)
        self.add_loss(tf.reshape(loss, []))
        return y_pred

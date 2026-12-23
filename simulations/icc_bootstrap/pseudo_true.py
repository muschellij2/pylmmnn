"""Pseudo-true variance components for the actigraphy design (simlib.simulate, 'nonlinear').

A network sees one day's curve X_ij, so the best attainable mean is
f*(x) = E[y | X_ij = x] = E[g | X_ij = x] (b and e are independent of X). With
u = g - f*(X), y - f*(X) = b + u + e has a compound-symmetric covariance within subject,
so the Gaussian random-intercept model is exact for it and its KL projection is

    s2b* = s2b + Cov(u_ij, u_ik),   s2e* = s2e + Var(u) - Cov(u_ij, u_ik),   j != k.

E[g | X] is computed per curve by numerical integration over the day-level (phi, a)
(the only inputs of g), with their marginal priors phi ~ N(0.6, 0.07^2 + 0.04^2),
a ~ N(0, 0.35^2 + 0.25^2) and the known N(0, 0.1^2) bin noise: a coarse grid locates
the posterior mode, a fine grid around it integrates. Moments of u come from a large
simulated population. Monte Carlo SEs by subject-level bootstrap.

Usage: pseudo_true.py [n_subj=20000] [m=2] [seed=1]

Result (n_subj=10000, m=2, seed=7): s2e* 1.0286 (MC SE 0.0009), s2b* 0.2498 (0.0004),
ICC* 0.1954 (0.0004); Var(u) 0.028, Cov(u_ij, u_ik) ~ 0, so the attainable s2b equals the
generating 0.25 and only s2e is inflated. The analyses use the earlier targets 1.03 / 0.252 /
0.196; rescoring with these values moves actigraphy coverage by at most 0.02 (MC SE ~0.03).
"""
import sys
import numpy as np
from simlib import T, TT, simulate

S2B, S2E = 0.25, 1.0
MU_PHI, SD_PHI = 0.6, np.hypot(0.07, 0.04)
MU_A, SD_A = 0.0, np.hypot(0.35, 0.25)
NOISE = 0.1


def curve(phi, a):
    return np.exp(a)[..., None] * np.exp(2.5 * (np.cos(2 * np.pi * (TT - phi[..., None])) - 1))


def g_fun(phi, a):
    return ((phi - 0.6) / 0.08) ** 2 + 1.5 * np.tanh(2 * a)


def log_post(X, phi, a):
    """X (n, T); phi, a (n, k) grids -> (n, k) unnormalised log posterior."""
    r = X[:, None, :] - curve(phi, a)
    ll = -0.5 * np.sum(r * r, axis=-1) / NOISE ** 2
    return ll - 0.5 * ((phi - MU_PHI) / SD_PHI) ** 2 - 0.5 * ((a - MU_A) / SD_A) ** 2


def cond_mean_g(X, coarse=61, fine=41, chunk=200):
    X = X.astype(np.float64)
    out = np.empty(len(X))
    pc = np.linspace(MU_PHI - 4.5 * SD_PHI, MU_PHI + 4.5 * SD_PHI, coarse)
    ac = np.linspace(MU_A - 4.5 * SD_A, MU_A + 4.5 * SD_A, coarse)
    P, A = [v.ravel() for v in np.meshgrid(pc, ac, indexing='ij')]
    dp, da = pc[1] - pc[0], ac[1] - ac[0]
    for s in range(0, len(X), chunk):
        x = X[s:s + chunk]
        n = len(x)
        lp = log_post(x, np.broadcast_to(P, (n, P.size)), np.broadcast_to(A, (n, A.size)))
        k = lp.argmax(1)
        p0, a0 = P[k], A[k]
        # refine twice: a window of +-W coarse cells around the mode, then +-6 posterior SDs
        # around the posterior mean (floored at one coarse-grid fine step)
        cp, ca, sp, sa = p0, a0, np.full(n, 2 * dp), np.full(n, 2 * da)
        off = np.linspace(-1, 1, fine)
        op, oa = [v.ravel() for v in np.meshgrid(off, off, indexing='ij')]
        for it in range(3):
            pf, af = cp[:, None] + sp[:, None] * op, ca[:, None] + sa[:, None] * oa
            lp = log_post(x, pf, af)
            w = np.exp(lp - lp.max(1, keepdims=True))
            w /= w.sum(1, keepdims=True)
            mp, ma = np.sum(w * pf, 1), np.sum(w * af, 1)
            vp = np.sqrt(np.sum(w * (pf - mp[:, None]) ** 2, 1))
            va = np.sqrt(np.sum(w * (af - ma[:, None]) ** 2, 1))
            edge = (np.abs(op) > 0.99) | (np.abs(oa) > 0.99)
            em = w[:, edge].sum(1)
            cp, ca = mp, ma
            sp, sa = np.maximum(7 * vp, 1e-4), np.maximum(7 * va, 1e-4)
        assert em.max() < 1e-4, 'posterior mass on fine-grid edge: %g' % em.max()
        out[s:s + n] = np.sum(w * g_fun(pf, af), 1)
    return out


def moments(u, sid, m):
    U = u.reshape(-1, m)
    var = U.var()
    c = (U.sum(1) ** 2 - (U ** 2).sum(1)).sum() / (U.shape[0] * m * (m - 1)) - U.mean() ** 2
    return var, c


def main(n_subj=20000, m=2, seed=1):
    rng = np.random.default_rng(seed)
    X, y, sid, g = simulate(n_subj, m, S2B, S2E, 'nonlinear', rng)
    fstar = cond_mean_g(X)
    u = g - fstar
    var, cov = moments(u, sid, m)
    s2b, s2e = S2B + cov, S2E + var - cov
    est = np.array([s2e, s2b, s2b / (s2b + s2e)])
    bs = []
    U = u.reshape(-1, m)
    brng = np.random.default_rng(seed + 1)
    for _ in range(200):
        Ub = U[brng.integers(0, n_subj, n_subj)].ravel()
        v, c = moments(Ub, None, m)
        b2, e2 = S2B + c, S2E + v - c
        bs.append([e2, b2, b2 / (b2 + e2)])
    se = np.std(bs, axis=0, ddof=1)
    print('n_subj=%d m=%d  mean(u)=%.4f  Var(u)=%.4f  Cov(u_ij,u_ik)=%.4f' % (n_subj, m, u.mean(), var, cov))
    for k, e, s in zip(('residual (s2e*)', 'group0 (s2b*)', 'icc:group0'), est, se):
        print('%-16s %.4f  (MC SE %.4f)' % (k, e, s))


if __name__ == '__main__':
    main(*[int(a) for a in sys.argv[1:]])

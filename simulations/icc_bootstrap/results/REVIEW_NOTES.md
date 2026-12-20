# Caveats from external review (2026-12-17)

1. **Target of the residual ICC.** y depends on the day-level peak time and
   amplitude, which the network sees only through a noisy curve, so the best
   row-wise predictor is E[g | X_ij], not g. Computed directly (Gauss-Newton MAP
   of the day-level traits under the population prior + Laplace correction, 60
   oracle datasets at n = 200, scratch script `attainable_icc.py`):
   - posterior SD of peak time 0.005 (prior 0.08), of log amplitude 0.034 (prior 0.43);
   - g - E[g|X] has variance 0.029 and is close to independent across days
     (variance of subject means 0.0032 ~ 0.029 / 10);
   - attainable targets: nonlinear s2b 0.252, s2e 1.030, ICC 0.196; null s2b
     0.005, s2e 1.028; linear unchanged (g is linear in the observed curve).
   So s2b and ICC targets are essentially the generating ones, but **s2e should
   be judged against ~1.03 in the nonlinear and null scenarios**. Rescored, the
   last-layer parametric bootstrap covers s2e 0.975 / 0.975 (basic / bias-corrected
   normal, nonlinear) and 0.900 / 0.925 (null), not 0.90 / 0.85 and 0.88 / 0.85.
2. **Null boundary.** The fixed-f percentile bootstrap covers s2b = 0 in 32.5%
   of null datasets, and the parametric-bootstrap percentile interval in 5-23%.
   Equal-tailed percentile intervals are not usable at the boundary, and none of
   these is a calibrated heterogeneity test (that needs, e.g., a parametric
   bootstrap of the likelihood-ratio statistic under s2b = 0).
3. **Fixed-f bootstrap estimator.** It refit an extra intercept on the residuals,
   while the estimator's refit has f(X) as an offset and no intercept (fixed in
   simlib/run_sim for future runs; the difference was ~1e-3 in s2b). It also
   holds the network fixed, so its intervals omit training uncertainty and are
   not coverage results for the full LMMNN procedure. `points` results predate
   the fix.
4. **Last-layer REML** treats features learned from the same responses as fixed;
   the "14% of the gap" is descriptive, not a validated df correction. Its
   intervals' coverage comes from the parametric bootstrap, which retrains the
   network.
5. Rates are fitted from four sample sizes and coverage from 30-40 datasets
   (Monte Carlo SE ~3.5% at 0.95): these are diagnostics for these settings, not
   general properties.

# Simulation studies

Code for the simulation studies of the manuscript on inference for variance
components and ICCs when the mean is a neural network. Raw per-dataset results are
not tracked (see `.gitignore`); each study's `results/summary.md` is.

| Directory | Study | What it shows |
|---|---|---|
| `wald_coverage/` | S1 | Wald intervals (f treated as known) undercover when f is learned; the true-f oracle covers |
| `fix_coverage/` | S2 (pilot, 40 datasets, B = 40) | Remedies in the worst cells: retraining parametric bootstrap, cross-fitting |
| `s3_factorial/` | S2 at scale (B = 200), S3 (B = 100) and the package check (`package_check.py`) | Remedies and comparators (sample splitting, GPBoost SEs, linear LMM) across group size, number of groups, signal, inputs, regularisation, s2b, families, crossed factors, non-normality; JHPCE scripts in `s3_factorial/jhpce/` |
| `icc_bootstrap/` | S4 | Actigraphy-like design: attainable targets, bootstrap variants, lmer comparison; GPBoost on the raw curves (`run_gpboost.py`) |
| `pr_validation/` | S5 | Full-data variance refit and best-weight restore, before/after; probit and negative binomial (`results_families/`) |
| `re_test/` | S9 | Size and power of the bootstrap test of s2b = 0 (`LMMNN.test_random_effect`) against the f-known chi-bar reference and a linear LMM |
| `double_boot/` | S10 | Fast double bootstrap: calibrated intervals for the variances and ICC on S2's cells |
| `s11_precedents/` | S11 | Austin & Leckie (2020) logistic replication and its learned-mean extension (fixed-f vs retraining bootstrap); Mendez-Lohr / Krennmair residual-variance correction; actigraphy pseudo-true check; B sensitivity; training randomness; crossed, Poisson, overfit-network and step-mean bootstrap cells; bootstrap-t |

Each script's docstring gives its usage. Run from the repo root with the package
installed (`pip install -e .`); set `PYTHONNOUSERSITE=1` in conda environments.

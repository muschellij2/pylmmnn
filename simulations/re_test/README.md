# Tests of a zero random-effect variance

Size and power of `LMMNN.test_random_effect()` (a parametric-bootstrap likelihood-ratio
test whose null refits retrain the network) against the asymptotic chi-bar reference that
treats f as known, the same reference at the true f, and a linear mixed model. `run.py`
lists the cells and methods; `analyze.py` writes `results/summary.md`; the JHPCE job is
`jhpce/re_test.sbatch` (about 550 core-hours).

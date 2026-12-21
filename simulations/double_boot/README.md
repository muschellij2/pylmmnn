# S10: fast double bootstrap (calibrated intervals)

S2 showed that the retraining parametric bootstrap reproduces the spread of the
variance estimates but not their bias: with 4 rows per group it overstates the s2e bias
(-0.16 against -0.08 on the log scale), so the bias-corrected normal interval covers
s2e only 0.75, and percentile fails in actigraphy. A double bootstrap measures how
the bootstrap's bias and quantiles are off, and calibrates for it.

`run.py` repeats S2's fit and outer bootstrap with S2's seeds (the outer draws
reproduce S2's `boot` draws, up to floating-point differences between machines) and
adds one inner refit per outer draw, from that draw's own network and variances: the
fast double bootstrap (Davidson & MacKinnon 2007; Chang & Hall 2015), 2B + 1 fits per
dataset in place of B x B2.

`analyze.py` forms, on the log / logit scale:

- `fdb_basic`: the basic interval at levels calibrated so that it misses 2.5% on each
  side in the bootstrap world;
- `dbc_norm`: the normal interval around a doubly bias-corrected centre,
  t - 2 mean(R*) + mean(R**);

next to S2's `boot_basic` and `boot_bcnorm` on the same datasets. It also prints the
actual, outer and inner biases, which show whether calibration can work: it needs the
inner bias to overstate the outer bias the way the outer overstates the actual one.

On a synthetic check (log-normal estimator, R = 2000, B = 200) all four cover 0.92-0.96
with no or constant bias; with a parameter-dependent bias the calibrated intervals move
toward nominal (0.97 and 0.99 against 0.99 uncalibrated).

```bash
# JHPCE, from a clone of main
cd ~/pylmmnn-main && mkdir -p logs
sbatch simulations/double_boot/jhpce/double_boot.sbatch     # 300 tasks, about 250 core-hours
# summary; the second argument compares the outer draws with S2's
python simulations/double_boot/analyze.py simulations/double_boot/results \
    ~/pylmmnn/simulations/s3_factorial/results
```

Local smoke test: `run.py --cells grid_m4_q100 --reps 1 --B 3 --out /tmp/x`
(7 fits, about 90 s).

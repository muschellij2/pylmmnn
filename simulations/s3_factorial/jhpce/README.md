# Running S2 (remedies, B = 200) and S3 (inference factorial) on JHPCE

Nothing here has been submitted. The cells are defined in `../design.py`; the
LMMNN methods (Wald, oracle, sample splitting, cross-fitting, retraining
parametric and cluster bootstraps) are in `../run_lmmnn.py`, and the GPBoost
comparators in `../run_gpboost.py`.

All runs are resumable and sharded: each array task runs `tasks[shard::nshards]`
(shard = `$SLURM_ARRAY_TASK_ID`) and skips datasets whose result file exists, so
a failed or timed-out task is fixed by resubmitting the same script. Seeds depend
only on (cell, replicate). The base cell `grid_m4_q100` reproduces
`simulations/fix_coverage` cell `g_m4_s025_bal` exactly (same datasets, the same
Wald fit and the same first 40 bootstrap refits), so the B = 200 run extends it.

```bash
# 1. clone the repo on JHPCE (main 44c7ccf or later; a local checkout on an
#    older branch lacks variance_summary and LMMNNWarning, so don't rsync one)
git clone https://github.com/muschellij2/pylmmnn.git ~/pylmmnn

# 2. on JHPCE, once
cd ~/pylmmnn && srun --pty --mem=8G bash
bash simulations/s3_factorial/jhpce/setup.sh
exit

# 3. timing pilot (2 datasets per cell, B = 50), then set --time in the full scripts
mkdir -p logs
sbatch simulations/s3_factorial/jhpce/pilot.sbatch
python simulations/s3_factorial/analyze.py simulations/s3_factorial/results_pilot | grep seconds

# 4. full runs (all write simulations/s3_factorial/results/; S2's 3 cells are
#    excluded from the S3 script, so nothing runs twice)
sbatch simulations/s3_factorial/jhpce/s2_remedy.sbatch
sbatch simulations/s3_factorial/jhpce/s3_factorial.sbatch
sbatch simulations/s3_factorial/jhpce/gpboost.sbatch     # or run locally: ~1 core-hour
squeue --me
grep -l FAILED logs/s2_*.out logs/s3_*.out
# a task stuck on a slow node: cancel it and resubmit the same index elsewhere
# (finished datasets are kept and skipped), e.g.
#   scancel <jobid>_26; sbatch --array=26 --exclude=<node> <script>

# 5. bring results back and summarise
rsync -a <user>@jhpce01.jhsph.edu:~/pylmmnn/simulations/s3_factorial/results/ \
    ~/Dropbox/Packages/pylmmnn/simulations/s3_factorial/results/
python simulations/s3_factorial/analyze.py
```

## Cost (from the pilot: 2 datasets per cell, B = 50)

The pilot finished 58 of 58 datasets with no failures; peak memory 2.3 GB. Early
stopping keeps fits short even at n = 9000: `grid_m30_q300` took 8-10 min per
dataset at B = 50. The slowest cells are `dist_t5` and `dist_skewb` (two
bootstraps), about 20 min per dataset.

| Run | Datasets | Fits per dataset | Worst array task | Core-hours |
|---|---|---|---|---|
| S2 remedy (`s2_remedy.sbatch`, B = 200) | 3 x 200 | 1 + 1 + 5 + 200 | 38 min | about 350 |
| S3 factorial (`s3_factorial.sbatch`, B = 100) | 26 x 200 | 7 (+ 100 or 200 bootstrap) | 2.0 h (shard of about 5) | about 1100 |
| Package check (`package_check.sbatch`, B = 200, cold and warm) | 40 | 1 + 200 + 200 | about 50 min | about 30 |
| GPBoost comparators | 26 x 200 | 2 | - | about 1-3 (run locally) |

Time limits are about 3 times the worst task, for slow nodes. S3 at B = 50 would
cost about 600 core-hours, at B = 200 about 2100.

## Package check

`package_check.sbatch` runs the shipped `LMMNN.bootstrap_variances()` (pylmmnn main
after PR #26) on S2's base cell, so the coverage reported for the package comes
from the package, both trained from scratch and warm-started (`warm_start=True`). Submit it from a separate clone of main, not from the
checkout S2 and S3 are running in (pulling there would change the code under
running jobs):

```bash
git clone https://github.com/muschellij2/pylmmnn.git ~/pylmmnn-main
cd ~/pylmmnn-main && mkdir -p logs
sbatch simulations/s3_factorial/jhpce/package_check.sbatch
python simulations/s3_factorial/analyze.py simulations/s3_factorial/results_pkgcheck
```

Compare its `pkgboot_*` and `pkgboot_warm_*` coverage with `boot_*` for `grid_m4_q100` in
S2's summary. The tests of s2b = 0 (`simulations/re_test/jhpce/re_test.sbatch`) run from
the same clone.

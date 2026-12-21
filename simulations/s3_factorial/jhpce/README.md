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

## Cost (rough; the pilot replaces these numbers)

A network fit took about 6.5 core-seconds at n = 400-2000 in the local S2 run
(120 datasets x 46 fits in 2.5 h on 4 cores). Fit time grows with n, so the
largest grid cells (m = 30, q = 300, n = 9000) are the uncertain part.

| Run | Datasets | Fits per dataset | Core-hours |
|---|---|---|---|
| S2 remedy | 3 x 200 | 1 + 1 + 5 + 200 | about 250 |
| S3 cheap methods only | 11 x 200 | 1 + 1 + 5 | about 25 |
| S3 core grid with bootstrap | 11 x 200 | 1 + 1 + 5 + 50 | 500-1100 (n-dependent) |
| S3 other bootstrap cells | 4 x 200 (2 with cluster bootstrap) | 57-107 | about 200 |
| GPBoost comparators | 26 x 200 | 2 | about 1-3 |

If the core grid is too costly, the first cut is the bootstrap in `grid_m30_q300`
(drop `boot=True` for it in `design.py`; its Wald, splitting and cross-fit
results still run), then B = 50 -> 30 with bias-corrected normal intervals only.

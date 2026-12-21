# Running the last-layer parametric bootstrap on JHPCE

The stages are resumable and sharded: each array task runs `tasks[shard::nshards]`
(shard = `$SLURM_ARRAY_TASK_ID`) and skips results that already exist, so a
failed or timed-out task is fixed by resubmitting the same script. Seeds depend
only on scenario and replicate index, so these replicates (40-239 bootstrap,
60-499 oracle) extend the local ones (0-39, 0-59) without overlap.

```bash
# 1. copy the repo (the simulation needs the local, unpushed estimator changes)
rsync -a --exclude 'simulations/icc_bootstrap/results' --exclude '*.egg-info' \
    ~/Dropbox/Packages/pylmmnn/ <user>@jhpce01.jhsph.edu:~/pylmmnn/

# 2. on JHPCE, once
cd ~/pylmmnn && srun --pty --mem=8G bash
bash simulations/icc_bootstrap/jhpce/setup.sh
exit

# 3. submit (from the repo root)
mkdir -p logs
sbatch simulations/icc_bootstrap/jhpce/oracle_ll.sbatch
sbatch simulations/icc_bootstrap/jhpce/parboot_ll.sbatch
squeue --me
grep -l FAILED logs/*.out   # tasks to look at

# 4. bring results back and merge with the local ones
rsync -a <user>@jhpce01.jhsph.edu:~/pylmmnn/simulations/icc_bootstrap/results/ \
    ~/Dropbox/Packages/pylmmnn/simulations/icc_bootstrap/results/
python simulations/icc_bootstrap/analyze_lmer.py
```

Cost: about 600 x 30 min + 1320 x ~0.5 min, roughly 320 core-hours. The
`%200` limits the bootstrap array to 200 tasks running at once.

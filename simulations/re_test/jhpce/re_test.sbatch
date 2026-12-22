#!/bin/bash
# Tests of s2b = 0 (simulations/re_test): 10 cells, 200 datasets each, B = 99 null refits
# trained from scratch (plus a warm-start run in the 3 null cells). One dataset per task:
# about 12 min (Gaussian) to 30 min (binomial null, warm included); about 550 core-hours.
# Needs pylmmnn with test_random_effect (main after PR #26): submit from a clone of main,
# not from the checkout S2 / S3 run in (see s3_factorial/jhpce/README.md, package check).
#SBATCH --job-name=re-test
#SBATCH --partition=shared
#SBATCH --array=0-1999%250
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/retest_%A_%a.out
source simulations/s3_factorial/jhpce/common.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python simulations/re_test/run.py --reps 200 --B 99 --nshards 2000

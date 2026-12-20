#!/bin/bash
# GPBoost comparators (tuned boosting SEs, linear LMM) on every Gaussian cell,
# 200 datasets each. A few seconds per dataset except the largest grid cells.
#SBATCH --job-name=s3-gpboost
#SBATCH --partition=shared
#SBATCH --array=0-19
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/s3gpb_%A_%a.out
source simulations/s3_factorial/jhpce/common.sh
python $S3/run_gpboost.py --reps 200 --nshards 20

#!/bin/bash
# S3: every other cell, 200 datasets each (26 cells x 200 = 5200 datasets) in
# 1000 shards of about 5 datasets. Cheap methods in every cell; the retraining
# bootstrap (B = 50) only in the cells design.py marks boot / cboot.
# Shards interleave cells, so each mixes cheap and bootstrap cells. Set --time
# from the pilot; resubmitting the same script resumes.
#SBATCH --job-name=s3-factorial
#SBATCH --partition=shared
#SBATCH --array=0-999%250
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/s3_%A_%a.out
source simulations/s3_factorial/jhpce/common.sh
python $S3/run_lmmnn.py --cells $S3_CELLS --reps 200 --B 50 --nshards 1000 --workers 1

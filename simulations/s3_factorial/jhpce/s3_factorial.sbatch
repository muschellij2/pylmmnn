#!/bin/bash
# S3: every other cell, 200 datasets each (26 cells x 200 = 5200 datasets) in
# 1000 shards of about 5 datasets. Cheap methods in every cell; the retraining
# bootstrap (B = 100) only in the cells design.py marks boot / cboot. From the pilot:
# worst shard about 2 h, about 1100 core-hours in all, pilot peak memory 2.3 GB;
# the full run went past 4 GB (TF memory grows across fits), hence 16 GB.
# Shards interleave cells, so each mixes cheap and bootstrap cells. Set --time
# from the pilot; resubmitting the same script resumes.
#SBATCH --job-name=s3-factorial
#SBATCH --partition=shared
#SBATCH --array=0-999%250
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/s3_%A_%a.out
source simulations/s3_factorial/jhpce/common.sh
python $S3/run_lmmnn.py --cells $S3_CELLS --reps 200 --B 100 --nshards 1000 --workers 1

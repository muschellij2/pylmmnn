#!/bin/bash
# S2 remedy run: 200 datasets x 3 cells (4 rows per group balanced / unbalanced,
# actigraphy), B = 200 retraining bootstrap refits, plus Wald, oracle, sample
# splitting and 5-fold cross-fitting. One dataset (~208 network fits) per array task:
# 38 min at worst from the pilot, about 350 core-hours in all.
#SBATCH --job-name=s2-remedy
#SBATCH --partition=shared
#SBATCH --array=0-599%200
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/s2_%A_%a.out
source simulations/s3_factorial/jhpce/common.sh
python $S3/run_lmmnn.py --cells $S2_CELLS --reps 200 --B 200 --nshards 600 --workers 1

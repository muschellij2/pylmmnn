#!/bin/bash
# Timing pilot: replicates 0-1 of every cell with B = 50, one cell per task.
# Use the seconds in the results to set --time for the full runs. Results go to
# results_pilot/ so the full runs recompute these replicates.
#SBATCH --job-name=s3-pilot
#SBATCH --partition=shared
#SBATCH --array=0-28
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=12:00:00
#SBATCH --output=logs/s3pilot_%A_%a.out
source simulations/s3_factorial/jhpce/common.sh
python $S3/run_lmmnn.py --reps 2 --B 50 --nshards 29 --workers 1 --out $S3/results_pilot

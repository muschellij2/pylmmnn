#!/bin/bash
# Oracle variances at n = 200 with the last-layer estimates: reps 60-499 for
# each scenario (reps 0-59 were run locally). 1320 single fits in 30 shards.
#SBATCH --job-name=lmmnn-oracle
#SBATCH --partition=shared
#SBATCH --array=0-29
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/oracle_%A_%a.out
source simulations/icc_bootstrap/jhpce/common.sh
$RUN lastlayer --scenarios nonlinear linear null --rep-start 60 --reps 500 \
    --nshards 30 --workers 1

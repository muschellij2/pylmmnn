#!/bin/bash
# Parametric bootstrap with the last-layer generator: reps 40-239 for each
# scenario (reps 0-39 were run locally), B = 100. One dataset (~101 network
# fits, ~30 min on one core) per array task.
#SBATCH --job-name=lmmnn-parboot
#SBATCH --partition=shared
#SBATCH --array=0-599%200
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=logs/parboot_%A_%a.out
source simulations/icc_bootstrap/jhpce/common.sh
$RUN parboot_ll --scenarios nonlinear linear null --rep-start 40 --reps 240 --B 100 \
    --nshards 600 --workers 1

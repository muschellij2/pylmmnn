#!/bin/bash
# S10 fast double bootstrap on S2's 3 cells: 100 datasets each, B = 200 outer refits
# plus one inner refit per outer draw (401 network fits per dataset). One dataset per
# task: about 55 min (grid cells) or 40 min (actigraphy) from S2's timings, about 250
# core-hours in all (12 GB: TensorFlow memory grows over the 401 fits; S3 tasks hit 4 GB). Submit from a clone of main (~/pylmmnn-main), not from ~/pylmmnn.
#SBATCH --job-name=s10-dboot
#SBATCH --partition=shared
#SBATCH --array=0-299%150
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/s10_%A_%a.out
source simulations/s3_factorial/jhpce/common.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python simulations/double_boot/run.py --reps 100 --B 200 --nshards 300

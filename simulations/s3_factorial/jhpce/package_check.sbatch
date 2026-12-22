#!/bin/bash
# Package check: LMMNN.bootstrap_variances() on S2's base cell, grid_m4_q100, 40 datasets,
# B = 200, trained from scratch and warm-started (needs pylmmnn main after PR #26):
# about 400 fits, 40-50 min, per dataset; about 30 core-hours.
# Submit from a clone of main, NOT from the checkout S2 / S3 run in: this script puts its
# own repo first on PYTHONPATH, so it uses that clone's lmmnn whatever the env installed.
#   git clone https://github.com/muschellij2/pylmmnn.git ~/pylmmnn-main && cd ~/pylmmnn-main
#   mkdir -p logs && sbatch simulations/s3_factorial/jhpce/package_check.sbatch
#SBATCH --job-name=pkg-check
#SBATCH --partition=shared
#SBATCH --array=0-39
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/pkgcheck_%A_%a.out
source simulations/s3_factorial/jhpce/common.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -c "import lmmnn; print('lmmnn from', lmmnn.__file__)"
python $S3/package_check.py --cells grid_m4_q100 --reps 40 --B 200 --nshards 40 --warm

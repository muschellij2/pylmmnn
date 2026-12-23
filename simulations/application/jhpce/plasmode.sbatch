#!/bin/bash
# NHANES application plasmode cell: one dataset per array task (1 LMMNN fit, B = 100
# bootstrap refits, 5 x 31 cross-fit fits). Local test (2 datasets, Dec 23): 53 min and
# 3.6 GB peak per dataset, so about 180 core-hours for 200 datasets. Submit from the repo root of its own clone:
#   sbatch --array=0-199%200 simulations/application/jhpce/plasmode.sbatch <DATA_DIR>
# DATA_DIR holds person_day.csv and plasmode_truth.npz (from prep.py and fit.py);
# results go to DATA_DIR/plasmode/<rep>.json. Resubmitting resumes (finished reps are skipped).
#SBATCH --job-name=nhanes-plasmode
#SBATCH --partition=shared
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/plasmode_%A_%a.out
DATA=${1:?data directory with person_day.csv and plasmode_truth.npz}
source simulations/s3_factorial/jhpce/common.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python simulations/application/plasmode.py --data "$DATA/person_day.csv" \
  --truth "$DATA/plasmode_truth.npz" --out "$DATA/plasmode"

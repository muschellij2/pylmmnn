#!/bin/bash
# S11, one part per submission: sbatch --array=0-<N-1>%250 s11.sbatch <part> <N>
# Submit from its own clone, e.g. ~/pylmmnn-s11 (this script puts its own repo first on PYTHONPATH).
# Resubmitting the same command resumes (finished datasets are skipped).
#
#   part  shards N  per shard            core-hours   --time
#   r      200      24 GLMM datasets       ~120        default
#   a     1000      1 dataset, 101+ fits   ~800        default
#   b      300      2 datasets             ~210        default
#   c       30      1 large fit            ~10         default
#   d       50      1 dataset, 1000 fits   ~110        --time=16:00:00
#   e       25      4 datasets x 10 fits   ~3          default
#   g      800      1 dataset, 101-201 fits ~350       default
#SBATCH --job-name=s11
#SBATCH --partition=shared
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/s11_%x_%A_%a.out
PART=${1:?part (r a b c d e g h)}
N=${2:?number of shards}
source simulations/s3_factorial/jhpce/common.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python simulations/s11_precedents/run.py --part "$PART" --nshards "$N"

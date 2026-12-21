#!/bin/bash
# One-time setup on a JHPCE compute node (srun --pty --mem=8G bash), from the
# copied repo root:  bash simulations/s3_factorial/jhpce/setup.sh
# Creates env lmmnn-s3 (separate from the older lmmnn-sim env, which pinned an
# older checkout). The package is installed editable from the copied repo, which
# must be at main 44c7ccf or later (variance_summary, families, LMMNNWarning).
set -euo pipefail
module load conda            # adjust if JHPCE names its conda module differently
conda create -y -n lmmnn-s3 python=3.11
conda activate lmmnn-s3
export PYTHONNOUSERSITE=1
pip install "tensorflow>=2.16,<2.17" "gpboost==1.8.0" -e ".[test]"
python -c "import lmmnn, gpboost, tensorflow as tf; from lmmnn import LMMNNWarning; print('lmmnn ok, tf', tf.__version__, 'gpboost', gpboost.__version__)"

#!/bin/bash
# One-time setup on a JHPCE compute node (srun --pty --mem=8G bash), from the
# copied repo root:  bash simulations/icc_bootstrap/jhpce/setup.sh
set -euo pipefail
module load conda            # adjust if JHPCE names its conda module differently
conda create -y -n lmmnn-sim python=3.11
conda activate lmmnn-sim
export PYTHONNOUSERSITE=1
pip install "tensorflow>=2.16,<2.17" -e ".[test]"
python -c "import lmmnn, tensorflow as tf; print('lmmnn ok, tf', tf.__version__)"

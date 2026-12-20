# sourced by the sbatch scripts
module load conda
conda activate lmmnn-s3
export PYTHONNOUSERSITE=1 TF_CPP_MIN_LOG_LEVEL=3 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR}"
S3=simulations/s3_factorial
# cells of the S2 remedy run (also part of S3; run once, with B = 200)
S2_CELLS="grid_m4_q100 unbal actigraphy"
# every other S3 cell
S3_CELLS=$(python -c "import sys; sys.path.insert(0, '$S3'); import design; \
print(' '.join(c for c in design.cells() if c not in '$S2_CELLS'.split()))")

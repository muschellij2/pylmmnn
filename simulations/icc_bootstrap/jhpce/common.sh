# sourced by the sbatch scripts
module load conda
conda activate lmmnn-sim
export PYTHONNOUSERSITE=1 TF_CPP_MIN_LOG_LEVEL=3 OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR}"
RUN="python simulations/icc_bootstrap/run_sim.py"

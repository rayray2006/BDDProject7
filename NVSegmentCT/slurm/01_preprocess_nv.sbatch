#!/bin/bash
#SBATCH --job-name=nv_prep_2_1
#SBATCH --account=jhu159
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/01_prep_v2_%j.out
#SBATCH --error=logs/01_prep_v2_%j.err

set -euo pipefail
mkdir -p logs

module purge
source $HOME/bdd_env/bin/activate

# Prevent OpenMP/MKL oversubscription across ProcessPoolExecutor workers
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "Running Section 2.1 Preprocessing on $(hostname) | Job ID: ${SLURM_JOB_ID}"

RAW_DIR="${HOME}/nvsegmentct/data"
LUSTRE_ROOT="/expanse/lustre/scratch/${USER}/temp_project/segrap_nv_project"

python -u -m src.preprocess_nv \
    --raw-dir "${RAW_DIR}" \
    --out-dir "${LUSTRE_ROOT}/preprocessed_v2" \
    --manifest-dir "${LUSTRE_ROOT}/manifests_v2" \
    --workers 8
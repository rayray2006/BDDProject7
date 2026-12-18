#!/bin/bash
#SBATCH --job-name=nv_prepN5
#SBATCH --account=jhu159
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/01_prep_A_N5_%j.out
#SBATCH --error=logs/01_prep_A_N5_%j.err

set -euo pipefail
mkdir -p logs

module purge
export PATH="$HOME/bdd_py310/bin:$PATH"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

RAW_DIR="${HOME}/nvsegmentct/data"
LUSTRE_ROOT="/expanse/lustre/scratch/${USER}/temp_project/segrap_nv_project"

python -u -m src.preprocess_nv \
    --raw-dir "${RAW_DIR}" \
    --out-dir "${LUSTRE_ROOT}/preprocessed_v2" \
    --manifest-dir "${LUSTRE_ROOT}/manifests_v2" \
    --subject-ids 0023 0070 0085 0089 0099 \
    --workers 5
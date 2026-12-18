#!/bin/bash
#SBATCH --job-name=nv_prep_120
#SBATCH --account=jhu159
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/01_prep_120_%j.out
#SBATCH --error=logs/01_prep_120_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mjung19@jh.edu

set -euo pipefail
mkdir -p logs

module purge
export PATH="$HOME/bdd_py310/bin:$PATH"

RAW_DIR="/expanse/lustre/projects/jhu159/rmundra/SegRap2023_Training_Set_120cases"
LUSTRE_ROOT="/expanse/lustre/scratch/${USER}/temp_project/segrap_nv_project"
OUT_DIR="${LUSTRE_ROOT}/preprocessed_v2"
MANIFEST_DIR="${LUSTRE_ROOT}/manifests"

echo "Preprocessing all 120 SegRap2023 subjects on $(hostname) | Job ID: ${SLURM_JOB_ID}"

python -u -m src.preprocess_nv \
    --raw-dir "${RAW_DIR}" \
    --out-dir "${OUT_DIR}" \
    --manifest-dir "${MANIFEST_DIR}" \
    --workers 8
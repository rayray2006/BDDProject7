#!/bin/bash
#SBATCH --job-name=nv_zeroshot_val20
#SBATCH --account=jhu159
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/01c_zeroshot_val20_%j.out
#SBATCH --error=logs/01c_zeroshot_val20_%j.err

set -euo pipefail
mkdir -p logs

module purge
export PATH="$HOME/bdd_py310/bin:$PATH"

echo "Running Official Section 3.3.1 Validation Baseline (20 subjects) on $(hostname) | Job ID: ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Update RAW_DIR if the full dataset is stored on Lustre instead of ~/nvsegmentct/data
RAW_DIR="${HOME}/nvsegmentct/data"
CKPT="/expanse/lustre/scratch/${USER}/temp_project/segrap_nv_project/pretrained_weights/models/model.pt"
OUT_DIR="${HOME}/nvsegmentct/results_aim1/zero_shot_baseline"

python -u -m src.eval_zeroshot \
    --raw-dir "${RAW_DIR}" \
    --checkpoint "${CKPT}" \
    --output-dir "${OUT_DIR}" \
    --patch-size 128 \
    --sw-batch-size 1 \
    --overlap 0.5
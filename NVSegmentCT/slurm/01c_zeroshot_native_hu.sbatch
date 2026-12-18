#!/bin/bash
#SBATCH --job-name=nv_zs_native_hu
#SBATCH --account=jhu159
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/01c_zs_native_hu_%j.out
#SBATCH --error=logs/01c_zs_native_hu_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mjung19@jh.edu

set -euo pipefail
mkdir -p logs

module purge
export PATH="$HOME/bdd_py310/bin:$PATH"

echo "Running Native HU [-963.8, 1053.7] Zero-Shot Check (20 Val Subjects) on $(hostname) | Job ID: ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

RAW_DIR="/expanse/lustre/projects/jhu159/rmundra/SegRap2023_Training_Set_120cases"
CKPT="/expanse/lustre/scratch/${USER}/temp_project/segrap_nv_project/pretrained_weights/models/model.pt"
OUT_DIR="${HOME}/nvsegmentct/results_aim1/zero_shot_native_hu"

python -u -m src.eval_zeroshot \
    --raw-dir "${RAW_DIR}" \
    --checkpoint "${CKPT}" \
    --output-dir "${OUT_DIR}" \
    --hu-min -963.8 \
    --hu-max 1053.7 \
    --patch-size 128 \
    --sw-batch-size 1 \
    --overlap 0.5

sbatch slurm/01c_zeroshot_native_hu.sbatch
squeue -u $USER
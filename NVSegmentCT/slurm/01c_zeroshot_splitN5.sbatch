#!/bin/bash
#SBATCH --job-name=nv_zs_N5
#SBATCH --account=jhu159
#SBATCH --partition=gpu-debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --time=00:25:00
#SBATCH --output=logs/01c_zs_A_N5_%j.out
#SBATCH --error=logs/01c_zs_A_N5_%j.err

set -euo pipefail
mkdir -p logs

module purge
export PATH="$HOME/bdd_py310/bin:$PATH"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

RAW_DIR="${HOME}/nvsegmentct/data"
CKPT="/expanse/lustre/scratch/${USER}/temp_project/segrap_nv_project/pretrained_weights/models/model.pt"
OUT_DIR="${HOME}/nvsegmentct/results_aim1/zero_shot_splitA_N5_pilot"

python -u -m src.eval_zeroshot \
    --raw-dir "${RAW_DIR}" \
    --checkpoint "${CKPT}" \
    --output-dir "${OUT_DIR}" \
    --subject-ids 0023 0070 0085 0089 0099 \
    --patch-size 128 \
    --sw-batch-size 1 \
    --overlap 0.5
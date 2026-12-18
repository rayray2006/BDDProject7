#!/bin/bash
#SBATCH --job-name=nv_aim1_N5
#SBATCH --account=jhu159
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --time=10:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/02_aim1_N5_%A_%a.out
#SBATCH --error=logs/02_aim1_N5_%A_%a.err

set -euo pipefail
mkdir -p logs

module purge
export PATH="$HOME/bdd_py310/bin:$PATH"

SPLITS=("A" "B" "C")
SPLIT="${SPLITS[$SLURM_ARRAY_TASK_ID]}"

LUSTRE_ROOT="/expanse/lustre/scratch/${USER}/temp_project/segrap_nv_project"
PREP_DIR="${LUSTRE_ROOT}/preprocessed_v2"
MANIFEST_DIR="${LUSTRE_ROOT}/manifests"
CKPT="${LUSTRE_ROOT}/pretrained_weights/models/model.pt"
OUT_DIR="${LUSTRE_ROOT}/checkpoints_aim1/N5_split${SPLIT}"
ZS_SUMMARY="${HOME}/nvsegmentct/results_aim1/zero_shot_baseline/zeroshot_summary.json"

echo "=== Aim I NV-Segment-CT Fine-Tuning | N=5 Split ${SPLIT} | $(hostname) | Job ${SLURM_JOB_ID} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

cd "${HOME}/nvsegmentct"

python -u -m src.train_aim1_nv \
    --train-manifest "${MANIFEST_DIR}/aim1_split${SPLIT}_N5.json" \
    --val-manifest "${MANIFEST_DIR}/val_manifest.json" \
    --preprocessed-dir "${PREP_DIR}" \
    --pretrained-ckpt "${CKPT}" \
    --categories-json "configs/segrap_class_categories.json" \
    --zeroshot-summary "${ZS_SUMMARY}" \
    --output-dir "${OUT_DIR}" \
    --epochs 50 \
    --patch-size 128 \
    --patches-per-volume 4 \
    --grad-accum-steps 2 \
    --lr-base 1e-4 \
    --lr-type-c 3e-4 \
    --type-a-l2-lambda 1.0 \
    --small-weight 3.0 \
    --ood-weight 2.0 \
    --val-overlap 0.25 \
    --val-every 1 \
    --num-workers 4 \
    --seed 42
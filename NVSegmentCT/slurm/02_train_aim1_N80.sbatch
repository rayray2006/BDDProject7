#!/bin/bash
#SBATCH --job-name=nv_aim1_N80
#SBATCH --account=jhu159
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --gpus=1
#SBATCH --time=15:00:00
#SBATCH --output=logs/02_aim1_N80_%j.out
#SBATCH --error=logs/02_aim1_N80_%j.err

set -euo pipefail
mkdir -p logs

module purge
export PATH="$HOME/bdd_py310/bin:$PATH"

LUSTRE_ROOT="/expanse/lustre/scratch/${USER}/temp_project/segrap_nv_project"
PREP_DIR="${LUSTRE_ROOT}/preprocessed_v2"
MANIFEST_DIR="${LUSTRE_ROOT}/manifests"
CKPT="${LUSTRE_ROOT}/pretrained_weights/models/model.pt"
OUT_DIR="${LUSTRE_ROOT}/checkpoints_aim1/N80_splitA"
ZS_SUMMARY="${HOME}/nvsegmentct/results_aim1/zero_shot_baseline/zeroshot_summary.json"

echo "=== Aim I NV-Segment-CT Fine-Tuning | N=80 | $(hostname) | Job ${SLURM_JOB_ID} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

cd "${HOME}/nvsegmentct"

python -u -m src.train_aim1_nv \
    --train-manifest "${MANIFEST_DIR}/aim1_splitA_N80.json" \
    --val-manifest "${MANIFEST_DIR}/val_manifest.json" \
    --preprocessed-dir "${PREP_DIR}" \
    --pretrained-ckpt "${CKPT}" \
    --categories-json "configs/segrap_class_categories.json" \
    --zeroshot-summary "${ZS_SUMMARY}" \
    --output-dir "${OUT_DIR}" \
    --epochs 50 \
    --patch-size 128 \
    --patches-per-volume 2 \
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
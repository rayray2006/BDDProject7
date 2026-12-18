#!/bin/bash
#SBATCH --job-name=segrap_cat_N80
#SBATCH --account=jhu159
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --output=logs/01b_cat_N80_%j.out
#SBATCH --error=logs/01b_cat_N80_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mjung19@jh.edu

set -euo pipefail
mkdir -p logs configs results_aim1

module purge
export PATH="$HOME/bdd_py310/bin:$PATH"

echo "Running Section 2.2 Categorization on $(hostname) | Job ID: ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -u -m src.categorize_classes \
    --raw-dir /expanse/lustre/projects/jhu159/rmundra/SegRap2023_Training_Set_120cases \
    --patch-size 128 \
    --sw-batch-size 2 \
    --out-json configs/segrap_class_categories.json \
    --out-csv results_aim1/section2_2_class_categorization.csv
#!/usr/bin/env bash
# CPU job (no GPU): does a trained model put left/right organs on the wrong side? Reads the test
# predictions evaluate.py already wrote and writes lr_check.csv next to them. Submit from the repo root:
#
#   sbatch -A $EXPANSE_PROJECT scripts/expanse/lr_check.sbatch 110 nnUNetTrainerNoVal_250epochs
#
#SBATCH --job-name=nnunet-lrcheck
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --constraint=lustre
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
DATASET_ID="${1:?usage: lr_check.sbatch DATASET_ID [TRAINER]}"
TRAINER="${2:-nnUNetTrainerNoVal_250epochs}"
source scripts/expanse/env.sh
activate_env
python -m src.lr_check "$DATASET_ID" -tr "$TRAINER" -np 4

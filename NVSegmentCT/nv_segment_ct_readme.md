# NV-Segment-CT Fine-Tuning Pipeline (SegRap2023)

This directory contains the modular preprocessing, zero-shot evaluation, fine-tuning, and analysis pipeline for adapting **NV-Segment-CT (VISTA3D)** to the **SegRap2023** head-and-neck CT dataset (45 Organs-at-Risk [OARs] and 2 Gross Tumor Volumes [GTVs]) on the **SDSC Expanse** cluster.

---

## Repository Structure

```text
NV-Segment-CT/
├── README.md                  # Setup and execution instructions
├── requirements.txt           # Python dependencies
├── .gitignore                 # Excludes raw CT data, weights, checkpoints, and logs
├── configs/                   # Class mapping & Type A/B/C categorization JSONs
│   ├── class_mapping.json
│   └── segrap_class_categories.json
├── manifests/                 # Preprocessing audits, fixed Val/Test lists, and Aim I/II split JSONs
├── slurm/                     # SDSC Expanse SLURM (.sbatch) job scripts
│   ├── 01_preprocess_nv.sbatch
│   ├── 01b_categorize_classes.sbatch
│   ├── 01c_zeroshot_baseline.sbatch
│   ├── 02_train_aim1.sbatch
│   ├── 03_train_aim2.sbatch
│   └── 04_eval_aim3.sbatch
└── src/                       # Modular Python package (executed via `python -m src.<module>`)
    ├── config.py              # Expanse Lustre & node-local NVMe path resolution
    ├── preprocess_nv.py       # RAS reorientation, 1.5 mm isotropic resampling, & bit-packed binary masks
    ├── categorize_classes.py  # Type A / B / C OAR categorization against VISTA3D priors
    ├── eval_zeroshot.py       # Zero-shot baseline (auto & interactive branches) + frozen-branch check
    ├── model_factory.py       # VISTA3D weight loading & embedding initialization
    ├── train_aim1.py          # Aim I: Dense patient-level scarcity fine-tuning
    ├── train_aim2.py          # Aim II: Sparse distributed OAR fine-tuning
    ├── evaluate_aim3.py       # Aim III: Unified sliding-window inference & metrics (DSC, HD95)
    └── analysis/              # Post-hoc audit & plotting scripts
```

---

## 1. Environment Setup (SDSC Expanse)

Run the following setup steps on an **Expanse login node** (`login01.expanse.sdsc.edu` or `login02.expanse.sdsc.edu`):

```bash
# 1. Create and activate the virtual environment (or activate your existing bdd_env)
python3 -m venv $HOME/bdd_env
source $HOME/bdd_env/bin/activate

# 2. Navigate to the NV-Segment-CT directory and install dependencies
cd ~/nvsegmentct
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. Data & Pretrained Weights Setup

Large datasets, preprocessed tensors, and model weights are stored on **Expanse Lustre scratch** rather than in GitHub:
*   **Lustre Workspace:** `/expanse/lustre/scratch/$USER/temp_project/segrap_nv_project/`
*   **Raw Data:** Place the unzipped `segrap_XXXX` patient folders in `~/nvsegmentct/data/` (or set the `SEGRAP_RAW_DIR` environment variable to point to your Lustre raw data directory).

### Download Pretrained NV-Segment-CT / VISTA3D Weights
Download the official checkpoint (`model.pt`, ~872 MB) once on the login node so compute nodes can read it locally without internet overhead:

```bash
source $HOME/bdd_env/bin/activate
python -c "
import os
from huggingface_hub import hf_hub_download

dest = f'/expanse/lustre/scratch/{os.environ[\"USER\"]}/temp_project/segrap_nv_project/pretrained_weights'
hf_hub_download(
    repo_id='MONAI/vista3d_bundle',
    filename='models/model.pt',
    local_dir=dest
)
print('Downloaded model.pt to:', dest)
"
```

---

## 3. Running the Pipeline via SLURM

> **Note:** Never run heavy preprocessing, training, or inference directly on the Expanse login node. Always submit jobs via `sbatch` from the root `NV-Segment-CT` directory so Python resolves `src.*` modules cleanly.

### Step 1: Preprocessing & Manifest Generation
Reorients CT volumes to RAS, resamples to 1.5 mm isotropic spacing, stores the 45 OARs + 2 GTVs as bit-packed independent binary masks, and generates the volume fidelity audit:
```bash
sbatch slurm/01_preprocess_nv.sbatch
```

### Step 2: Class Categorization (Type A / B / C)
Evaluates VISTA3D pretrained priors on the training pool to categorize the 45 OARs into Type A (direct match), Type B (nearest-embedding transfer), and Type C (novel structures):
```bash
sbatch slurm/01b_categorize_classes.sbatch
```

### Step 3: Zero-Shot Baseline Evaluation ($N=0$)
Runs zero-shot inference (automatic and interactive branches) on the fixed validation cohort and saves reference prompts for post-fine-tuning frozen-branch verification:
```bash
sbatch slurm/01c_zeroshot_baseline.sbatch
```

### Step 4: Fine-Tuning (Aim I & Aim II)
*   **Aim I (Patient-Level Scarcity):** Trains across nested patient budgets ($N \in \{5, 10, 20, 40, 80\}$) using manifests in `manifests/`:
    ```bash
    sbatch slurm/02_train_aim1.sbatch
    ```
*   **Aim II (Distributed Partial Annotations):** Trains with per-patient masked binary DiceCE loss and annotation-aware patch sampling:
    ```bash
    sbatch slurm/03_train_aim2.sbatch
    ```

### Step 5: Unified Evaluation & Analysis (Aim III)
Computes test-set DSC and HD95 metrics and generates summary plots/CSVs:
```bash
sbatch slurm/04_eval_aim3.sbatch
```

---

## 4. Monitoring & Troubleshooting

*   **Check job status:** `squeue -u $USER`
*   **Stream live job logs:** `tail -f logs/<job_log_name>.out`
*   **Verify environment & paths on login node (quick import test):**
    ```bash
    source $HOME/bdd_env/bin/activate
    python -c "from src.config import PRETRAINED_WEIGHTS_PATH, RAW_DATA_DIR; print('Weights exist:', PRETRAINED_WEIGHTS_PATH.exists(), '| Raw dir:', RAW_DATA_DIR)"
    ```
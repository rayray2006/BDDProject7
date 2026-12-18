# ==============================================================================
# NV-Segment-CT (.gitignore)
# Excludes raw/preprocessed medical imaging data, model weights, cluster logs,
# and local environment artifacts.
# ==============================================================================

# --- Raw & Preprocessed Medical Imaging Data ---
data/
raw_segrap/
preprocessed_2ch/
preprocessed_v2/
*.nii
*.nii.gz
*.npy
*.npz
*.h5
*.hdf5

# --- Pretrained Weights & Training Checkpoints ---
pretrained_weights/
checkpoints/
*.pt
*.pth
*.ckpt
*.safetensors

# --- SLURM & Cluster Logs ---
logs/
slurm-*.out
*.out
*.err

# --- Python Cache & Virtual Environments ---
__pycache__/
*.py[cod]
*$py.class
*.egg-info/
.pytest_cache/
.ipynb_checkpoints/
venv/
.venv/
bdd_env/
bdd_py310/

# --- OS & Editor Artifacts ---
.DS_Store
Thumbs.db
.vscode/
.idea/
*.swp
*.swo
*~
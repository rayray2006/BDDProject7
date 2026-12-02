# Running the first nnU-Net tests on SDSC Expanse

These scripts run the first Experiment 1 tests (the 5- and 10-patient models) on Expanse's V100 GPUs.
Everything is submitted from the repo root on an Expanse login node.

## Before the first login

1. Enroll in Expanse 2FA at https://passive.sdsc.edu ("Login using Globus", then pick **ACCESS CI**,
   then "Manage 2FA"). Then log in: `ssh <username>@login.expanse.sdsc.edu` (ACCESS password, then the 6-digit code).
   If 2FA enrollment is down, the web portal (https://portal.expanse.sdsc.edu → "expanse Shell Access") works too.
2. Our project is `jhu159` (already set in `scripts/expanse/env.sh`). `expanse-client user -r expanse_gpu` shows GPU hours left.

## One-time setup (login node)

```bash
cd /expanse/lustre/projects/jhu159/$USER
git clone -b nnunet-pipeline https://github.com/rayray2006/BDDProject7.git && cd BDDProject7
export EXPANSE_PROJECT=jhu159
bash scripts/expanse/setup_env.sh        # Miniforge + Python 3.12 + PyTorch + requirements.txt
```

### Raw data (19 GB, once)

The 120 raw cases are copied from the shared Drive with rclone (installed into the env:
`conda install -c conda-forge rclone`). Make a read-only Drive remote called `gdrive` once:

1. On your own computer (needs a browser): `rclone authorize "drive" "eyJzY29wZSI6ImRyaXZlLnJlYWRvbmx5In0"`
   and sign in with the Google account that sees *Biomedical Data Design*. Copy the code it prints.
2. On Expanse: `rclone config` → `n`, name `gdrive`, storage `drive`, client id/secret empty, scope `2`
   (read-only), no advanced config, "use web browser" `n`, then paste the code at `config_token>`.

Then `sbatch -A $EXPANSE_PROJECT scripts/expanse/fetch_data.sbatch` copies everything to
`$WORK/SegRap2023_Training_Set_120cases/` (about 4 hours; rclone's shared Drive client is rate-limited).
Tumour masks (GTVp, GTVnd) are copied but ignored by `prepare_dataset.py`: only the 45 organs are labels.

## First tests, in order

| Step | Command | Cost |
|------|---------|------|
| 1. GPU check | `sbatch -A $EXPANSE_PROJECT scripts/expanse/check_gpu.sbatch` | ~0.2 GPU h |
| 2. Split + convert + preprocess the 5- and 10-patient subsets | `sbatch -A $EXPANSE_PROJECT scripts/expanse/prepare.sbatch` | CPU hours only |
| 3. Timing test (5 epochs + test prediction) | `sbatch -A $EXPANSE_PROJECT --time=03:00:00 scripts/expanse/train.sbatch 110 nnUNetTrainerNoVal_5epochs` | 1–3 GPU h |
| 4. 5-patient model, 250 epochs | `sbatch -A $EXPANSE_PROJECT scripts/expanse/train.sbatch 110` | ~5 GPU h training (69.5 s/epoch) + test prediction |
| 5. 10-patient model, 250 epochs | `sbatch -A $EXPANSE_PROJECT scripts/expanse/train.sbatch 111` | same as step 4 |

Dataset IDs come from `splits/segrap_exp1.json` (written by step 2; commit it). With the default split,
110 = 5 patients and 111 = 10 patients for repeat 0. Check the `dataset_name` lines in the file if in doubt.

Each training job ends by predicting the 20 shared test cases and writing
`nnUNet_results/<dataset>/predictions/<model>_folds_all/dice.csv` (Dice, IoU, HD95, missed organs).

Two departures from plain nnU-Net, both because SegRap scans are 1024 x 1024 with 45 organs:

- The trainers are `nnUNetTrainerNoVal_*` (in `nnunet_trainers/`, found through `nnUNet_extTrainer`, which
  `src/config.py` sets). Training is unchanged; they skip nnU-Net's end-of-training validation, which with
  fold `all` re-predicts the training cases and ran out of memory in the first timing test.
- Test prediction runs `src/evaluate.py --low-memory`: one case at a time, network on the GPU, logits summed
  in RAM. Same settings as `nnUNetv2_predict` (mirroring TTA, Gaussian sliding window, step 0.5). The
  logits are then resized back to the original grid one organ channel at a time with a running argmax
  (nnU-Net resizes all 46 channels at once in float64, ~60 GB per scan); the segmentation is identical.

If training finished but test prediction did not, predict on its own (cases already done are skipped):
`sbatch -A $EXPANSE_PROJECT --time=04:00:00 scripts/expanse/predict.sbatch 110 nnUNetTrainerNoVal_5epochs`.

**Left/right check** (CPU only, a few minutes): `lr_check.sbatch` reads a model's test predictions and
reports, for every left/right organ pair, how often the model puts it on the wrong side (`lr_check.csv`
next to the predictions). nnU-Net's default mirroring swaps the two sides, so train SegRap with the
`nnUNetTrainerNoVal_NoMirroring_250epochs` trainer, which turns mirroring off in training and at test time:
`sbatch -A $EXPANSE_PROJECT scripts/expanse/lr_check.sbatch 110 nnUNetTrainerNoVal_250epochs`.

## Useful commands

```bash
squeue -u $USER                          # your queued/running jobs
tail -f logs/nnunet-train-<jobid>.out    # follow a job's output
scancel <jobid>                          # stop a job
expanse-client user -r expanse           # projects and usage (see expanse-client resource for names)
```

If a training job hits its time limit, submit the same command again: it resumes from the last checkpoint
(saved every 50 epochs).

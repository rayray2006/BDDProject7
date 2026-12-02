# Experiment 1 pilot results (nnU-Net, 5 and 10 training patients)

Test-set results for three nnU-Net models, all scored on the same 20 held-out SegRap patients
(split from `src/make_splits.py`, seed 0; not the proposal's stratified Splits A–C).

| Model | Dataset | Trainer | Expanse job | Mean Dice |
| --- | --- | --- | --- | --- |
| 5 patients, default (mirroring on) | 110 | `nnUNetTrainerNoVal_250epochs` | 55942545 | 0.591 |
| 5 patients, mirroring off | 110 | `nnUNetTrainerNoVal_NoMirroring_250epochs` | 55965941 | 0.834 |
| 10 patients, mirroring off | 111 | `nnUNetTrainerNoVal_NoMirroring_250epochs` | 55995603 | 0.859 |

Column suffixes in the CSVs: `110m` = 5 patients with mirroring on, `110` = 5 patients with mirroring off,
`111` = 10 patients with mirroring off.

- `experiment1_organs.csv`: per organ, for each model, mean Dice over the 20 test patients, HD95
  median and mean (mm), and the number of test patients where the organ was missed (`missed`) or predicted
  but absent (`fp`). Taken from each model's `dice.csv` on Expanse.
- `experiment1_patients.csv`: each test patient's mean Dice over the 45 organs, per model (from
  nnU-Net's `summary.json`).
- `organ_volumes_median.csv`: each organ's median volume over all 120 SegRap patients, at the original
  resolution.
- `figures/`: slide figures (16:9 PNG). Redraw them with `../.venv/bin/python make_figures.py`.

The write-up for slides is the Claude Doc "nnU-Net Pilot Results (Experiment 1)".

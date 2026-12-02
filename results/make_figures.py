"""Slide figures for the Experiment 1 pilot (nnU-Net, 5 and 10 training patients).

Reads experiment1_organs.csv, experiment1_patients.csv and organ_volumes_median.csv; writes PNGs (16:9,
white background) to figures/.   Run:  ../.venv/bin/python make_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
GRAY = "#a9a8a2"          # default nnU-Net (mirroring on): the broken baseline
BLUE, ORANGE = "#2a78d6", "#eb6834"   # 5 patients / 10 patients, mirroring off
plt.rcParams.update({
    "font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True, "savefig.dpi": 200,
    "savefig.bbox": "tight", "savefig.facecolor": "white", "text.color": INK,
})

o = pd.read_csv(HERE / "experiment1_organs.csv")
p = pd.read_csv(HERE / "experiment1_patients.csv")
vol = pd.read_csv(HERE / "organ_volumes_median.csv", index_col="organ").median_volume_cm3
o["volume"] = o.organ.map(vol)
paired = o.organ.str.endswith(("_L", "_R"))


def title(ax, text, sub=None):
    ax.set_title(text, loc="left", fontsize=20, fontweight="bold", color=INK, pad=28 if sub else 12)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=14, color=INK2, va="bottom")


# 1. Headline: mean Dice per model, with each test patient as a dot ---------------------------------
fig, ax = plt.subplots(figsize=(12, 6.75))
models = [("dice_110m", "5 patients\ndefault nnU-Net", GRAY), ("dice_110", "5 patients\nmirroring off", BLUE),
          ("dice_111", "10 patients\nmirroring off", ORANGE)]
rng = np.random.default_rng(1)
for i, (col, label, color) in enumerate(models):
    ax.bar(i, p[col].mean(), width=0.56, color=color, alpha=0.9, zorder=2)
    ax.scatter(i + rng.uniform(-0.15, 0.15, len(p)), p[col], s=36, color="white", edgecolor=INK2,
               linewidth=1, zorder=3)
    ax.text(i, 0.04, f"{p[col].mean():.3f}", ha="center", va="bottom", fontsize=22,
            fontweight="bold", color=INK if color == GRAY else "white")
ax.set_xticks(range(3), [m[1] for m in models])
ax.set_ylim(0, 1)
ax.set_ylabel("Mean Dice over 45 organs")
ax.grid(axis="x", visible=False)
title(ax, "nnU-Net test Dice, 20 held-out patients", "Bars: mean over patients. Dots: one test patient each.")
fig.savefig(OUT / "fig1_headline_dice.png")
plt.close(fig)

# 2. Per-patient change from 5 to 10 training patients ------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6.75))
for _, r in p.iterrows():
    ax.plot([0, 1], [r.dice_110, r.dice_111], color=MUTED, linewidth=1.5, zorder=1)
ax.scatter(np.zeros(len(p)), p.dice_110, s=70, color=BLUE, edgecolor="white", linewidth=2, zorder=2)
ax.scatter(np.ones(len(p)), p.dice_111, s=70, color=ORANGE, edgecolor="white", linewidth=2, zorder=2)
for x, col, color in ((0, "dice_110", BLUE), (1, "dice_111", ORANGE)):
    ax.text(x + (-0.06 if x == 0 else 0.06), p[col].mean(), f"mean {p[col].mean():.3f}",
            ha="right" if x == 0 else "left", va="center", fontsize=15, color=INK)
ax.set_xticks([0, 1], ["5 training patients", "10 training patients"])
ax.set_xlim(-0.45, 1.45)
ax.set_ylabel("Patient's mean Dice over 45 organs")
ax.grid(axis="x", visible=False)
d = p.dice_111 - p.dice_110
title(ax, "Every test patient improved with 10 training patients",
      f"20 of 20 patients up; mean +{d.mean():.3f} Dice (95% CI +0.021 to +0.031; Wilcoxon p < 0.001). Mirroring off in both.")
fig.savefig(OUT / "fig2_patients_5_vs_10.png")
plt.close(fig)

# 3. The left/right problem: paired vs midline organs, mirroring on vs off ---------------------------
fig, ax = plt.subplots(figsize=(12, 6.75))
groups = [("Left/right organs\n(32 organs, 16 pairs)", paired), ("Midline organs\n(13 organs)", ~paired)]
w = 0.34
for i, (label, mask) in enumerate(groups):
    for j, (col, name, color) in enumerate([("dice_110m", "Mirroring on (nnU-Net default)", GRAY),
                                            ("dice_110", "Mirroring off", BLUE)]):
        v = o.loc[mask, col].mean()
        ax.bar(i + (j - 0.5) * (w + 0.02), v, width=w, color=color, label=name if i == 0 else None, zorder=2)
        ax.text(i + (j - 0.5) * (w + 0.02), v + 0.02, f"{v:.2f}", ha="center", fontsize=17,
                fontweight="bold", color=INK)
ax.set_xticks(range(2), [g[0] for g in groups])
ax.set_ylim(0, 1)
ax.set_ylabel("Mean Dice (5 training patients)")
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.14), fontsize=14)
title(ax, "Mirroring swapped left and right organs",
      "Flipped training scans keep their L/R labels, so the model can't learn which side is which.")
fig.savefig(OUT / "fig3_left_right_mirroring.png")
plt.close(fig)

# 4. Per-organ Dice, 5 vs 10 training patients (two panels) ------------------------------------------
s = o.sort_values("dice_111").reset_index(drop=True)
halves = [s.iloc[:23], s.iloc[23:]]
fig, axes = plt.subplots(1, 2, figsize=(16, 9), sharex=True)
for ax, h in zip(axes, halves):
    y = np.arange(len(h))
    ax.hlines(y, h.dice_110, h.dice_111, color=MUTED, linewidth=2, zorder=1)
    ax.scatter(h.dice_110, y, s=60, color=BLUE, edgecolor="white", linewidth=1.5, zorder=2, label="5 patients")
    ax.scatter(h.dice_111, y, s=60, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=2, label="10 patients")
    ax.set_yticks(y, h.organ, fontsize=12)
    ax.set_xlim(0.55, 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Test Dice (mean over 20 patients)")
axes[0].legend(frameon=False, loc="lower right", fontsize=13)
fig.suptitle("Dice per organ, 5 vs 10 training patients (mirroring off)", x=0.01, y=0.985, ha="left",
             va="top", fontsize=20, fontweight="bold")
fig.text(0.01, 0.938, va="top", s= "Sorted by 10-patient Dice. 44 of 45 organs improved; largest gains in hippocampus, chiasm and "
         "left middle ear.", fontsize=14, color=INK2)
fig.subplots_adjust(top=0.89, bottom=0.08, left=0.11, right=0.98, wspace=0.42)
fig.savefig(OUT / "fig4_per_organ_dice.png")
plt.close(fig)

# 5. Dice against organ size ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6.75))
ax.scatter(o.volume, o.dice_111, s=60, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=2)
ax.set_xscale("log")
for _, r in o.iterrows():
    if r.organ in {"MiddleEar_L", "MiddleEar_R", "Chiasm", "Hippocampus_L", "Pituitary", "Brain",
                   "Lens_L", "OpticNerve_L", "Mandible_L", "Parotid_L"}:
        ax.annotate(r.organ, (r.volume, r.dice_111), xytext=(7, -4), textcoords="offset points", fontsize=12,
                    color=INK2)
cut = o.volume.quantile(1 / 3)
ax.axvline(cut, color=MUTED, linestyle="--", linewidth=1.5)
ax.text(cut * 1.08, 0.985, f"small | large  (33rd percentile, {cut:.1f} cm³)", fontsize=12, color=INK2, va="top")
ax.set_xlabel("Median organ volume across patients (cm³, log scale)")
ax.set_ylabel("Test Dice, 10 training patients")
ax.set_ylim(0.55, 1.0)
small = o.volume < cut
title(ax, "Size alone doesn't explain which organs are hard",
      f"Small organs (15) average {o.dice_111[small].mean():.3f} vs {o.dice_111[~small].mean():.3f} for large (30), "
      "but the weakest (middle ear, chiasm, hippocampus) are mid-sized.")
fig.savefig(OUT / "fig5_dice_vs_volume.png")
plt.close(fig)
print("wrote", sorted(f.name for f in OUT.glob("*.png")))

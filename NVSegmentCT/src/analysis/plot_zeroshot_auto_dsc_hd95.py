from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ORGAN_COLORS = {
    "Brain": "#0072B2",
    "SpinalCord": "#009E73",
    "Thyroid": "#E69F00",
    "Trachea": "#CC79A7",
    "Esophagus": "#D55E00",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Frozen Automatic-Branch Zero-Shot DSC & HD95 (Section 3.3.1)")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path.home() / "nvsegmentct" / "results_aim1" / "zero_shot_splitA_N5_pilot" / "zeroshot_auto_per_volume.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path.home() / "nvsegmentct" / "results_aim1" / "zero_shot_splitA_N5_pilot" / "fig_zeroshot_auto_dsc_hd95.png",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    type_a = df[df["category"] == "Type_A"].copy()

    # Order Type A organs from highest to lowest mean DSC
    order = type_a.groupby("oar_name")["DSC"].mean().sort_values(ascending=False).index.tolist()
    type_a_mean_dsc = type_a["DSC"].mean()
    all45_macro_dsc = df["DSC"].mean()

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # Panel A: Zero-Shot Automatic DSC (Per-Organ Box + Modality Points)
    # ------------------------------------------------------------------
    ax = axes[0]
    dsc_data = [type_a.loc[type_a["oar_name"] == o, "DSC"].dropna().values for o in order]
    bp = ax.boxplot(dsc_data, positions=range(len(order)), widths=0.5, patch_artist=True, showfliers=False)
    for patch, o in zip(bp["boxes"], order):
        patch.set_facecolor(ORGAN_COLORS.get(o, "#999999"))
        patch.set_alpha(0.35)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.8)

    for i, o in enumerate(order):
        sub = type_a[type_a["oar_name"] == o]
        for mod, marker, col, offset in [
            ("ncCT", "o", "#1f77b4", -0.11),
            ("ceCT", "^", "#d62728",  0.11),
        ]:
            vals = sub.loc[sub["modality"] == mod, "DSC"].dropna().values  # use "HD95_mm" in Panel B
            jitter = rng.uniform(-0.06, 0.06, size=len(vals))
            ax.scatter(
                i + offset + jitter, vals,
                marker=marker, color=col,
                s=14, alpha=0.72, edgecolors="white", linewidths=0.3,
                label=mod if i == 0 else None, zorder=3,  # omit label=... in Panel B
            )

    ax.axhline(type_a_mean_dsc, color="#333333", linestyle="--", linewidth=1.2,
               label=f"Type A Mean ({type_a_mean_dsc:.3f})")
    ax.axhline(all45_macro_dsc, color="#888888", linestyle=":", linewidth=1.4,
               label=f"All 45 OARs N=0 ({all45_macro_dsc:.3f})")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=20, ha="right")
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("Dice Similarity Coefficient (DSC)")
    ax.set_title("(A) Zero-Shot Automatic DSC\n(Type A Measured; 40 Type B/C = 0.0)")
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel B: Zero-Shot Automatic HD95 (Log Scale)
    # ------------------------------------------------------------------
    ax = axes[1]
    hd_data = [type_a.loc[type_a["oar_name"] == o, "HD95_mm"].dropna().values for o in order]
    bp2 = ax.boxplot(hd_data, positions=range(len(order)), widths=0.5, patch_artist=True, showfliers=False)
    for patch, o in zip(bp2["boxes"], order):
        patch.set_facecolor(ORGAN_COLORS.get(o, "#999999"))
        patch.set_alpha(0.35)
    for med in bp2["medians"]:
        med.set_color("black")
        med.set_linewidth(1.8)

    for i, o in enumerate(order):
        sub = type_a[type_a["oar_name"] == o]
        for mod, marker, col, offset in [
            ("ncCT", "o", "#1f77b4", -0.11),
            ("ceCT", "^", "#d62728",  0.11),
        ]:
            vals = sub.loc[sub["modality"] == mod, "HD95_mm"].dropna().values
            jitter = rng.uniform(-0.06, 0.06, size=len(vals))
            ax.scatter(
                i + offset + jitter, vals,
                marker=marker, color=col,
                s=14, alpha=0.72, edgecolors="white", linewidths=0.3,
                zorder=3,
            )

    ax.set_yscale("log")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=20, ha="right")
    ax.set_ylabel("95th-Percentile Hausdorff Distance (mm, log scale)")
    ax.set_title("(B) Zero-Shot Automatic HD95 (Type A)\n(Log Scale Exposes Brain FP Outliers)")
    ax.grid(axis="y", which="both", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: Volume-Level DSC vs. HD95 Failure-Mode Scatter
    # ------------------------------------------------------------------
    ax = axes[2]
    for o in order:
        sub = type_a[type_a["oar_name"] == o]
        ax.scatter(sub["DSC"], sub["HD95_mm"], color=ORGAN_COLORS.get(o, "#555555"),
                   s=55, alpha=0.85, edgecolors="white", linewidth=0.5, label=o)

    ax.set_yscale("log")
    ax.set_xlim(0.15, 1.02)
    ax.set_xlabel("Dice Similarity Coefficient (DSC)")
    ax.set_ylabel("HD95 (mm, log scale)")
    ax.set_title("(C) Zero-Shot DSC vs. HD95 Tradeoff\n(Bottom-Right = Ideal Accuracy)")
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)
    ax.grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {args.out}")


if __name__ == "__main__":
    main()
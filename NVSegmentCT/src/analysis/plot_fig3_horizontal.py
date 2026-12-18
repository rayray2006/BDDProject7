#!/usr/bin/env python3
"""
Generates a horizontal version of Figure 3 (Per-Organ Validation DSC: N=5 vs. N=80)
from aim1_val_per_organ_N5_vs_N80.csv.
"""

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
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

OUT_DIR = Path.home() / "nvsegmentct/results_aim1/aim1_val_analysis_N5_N80"
CSV_PATH = OUT_DIR / "aim1_val_per_organ_N5_vs_N80.csv"


def main() -> None:
    org_df = pd.read_csv(CSV_PATH)

    # Order left-to-right: Type A -> Type B -> Type C, descending by N=80 DSC within each type
    type_order = {"A": 0, "B": 1, "C": 2}
    org_df["type_rank"] = org_df["overlap_type"].map(type_order)
    plot_df = (
        org_df.sort_values(["type_rank", "N80_val_dsc"], ascending=[True, False])
        .reset_index(drop=True)
    )

    fig, ax = plt.subplots(figsize=(16.5, 5.6))
    x = np.arange(len(plot_df))

    # Vertical connecting stems
    for i, row in plot_df.iterrows():
        ax.plot(
            [i, i],
            [row["N5_mean_dsc"], row["N80_val_dsc"]],
            color="#bbbbbb",
            lw=1.6,
            zorder=1,
        )

    # Points for N=5 (with subtle SD bars) and N=80
    ax.errorbar(
        x,
        plot_df["N5_mean_dsc"],
        yerr=plot_df["N5_sd_dsc"],
        fmt="o",
        color="#0072B2",
        markersize=5.5,
        elinewidth=1.0,
        capsize=2,
        label="N=5 (Mean ± SD, Splits A–C)",
        zorder=3,
    )
    ax.scatter(
        x,
        plot_df["N80_val_dsc"],
        color="#D55E00",
        s=42,
        label="N=80",
        zorder=4,
    )

    # Subtle background shading & vertical dividers for Type A / B / C
    group_specs = [
        ("A", "Type A (5 Direct)", "#eef5fb"),
        ("B", "Type B (23 Similar)", "#ffffff"),
        ("C", "Type C (17 Novel)", "#fdf3ee"),
    ]
    for t, title, bg in group_specs:
        idxs = plot_df.index[plot_df["overlap_type"] == t]
        x0, x1 = idxs.min() - 0.5, idxs.max() + 0.5
        ax.axvspan(x0, x1, color=bg, alpha=0.65, zorder=0)
        ax.text(
            (x0 + x1) / 2.0,
            1.02,
            title,
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#222222",
        )
        if t in ("A", "B"):
            ax.axvline(x1, color="#444444", ls="--", lw=1.0, alpha=0.7, zorder=2)

    # Compact x-axis labels (* denotes Small OAR)
    xlabels = [
        f"{r['name']}*" if r["size_category"] == "small" else r["name"]
        for _, r in plot_df.iterrows()
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=60, ha="right", fontsize=8.5)
    ax.set_xlim(-0.7, len(plot_df) - 0.3)
    ax.set_ylim(-0.03, 1.09)
    ax.set_ylabel("Validation DSC (Fixed N=20 Cohort)")
    ax.set_title(
        "Per-Organ Validation DSC: N=5 vs. N=80 Across All 45 SegRap2023 OARs (* = Small OAR)",
        pad=14,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    out_png = OUT_DIR / "fig3_per_organ_N5_vs_N80_horizontal.png"
    out_pdf = OUT_DIR / "fig3_per_organ_N5_vs_N80_horizontal.pdf"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_png}\n[Saved] {out_pdf}")


if __name__ == "__main__":
    main()
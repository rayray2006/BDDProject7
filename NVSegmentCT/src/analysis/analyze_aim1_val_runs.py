#!/usr/bin/env python3
"""
Analyzes completed Aim I NV-Segment-CT validation logs (N=0, N=5 Splits A/B/C, N=80).
Generates:
  1. fig1_val_learning_curves.png      - 50-epoch curves (N=5 mean +/- SD vs N=80)
  2. fig2_budget_stratified_scaling.png - N=0 -> N=5 -> N=80 by Type A/B/C & Small/Large
  3. fig3_per_organ_N5_vs_N80.png       - All 45 OARs ranked & grouped by Type A/B/C
  4. aim1_val_summary_N0_N5_N80.csv     - Aggregate table for report/slides
  5. aim1_val_per_organ_N5_vs_N80.csv   - Per-organ validation DSC comparison table
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

USER = os.environ.get("USER", "mjung3")
CKPT_ROOT = Path(f"/expanse/lustre/scratch/{USER}/temp_project/segrap_nv_project/checkpoints_aim1")
REPO_ROOT = Path.home() / "nvsegmentct"
CAT_JSON = REPO_ROOT / "configs/segrap_class_categories.json"
ZS_JSON = REPO_ROOT / "results_aim1/zero_shot_baseline/zeroshot_summary.json"
OUT_DIR = REPO_ROOT / "results_aim1/aim1_val_analysis_N5_N80"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_categories() -> pd.DataFrame:
    with open(CAT_JSON) as f:
        raw = json.load(f)
    items = raw["classes"] if isinstance(raw, dict) and "classes" in raw else raw
    if isinstance(items, dict):
        recs = [{**v, "name": v.get("name", k)} for k, v in items.items()]
    else:
        recs = list(items)
    df = pd.DataFrame(recs)
    return df


def main() -> None:
    cat_df = load_categories()
    with open(ZS_JSON) as f:
        zs = json.load(f)

    # 1. Load epoch curves
    n5_curves = {
        s: pd.read_csv(CKPT_ROOT / f"N5_split{s}/epoch_metrics.csv")
        for s in ("A", "B", "C")
    }
    n80_curve = pd.read_csv(CKPT_ROOT / "N80_splitA/epoch_metrics.csv")

    # 2. Load best per-organ validation CSVs
    n5_org = {
        s: pd.read_csv(CKPT_ROOT / f"N5_split{s}/best_val_per_organ.csv").set_index("oar_name")["val_dsc"]
        for s in ("A", "B", "C")
    }
    n80_org = pd.read_csv(CKPT_ROOT / "N80_splitA/best_val_per_organ.csv").set_index("oar_name")["val_dsc"]

    # Build per-organ comparison table
    org_df = cat_df.copy()
    org_df["N0_val_dsc"] = org_df["name"].map(lambda n: zs["auto_type_a_per_organ_dsc"].get(n, 0.0))
    for s in ("A", "B", "C"):
        org_df[f"N5_split{s}_dsc"] = org_df["name"].map(n5_org[s])
    org_df["N5_mean_dsc"] = org_df[["N5_splitA_dsc", "N5_splitB_dsc", "N5_splitC_dsc"]].mean(axis=1)
    org_df["N5_sd_dsc"] = org_df[["N5_splitA_dsc", "N5_splitB_dsc", "N5_splitC_dsc"]].std(axis=1, ddof=1)
    org_df["N80_val_dsc"] = org_df["name"].map(n80_org)
    org_df["gain_N80_minus_N5"] = org_df["N80_val_dsc"] - org_df["N5_mean_dsc"]
    print(f"[Check] Matched per-organ rows: N5={org_df['N5_mean_dsc'].notna().sum()}/45, N80={org_df['N80_val_dsc'].notna().sum()}/45")
    org_df.to_csv(OUT_DIR / "aim1_val_per_organ_N5_vs_N80.csv", index=False)

    # Build aggregate summary CSV
    metrics = [
        ("val_all45_dsc", "All 45 OARs", zs["auto_all_45_oars_n0_macro_dsc"]),
        ("val_type_a_dsc", "Type A (5)", zs["auto_type_a_mean_dsc"]),
        ("val_type_b_dsc", "Type B (23)", 0.0),
        ("val_type_c_dsc", "Type C (17)", 0.0),
        ("val_small_dsc", "Small (15)", 0.0),
        ("val_large_dsc", "Large (30)", zs["auto_type_a_mean_dsc"] * 5 / 30),
    ]
    summary_rows = []
    best_n5_rows = {s: df.loc[df["val_type_b_dsc"].idxmax()] for s, df in n5_curves.items()}
    best_n80_row = n80_curve.loc[n80_curve["val_type_b_dsc"].idxmax()]

    for col, label, n0_val in metrics:
        n5_vals = [float(best_n5_rows[s][col]) for s in ("A", "B", "C")]
        summary_rows.append({
            "stratum": label,
            "N0_zeroshot": round(n0_val, 4),
            "N5_splitA": round(n5_vals[0], 4),
            "N5_splitB": round(n5_vals[1], 4),
            "N5_splitC": round(n5_vals[2], 4),
            "N5_mean": round(float(np.mean(n5_vals)), 4),
            "N5_sd": round(float(np.std(n5_vals, ddof=1)), 4),
            "N80": round(float(best_n80_row[col]), 4),
            "gain_N80_vs_N5": round(float(best_n80_row[col]) - float(np.mean(n5_vals)), 4),
        })
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT_DIR / "aim1_val_summary_N0_N5_N80.csv", index=False)
    print(sum_df.to_string(index=False))

    # --- Figure 1: 50-Epoch Validation Learning Curves ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
    panels = [
        ("val_all45_dsc", "All 45 OARs (Macro DSC)", zs["auto_all_45_oars_n0_macro_dsc"]),
        ("val_type_b_dsc", "Type B (23 Similar — Selection Metric)", 0.0),
        ("val_small_dsc", "Small OARs (15 — Secondary Signal)", 0.0),
        ("val_type_a_dsc", "Type A (5 Direct Match)", zs["auto_type_a_mean_dsc"]),
        ("val_type_c_dsc", "Type C (17 Novel)", 0.0),
        ("train_loss", "Training DiceCE Loss", None),
    ]
    epochs = n80_curve["epoch"].values
    for ax, (col, title, n0_ref) in zip(axes.flat, panels):
        n5_mat = np.vstack([n5_curves[s][col].values for s in ("A", "B", "C")])
        n5_mean, n5_sd = n5_mat.mean(axis=0), n5_mat.std(axis=0, ddof=1)
        ax.plot(epochs, n5_mean, color="#0072B2", lw=2, label="N=5 (Mean ± SD, Splits A–C)")
        ax.fill_between(epochs, n5_mean - n5_sd, n5_mean + n5_sd, color="#0072B2", alpha=0.2)
        ax.plot(epochs, n80_curve[col].values, color="#D55E00", lw=2.2, label="N=80")
        if n0_ref is not None:
            ax.axhline(n0_ref, color="gray", ls="--", lw=1.2, label=f"N=0 Zero-Shot ({n0_ref:.3f})")
            ax.set_ylim(-0.02, 0.95)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5, loc="best")
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Validation DSC")
    axes[1, 0].set_ylabel("Validation DSC")
    axes[1, 2].set_ylabel("Loss")
    fig.suptitle("NV-Segment-CT Automatic Branch Fine-Tuning Trajectories (Fixed N=20 Validation Cohort)", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_val_learning_curves.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Stratified Scaling Bar Chart (N=0 vs N=5 vs N=80) ---
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(sum_df))
    w = 0.26
    ax.bar(x - w, sum_df["N0_zeroshot"], w, label="N=0 (Zero-Shot)", color="#999999")
    ax.bar(x, sum_df["N5_mean"], w, yerr=sum_df["N5_sd"], capsize=3, label="N=5 (Mean ± SD)", color="#0072B2")
    ax.bar(x + w, sum_df["N80"], w, label="N=80", color="#D55E00")
    ax.set_xticks(x)
    ax.set_xticklabels(sum_df["stratum"], rotation=15)
    ax.set_ylabel("Validation Mean DSC")
    ax.set_ylim(0, 1.0)
    ax.set_title("Validation DSC Scaling Across Overlap Categories and Organ Size (N=0 vs N=5 vs N=80)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_budget_stratified_scaling.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Per-Organ Dumbbell Plot Grouped by Type A / B / C ---
    type_order = {"A": 0, "B": 1, "C": 2}
    org_df["type_rank"] = org_df["overlap_type"].map(type_order)
    plot_df = org_df.sort_values(["type_rank", "N80_val_dsc"], ascending=[True, True]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 13))
    y = np.arange(len(plot_df))
    for i, row in plot_df.iterrows():
        ax.plot([row["N5_mean_dsc"], row["N80_val_dsc"]], [i, i], color="#bbbbbb", lw=1.5, zorder=1)
    ax.scatter(plot_df["N5_mean_dsc"], y, color="#0072B2", s=38, label="N=5 (Mean of Splits A–C)", zorder=3)
    ax.scatter(plot_df["N80_val_dsc"], y, color="#D55E00", s=45, label="N=80", zorder=4)

    # Annotate Type group dividers
    for t in ("A", "B"):
        idx_last = plot_df[plot_df["overlap_type"] == t].index.max()
        ax.axhline(idx_last + 0.5, color="black", ls="--", lw=0.9, alpha=0.6)

    ylabels = [
        f"[{r['overlap_type']}|{'S' if r['size_category']=='small' else 'L'}] {r['name']}"
        for _, r in plot_df.iterrows()
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=8.5)
    ax.set_xlabel("Validation DSC (Fixed N=20 Cohort)")
    ax.set_xlim(-0.02, 1.0)
    ax.set_title("Per-Organ Validation DSC: N=5 vs. N=80 (Grouped by Type A/B/C; S=Small, L=Large)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_per_organ_N5_vs_N80.png", bbox_inches="tight")
    plt.close(fig)

    print(f"\n[Saved] Figures & CSVs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
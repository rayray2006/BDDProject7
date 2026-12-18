from __future__ import annotations

import argparse
import json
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
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Proposal Figure 2 initial qualitative groupings (45 OARs, excluding GTVnx/GTVnd)
QUALITATIVE_GROUPS = {
    "Direct Match (5)": {
        "Brain", "Esophagus", "SpinalCord", "Thyroid", "Trachea",
    },
    "Sub-region / Continuous (10)": {
        "BrainStem", "Hippocampus_L", "Hippocampus_R", "Larynx",
        "Larynx_Glottic", "Larynx_Supraglot", "OralCavity",
        "PharynxConst", "TemporalLobe_L", "TemporalLobe_R",
    },
    "Skull Base / Temporal Bone (18)": {
        "Cochlea_L", "Cochlea_R", "ETbone_L", "ETbone_R", "IAC_L", "IAC_R",
        "Mandible_L", "Mandible_R", "Mastoid_L", "Mastoid_R",
        "MiddleEar_L", "MiddleEar_R", "TMjoint_L", "TMjoint_R",
        "TympanicCavity_L", "TympanicCavity_R", "VestibulSemi_L", "VestibulSemi_R",
    },
    "No Pretrained Analog (12)": {
        "Chiasm", "Eye_L", "Eye_R", "Lens_L", "Lens_R",
        "OpticNerve_L", "OpticNerve_R", "Parotid_L", "Parotid_R",
        "Pituitary", "Submandibular_L", "Submandibular_R",
    },
}

TYPE_COLORS = {"A": "#009E73", "B": "#0072B2", "C": "#D55E00"}
SIZE_COLORS = {"small": "#CC79A7", "large": "#56B4E9"}


def assign_qualitative_group(name: str) -> str:
    for group_label, members in QUALITATIVE_GROUPS.items():
        if name in members:
            return group_label
    return "Other"


def check_bilateral_symmetry(df: pd.DataFrame) -> pd.DataFrame:
    """Checks whether paired _L / _R organs agree in size_category, overlap_type, and init_vista_id."""
    left_rows = df[df["name"].str.endswith("_L")].copy()
    records = []
    for _, row_l in left_rows.iterrows():
        base = row_l["name"][:-2]
        right_match = df[df["name"] == f"{base}_R"]
        if right_match.empty:
            continue
        row_r = right_match.iloc[0]
        records.append({
            "organ_pair": base,
            "vol_L_mm3": row_l["mean_vol_mm3"],
            "vol_R_mm3": row_r["mean_vol_mm3"],
            "size_L": row_l["size_category"],
            "size_R": row_r["size_category"],
            "size_match": row_l["size_category"] == row_r["size_category"],
            "type_L": row_l["overlap_type"],
            "type_R": row_r["overlap_type"],
            "type_match": row_l["overlap_type"] == row_r["overlap_type"],
            "sim_L": row_l["proto_max_cosine_sim"],
            "sim_R": row_r["proto_max_cosine_sim"],
            "sim_abs_diff": round(abs(row_l["proto_max_cosine_sim"] - row_r["proto_max_cosine_sim"]), 4),
            "vista_L": row_l["proto_nearest_vista_id"],
            "vista_R": row_r["proto_nearest_vista_id"],
        })
    return pd.DataFrame(records).sort_values("sim_abs_diff", ascending=False)


def plot_fig1_rankings(df: pd.DataFrame, meta: dict, out_dir: Path) -> None:
    """Figure 1: Side-by-side ranked bar charts for Volume (33rd pct) and Cosine Similarity (25th pct)."""
    vol_p33 = float(meta["volume_33rd_percentile_mm3"])
    sim_p25 = float(meta["within_model_nn_sim_25th_percentile"])

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 11.5))

    # Left Panel: Mean Volume at 1.5mm Iso (Log Scale)
    df_vol = df.sort_values("mean_vol_mm3", ascending=True).reset_index(drop=True)
    y_vol = np.arange(len(df_vol))
    colors_vol = [SIZE_COLORS[s] for s in df_vol["size_category"]]

    axes[0].barh(y_vol, df_vol["mean_vol_mm3"], color=colors_vol, edgecolor="none", alpha=0.9)
    axes[0].set_xscale("log")
    axes[0].axvline(vol_p33, color="#222222", linestyle="--", linewidth=1.6,
                    label=f"33rd pct cutoff = {vol_p33:.1f} mm³")
    axes[0].set_yticks(y_vol)
    axes[0].set_yticklabels(df_vol["name"], fontsize=8.5)
    axes[0].set_xlabel("Mean Resampled Volume at 1.5 mm Isotropic (mm³, log scale)")
    axes[0].set_title("(A) Organ Volume Distribution: Small (15) vs. Large (30)")
    axes[0].grid(axis="x", alpha=0.25)

    # Custom legend for size
    from matplotlib.patches import Patch
    vol_handles = [
        Patch(facecolor=SIZE_COLORS["small"], label="Small (< 33rd pct, priority weight 2.0)"),
        Patch(facecolor=SIZE_COLORS["large"], label="Large (>= 33rd pct, weight 1.0)"),
        plt.Line2D([0], [0], color="#222222", linestyle="--", lw=1.6, label=f"33rd pct = {vol_p33:.1f} mm³"),
    ]
    axes[0].legend(handles=vol_handles, loc="lower right", fontsize=8.5)

    # Right Panel: Centered Prototype Cosine Similarity
    df_sim = df.sort_values("proto_max_cosine_sim", ascending=True).reset_index(drop=True)
    y_sim = np.arange(len(df_sim))
    colors_sim = [TYPE_COLORS[t] for t in df_sim["overlap_type"]]

    axes[1].barh(y_sim, df_sim["proto_max_cosine_sim"], color=colors_sim, edgecolor="none", alpha=0.9)
    axes[1].axvline(sim_p25, color="#222222", linestyle="--", linewidth=1.6)
    axes[1].set_yticks(y_sim)
    axes[1].set_yticklabels(df_sim["name"], fontsize=8.5)
    axes[1].set_xlabel("Max Centered Cosine Similarity to 127 Pretrained VISTA3D Embeddings")
    axes[1].set_title("(B) Embedding-Space Similarity: Type A (5), Type B (23), Type C (17)")
    axes[1].grid(axis="x", alpha=0.25)

    # Annotate nearest VISTA3D ID to the right of each bar
    max_x = df_sim["proto_max_cosine_sim"].max()
    axes[1].set_xlim(min(0.0, df_sim["proto_max_cosine_sim"].min() - 0.05), max_x + 0.11)
    for i, row in df_sim.iterrows():
        vid = int(row["proto_nearest_vista_id"]) if pd.notna(row["proto_nearest_vista_id"]) else -1
        axes[1].text(
            row["proto_max_cosine_sim"] + 0.008, i, f"#{vid}",
            va="center", ha="left", fontsize=7.5, color="#333333"
        )

    sim_handles = [
        Patch(facecolor=TYPE_COLORS["A"], label="Type A: Direct Match (reuse + L2 reg)"),
        Patch(facecolor=TYPE_COLORS["B"], label="Type B: Similar (>= 25th pct, copy nearest)"),
        Patch(facecolor=TYPE_COLORS["C"], label="Type C: Novel (< 25th pct, random init)"),
        plt.Line2D([0], [0], color="#222222", linestyle="--", lw=1.6, label=f"25th pct NN cutoff = {sim_p25:.4f}"),
    ]
    axes[1].legend(handles=sim_handles, loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_dir / "fig1_volume_and_similarity_rankings.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_quadrants(df: pd.DataFrame, meta: dict, out_dir: Path) -> None:
    """Figure 2: 2D Joint Regime Map (log Volume vs. Cosine Similarity)."""
    vol_p33 = float(meta["volume_33rd_percentile_mm3"])
    sim_p25 = float(meta["within_model_nn_sim_25th_percentile"])

    fig, ax = plt.subplots(figsize=(10.5, 6.8))

    # Quadrant background shading
    ax.axvline(vol_p33, color="#444444", linestyle="--", linewidth=1.3, zorder=1)
    ax.axhline(sim_p25, color="#444444", linestyle="--", linewidth=1.3, zorder=1)

    markers = {"small": "^", "large": "o"}
    for otype in ("A", "B", "C"):
        for scat in ("small", "large"):
            sub = df[(df["overlap_type"] == otype) & (df["size_category"] == scat)]
            if sub.empty:
                continue
            ax.scatter(
                sub["mean_vol_mm3"],
                sub["proto_max_cosine_sim"],
                c=TYPE_COLORS[otype],
                marker=markers[scat],
                s=75 if otype == "A" else 55,
                alpha=0.88,
                edgecolors="white",
                linewidths=0.6,
                label=f"Type {otype} | {scat.capitalize()} (n={len(sub)})",
                zorder=3,
            )

    ax.set_xscale("log")
    ax.set_xlabel("Mean Resampled Volume at 1.5 mm Isotropic (mm³, log scale)")
    ax.set_ylabel("Max Centered Cosine Similarity to Pretrained VISTA3D")
    ax.set_title("Section 2.2 Joint Stratification: Organ Volume vs. Pretraining Similarity (N=80)")
    ax.grid(True, which="major", alpha=0.25)

    # Annotate notable / boundary OARs cleanly
    y_min, y_max = df["proto_max_cosine_sim"].min(), df["proto_max_cosine_sim"].max()
    ax.set_ylim(y_min - 0.04, y_max + 0.05)

    # Label all Type A + extremes + representative organs across quadrants
    label_candidates = set(df[df["overlap_type"] == "A"]["name"])
    label_candidates.update(df.nsmallest(4, "mean_vol_mm3")["name"])
    label_candidates.update(df.nsmallest(5, "proto_max_cosine_sim")["name"])
    label_candidates.update(df.nlargest(5, "proto_max_cosine_sim")["name"])
    label_candidates.update({
        "Chiasm", "Pituitary", "OpticNerve_L", "BrainStem",
        "TemporalLobe_L", "Mandible_L", "Parotid_L", "Eye_L", "OralCavity", "Larynx"
    })

    for _, row in df[df["name"].isin(label_candidates)].iterrows():
        ax.annotate(
            row["name"],
            xy=(row["mean_vol_mm3"], row["proto_max_cosine_sim"]),
            xytext=(5, 3),
            textcoords="offset points",
            fontsize=7.8,
            color="#222222",
            alpha=0.9,
        )

    # Quadrant corner tags
    x_left = df["mean_vol_mm3"].min() * 1.05
    x_right = df["mean_vol_mm3"].max() * 0.90
    ax.text(x_left, y_min - 0.025, "Hardest Regime:\nSmall + Type C (Novel)", fontsize=8.5,
            color="#D55E00", fontweight="bold", ha="left", va="bottom")
    ax.text(x_right, y_max + 0.035, "Easiest Regime:\nLarge + Type A/B", fontsize=8.5,
            color="#009E73", fontweight="bold", ha="right", va="top")

    ax.legend(loc="lower right", frameon=True, fontsize=8.5, ncol=2)
    plt.tight_layout()
    fig.savefig(out_dir / "fig2_volume_vs_similarity_quadrants.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_crosstabs_and_hubs(df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Figure 3: Size x Type matrix, Qualitative vs Quantitative heatmap, and Type B VISTA3D hub counts."""
    size_ct = pd.crosstab(df["size_category"], df["overlap_type"]).reindex(
        index=["small", "large"], columns=["A", "B", "C"], fill_value=0
    )
    qual_order = list(QUALITATIVE_GROUPS.keys())
    qual_ct = pd.crosstab(df["qualitative_group"], df["overlap_type"]).reindex(
        index=qual_order, columns=["A", "B", "C"], fill_value=0
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel A: Size x Overlap Type Heatmap
    im0 = axes[0].imshow(size_ct.values, cmap="Blues", aspect="auto")
    axes[0].set_xticks(range(3))
    axes[0].set_xticklabels(["Type A\n(Direct)", "Type B\n(Similar)", "Type C\n(Novel)"])
    axes[0].set_yticks(range(2))
    axes[0].set_yticklabels(["Small\n(<33rd pct)", "Large\n(>=33rd pct)"])
    axes[0].set_title("(A) Size × Overlap Type Matrix (45 OARs)")
    for i in range(size_ct.shape[0]):
        for j in range(size_ct.shape[1]):
            val = int(size_ct.iloc[i, j])
            color = "white" if val > size_ct.values.max() * 0.55 else "black"
            axes[0].text(j, i, str(val), ha="center", va="center", fontsize=12, fontweight="bold", color=color)

    # Panel B: Proposal Fig. 2 Qualitative vs. Quantitative Type A/B/C
    im1 = axes[1].imshow(qual_ct.values, cmap="YlGnBu", aspect="auto")
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(["Type A", "Type B", "Type C"])
    axes[1].set_yticks(range(len(qual_order)))
    axes[1].set_yticklabels([
        "Direct Match (5)",
        "Sub-region (10)",
        "Skull Base / Bone (18)",
        "No Analog (12)",
    ], fontsize=9)
    axes[1].set_title("(B) Fig. 2 Qualitative vs. Embedding Type")
    for i in range(qual_ct.shape[0]):
        for j in range(qual_ct.shape[1]):
            val = int(qual_ct.iloc[i, j])
            color = "white" if val > qual_ct.values.max() * 0.55 else "black"
            axes[1].text(j, i, str(val), ha="center", va="center", fontsize=11, fontweight="bold", color=color)

    # Panel C: Inherited VISTA3D Class IDs for Type B Organs
    type_b = df[df["overlap_type"] == "B"]
    hub_counts = type_b["init_vista_id"].dropna().astype(int).value_counts().sort_values(ascending=True)
    y_h = np.arange(len(hub_counts))
    axes[2].barh(y_h, hub_counts.values, color="#0072B2", alpha=0.88)
    axes[2].set_yticks(y_h)
    axes[2].set_yticklabels([f"VISTA3D #{vid}" for vid in hub_counts.index], fontsize=9)
    axes[2].set_xlabel("Number of Type B SegRap2023 OARs Inheriting Class")
    axes[2].set_title(f"(C) Pretrained Embedding Hubs for Type B (n={len(type_b)})")
    axes[2].grid(axis="x", alpha=0.25)
    for i, v in enumerate(hub_counts.values):
        axes[2].text(v + 0.15, i, str(int(v)), va="center", ha="left", fontsize=9)
    axes[2].set_xlim(0, hub_counts.max() + 1.5)

    plt.tight_layout()
    fig.savefig(out_dir / "fig3_qualitative_vs_quantitative_and_hubs.png", bbox_inches="tight")
    plt.close(fig)

    return size_ct, qual_ct


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    parser = argparse.ArgumentParser(description="Visualize Section 2.2 SegRap2023 Class Categorization.")
    parser.add_argument(
        "--json-path", type=Path, default=repo_root / "configs" / "segrap_class_categories.json"
    )
    parser.add_argument(
        "--csv-path", type=Path, default=repo_root / "results_aim1" / "section2_2_class_categorization.csv"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=repo_root / "results_aim1" / "section2_2_analysis"
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.json_path, "r") as f:
        meta = json.load(f)["metadata"]
    df = pd.read_csv(args.csv_path)
    df["qualitative_group"] = df["name"].apply(assign_qualitative_group)

    plot_fig1_rankings(df, meta, args.out_dir)
    plot_fig2_quadrants(df, meta, args.out_dir)
    size_ct, qual_ct = plot_fig3_crosstabs_and_hubs(df, args.out_dir)
    sym_df = check_bilateral_symmetry(df)

    # Export summary CSVs
    size_ct.to_csv(args.out_dir / "size_by_overlap_crosstab.csv")
    qual_ct.to_csv(args.out_dir / "qualitative_vs_quantitative_crosstab.csv")
    sym_df.to_csv(args.out_dir / "bilateral_symmetry_check.csv", index=False)

    print("=== 1. SIZE x OVERLAP TYPE CROSSTAB ===")
    print(size_ct.to_string())
    print("\n=== 2. FIG. 2 QUALITATIVE vs. QUANTITATIVE EMBEDDING TYPE ===")
    print(qual_ct.to_string())
    print("\n=== 3. BILATERAL SYMMETRY CHECK (L vs R PAIRS) ===")
    mismatches = sym_df[(~sym_df["size_match"]) | (~sym_df["type_match"])]
    print(f"Total bilateral pairs: {len(sym_df)} | Size or Type mismatches: {len(mismatches)}")
    if not mismatches.empty:
        print(mismatches[["organ_pair", "size_L", "size_R", "type_L", "type_R", "sim_L", "sim_R", "vista_L", "vista_R"]].to_string(index=False))
    else:
        print("All bilateral L/R organ pairs agree 100% on both size_category and overlap_type!")

    print(f"\n[Done] Saved 3 PNG figures and 3 CSV tables to: {args.out_dir}")


if __name__ == "__main__":
    main()
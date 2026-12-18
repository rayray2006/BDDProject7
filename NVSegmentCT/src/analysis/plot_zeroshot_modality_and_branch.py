from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def bh_adjust(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjustment without requiring statsmodels."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(m, dtype=float)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked[i] * m / (i + 1)
        running_min = min(running_min, val)
        adj[order[i]] = min(running_min, 1.0)
    return adj.tolist()


def p_to_stars(p: float) -> str:
    if np.isnan(p):
        return "n/a"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "ns"


def add_sig_bracket(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y: float,
    label: str,
    h: float = 0.018,
) -> None:
    """Draws a clean significance bracket above a pair of grouped bars."""
    color = "#222222" if label != "ns" else "#777777"
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.0, c=color)
    ax.text(
        (x1 + x2) / 2.0,
        y + h + (0.004 if label != "ns" else 0.010),
        label,
        ha="center",
        va="bottom",
        fontsize=9.5 if label != "ns" else 8.5,
        fontweight="bold" if label != "ns" else "normal",
        color=color,
    )


def compute_paired_stats(auto_df: pd.DataFrame, inter_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    type_a = auto_df[auto_df["category"] == "Type_A"].copy()
    oars = sorted(type_a["oar_name"].unique())

    # Panel A: Paired ncCT vs ceCT per patient (n = 20)
    mod_rows = []
    for oar in oars:
        piv = (
            type_a[type_a["oar_name"] == oar]
            .pivot(index="subject_id", columns="modality", values="DSC")
            .dropna(subset=["ncCT", "ceCT"])
        )
        diff = piv["ceCT"] - piv["ncCT"]
        _, p_val = wilcoxon(piv["ceCT"], piv["ncCT"])
        mod_rows.append({
            "oar_name": oar,
            "n_patients": len(piv),
            "ncCT_mean": piv["ncCT"].mean(),
            "ncCT_sd": piv["ncCT"].std(ddof=1),
            "ceCT_mean": piv["ceCT"].mean(),
            "ceCT_sd": piv["ceCT"].std(ddof=1),
            "delta_ce_minus_nc": diff.mean(),
            "n_ce_gt_nc": int((diff > 0).sum()),
            "p_raw": float(p_val),
        })
    mod_df = pd.DataFrame(mod_rows)
    mod_df["p_bh"] = bh_adjust(mod_df["p_raw"].tolist())

    # Panel B: Paired Automatic vs Interactive (patient-level mean across ncCT/ceCT, n = 20)
    auto_pat = type_a.groupby(["oar_name", "subject_id"], as_index=False)["DSC"].mean()
    inter_pat = inter_df.groupby(["oar_name", "subject_id"], as_index=False)["DSC"].mean()

    branch_rows = []
    for oar in oars:
        a = auto_pat[auto_pat["oar_name"] == oar].set_index("subject_id")["DSC"]
        b = inter_pat[inter_pat["oar_name"] == oar].set_index("subject_id")["DSC"]
        common = a.index.intersection(b.index)
        a, b = a.loc[common], b.loc[common]
        diff = b - a
        _, p_val = wilcoxon(b, a)
        branch_rows.append({
            "oar_name": oar,
            "n_patients": len(common),
            "auto_mean": a.mean(),
            "auto_sd": a.std(ddof=1),
            "inter_mean": b.mean(),
            "inter_sd": b.std(ddof=1),
            "delta_inter_minus_auto": diff.mean(),
            "n_inter_gt_auto": int((diff > 0).sum()),
            "p_raw": float(p_val),
        })
    branch_df = pd.DataFrame(branch_rows)
    branch_df["p_bh"] = bh_adjust(branch_df["p_raw"].tolist())

    return mod_df, branch_df


def draw_grouped_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    mean_cols: tuple[str, str],
    sd_cols: tuple[str, str],
    labels: tuple[str, str],
    colors: tuple[str, str],
    title: str,
    p_col: str = "p_bh",
) -> None:
    oars = df["oar_name"].tolist()
    x = np.arange(len(oars))
    w = 0.36

    m1, m2 = df[mean_cols[0]].values, df[mean_cols[1]].values
    s1, s2 = df[sd_cols[0]].values, df[sd_cols[1]].values

    ax.bar(x - w / 2, m1, w, yerr=s1, capsize=3, error_kw={"lw": 1.0, "ecolor": "#333333"},
           label=labels[0], color=colors[0], alpha=0.92)
    ax.bar(x + w / 2, m2, w, yerr=s2, capsize=3, error_kw={"lw": 1.0, "ecolor": "#333333"},
           label=labels[1], color=colors[1], alpha=0.92)

    for i, p_val in enumerate(df[p_col].values):
        top = max(m1[i] + s1[i], m2[i] + s2[i]) + 0.025
        add_sig_bracket(ax, x[i] - w / 2, x[i] + w / 2, top, p_to_stars(p_val))

    ax.set_xticks(x)
    ax.set_xticklabels(oars, rotation=20, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Mean DSC (± SD)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)


def main() -> None:
    default_dir = Path.home() / "nvsegmentct" / "results_aim1" / "zero_shot_baseline"
    parser = argparse.ArgumentParser(description="Plot 2-panel Zero-Shot Modality & Branch Comparison with Wilcoxon Stars")
    parser.add_argument("--zeroshot-dir", type=Path, default=default_dir)
    parser.add_argument("--out-dir", type=Path, default=default_dir)
    parser.add_argument("--use-raw-p", action="store_true", help="Annotate using raw p-values instead of BH-adjusted p-values")
    args = parser.parse_args()

    auto_df = pd.read_csv(args.zeroshot_dir / "zeroshot_auto_per_volume.csv")
    inter_df = pd.read_csv(args.zeroshot_dir / "zeroshot_interactive_baseline.csv")
    mod_df, branch_df = compute_paired_stats(auto_df, inter_df)

    p_col = "p_raw" if args.use_raw_p else "p_bh"
    p_note = "two-sided paired Wilcoxon" if args.use_raw_p else "two-sided paired Wilcoxon, BH-adjusted"

    print("\n=== Panel A: ncCT vs ceCT (n=20 patients) ===")
    print(mod_df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\n=== Panel B: Automatic vs Interactive 1-Click (n=20 patients) ===")
    print(branch_df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mod_df.to_csv(args.out_dir / "zeroshot_wilcoxon_modality.csv", index=False)
    branch_df.to_csv(args.out_dir / "zeroshot_wilcoxon_branch.csv", index=False)

    # 1. Combined 2-panel figure (A: Modality, B: Auto vs Interactive)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    draw_grouped_panel(
        axes[0], mod_df,
        ("ncCT_mean", "ceCT_mean"), ("ncCT_sd", "ceCT_sd"),
        ("ncCT", "ceCT"), ("#56B4E9", "#E69F00"),
        "(A) Modality Comparison (ncCT vs. ceCT)", p_col=p_col,
    )
    draw_grouped_panel(
        axes[1], branch_df,
        ("auto_mean", "inter_mean"), ("auto_sd", "inter_sd"),
        ("Automatic Branch", "Interactive (1-Click)"), ("#0072B2", "#009E73"),
        "(B) Automatic vs. Frozen Interactive Baseline", p_col=p_col,
    )
    fig.text(
        0.5, -0.02,
        f"Paired patient-level tests (n = 20, {p_note}): ns p ≥ 0.05, * p < 0.05, ** p < 0.01, *** p < 0.001",
        ha="center", fontsize=9, color="#444444",
    )
    plt.tight_layout()
    out_2panel = args.out_dir / "fig6_zeroshot_modality_and_branch_sig.png"
    fig.savefig(out_2panel, bbox_inches="tight")
    plt.close(fig)

    # 2. Standalone 1-panel figure (Modality only, in case you drop Panel B)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    draw_grouped_panel(
        ax, mod_df,
        ("ncCT_mean", "ceCT_mean"), ("ncCT_sd", "ceCT_sd"),
        ("ncCT", "ceCT"), ("#56B4E9", "#E69F00"),
        "Zero-Shot Automatic DSC: ncCT vs. ceCT (n = 20)", p_col=p_col,
    )
    fig.text(
        0.5, -0.03,
        f"Paired patient-level tests (n = 20, {p_note}): ns p ≥ 0.05, *** p < 0.001",
        ha="center", fontsize=8.8, color="#444444",
    )
    plt.tight_layout()
    out_1panel = args.out_dir / "fig6_zeroshot_modality_only_sig.png"
    fig.savefig(out_1panel, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[Saved] 2-panel: {out_2panel}")
    print(f"[Saved] 1-panel: {out_1panel}")


if __name__ == "__main__":
    main()
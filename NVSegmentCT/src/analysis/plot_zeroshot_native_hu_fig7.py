#!/usr/bin/env python3
"""
Generates a 2-panel Figure 7 dedicated to VISTA3D's native [-963.8, 1053.7] HU window:
  (A) Intensity Window Calibration: [-175, 275] HU vs. [-963.8, 1053.7] HU (n=20 paired)
  (B) Paired Modality Comparison under [-963.8, 1053.7] HU: ncCT vs. ceCT (n=20 paired)

Matches Figure 6's exact organ ordering and colorblind-safe ncCT/ceCT palette.
Runs on CPU / Expanse login node in ~2 seconds.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def bh_adjust(pvals: List[float]) -> List[float]:
    """Benjamini-Hochberg FDR adjustment without external dependencies."""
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


def safe_wilcoxon(x: pd.Series, y: pd.Series) -> float:
    """Two-sided paired Wilcoxon signed-rank test handling all-zero diffs safely."""
    diff = (x - y).dropna().values
    if len(diff) == 0 or np.allclose(diff, 0.0):
        return 1.0
    _, p_val = wilcoxon(x, y)
    return float(p_val)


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
    color = "#222222" if label != "ns" else "#777777"
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.0, c=color)
    ax.text(
        (x1 + x2) / 2.0,
        y + h + (0.004 if label != "ns" else 0.010),
        label,
        ha="center",
        va="bottom",
        fontsize=9.4 if label != "ns" else 8.4,
        fontweight="bold" if label != "ns" else "normal",
        color=color,
    )


def compute_window_stats(soft_df: pd.DataFrame, native_df: pd.DataFrame, oars: List[str]) -> pd.DataFrame:
    """Paired patient-level (n=20) comparison of [-175, 275] HU vs. [-963.8, 1053.7] HU."""
    soft_pat = soft_df.groupby(["oar_name", "subject_id"], as_index=False)["DSC"].mean()
    nat_pat = native_df.groupby(["oar_name", "subject_id"], as_index=False)["DSC"].mean()

    rows = []
    for oar in oars:
        s = soft_pat[soft_pat["oar_name"] == oar].set_index("subject_id")["DSC"]
        n = nat_pat[nat_pat["oar_name"] == oar].set_index("subject_id")["DSC"]
        common = s.index.intersection(n.index)
        s, n = s.loc[common], n.loc[common]
        diff = n - s
        rows.append({
            "oar_name": oar,
            "n_patients": len(common),
            "soft_mean": float(s.mean()),
            "soft_sd": float(s.std(ddof=1)),
            "native_mean": float(n.mean()),
            "native_sd": float(n.std(ddof=1)),
            "delta_native_minus_soft": float(diff.mean()),
            "n_native_gt_soft": int((diff > 0).sum()),
            "p_raw": safe_wilcoxon(n, s),
        })
    df = pd.DataFrame(rows)
    df["p_bh"] = bh_adjust(df["p_raw"].tolist())
    return df


def compute_modality_stats(df_in: pd.DataFrame, oars: List[str]) -> pd.DataFrame:
    """Paired patient-level (n=20) comparison of ncCT vs. ceCT under [-963.8, 1053.7] HU."""
    rows = []
    for oar in oars:
        piv = (
            df_in[df_in["oar_name"] == oar]
            .pivot(index="subject_id", columns="modality", values="DSC")
            .dropna(subset=["ncCT", "ceCT"])
        )
        diff = piv["ceCT"] - piv["ncCT"]
        rows.append({
            "oar_name": oar,
            "n_patients": len(piv),
            "ncCT_mean": float(piv["ncCT"].mean()),
            "ncCT_sd": float(piv["ncCT"].std(ddof=1)),
            "ceCT_mean": float(piv["ceCT"].mean()),
            "ceCT_sd": float(piv["ceCT"].std(ddof=1)),
            "delta_ce_minus_nc": float(diff.mean()),
            "n_ce_gt_nc": int((diff > 0).sum()),
            "p_raw": safe_wilcoxon(piv["ceCT"], piv["ncCT"]),
        })
    df = pd.DataFrame(rows)
    df["p_bh"] = bh_adjust(df["p_raw"].tolist())
    return df


def draw_grouped_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    mean_cols: Tuple[str, str],
    sd_cols: Tuple[str, str],
    labels: Tuple[str, str],
    colors: Tuple[str, str],
    title: str,
    p_col: str = "p_bh",
    show_ylabel: bool = True,
    ref_lines: List[Tuple[float, str]] | None = None,
) -> None:
    oars = df["oar_name"].tolist()
    x = np.arange(len(oars))
    w = 0.36

    m1, m2 = df[mean_cols[0]].values, df[mean_cols[1]].values
    s1, s2 = df[sd_cols[0]].values, df[sd_cols[1]].values

    ax.bar(
        x - w / 2, m1, w, yerr=s1, capsize=3.0,
        error_kw={"lw": 1.0, "ecolor": "#333333"},
        label=labels[0], color=colors[0], alpha=0.92, zorder=3,
    )
    ax.bar(
        x + w / 2, m2, w, yerr=s2, capsize=3.0,
        error_kw={"lw": 1.0, "ecolor": "#333333"},
        label=labels[1], color=colors[1], alpha=0.92, zorder=3,
    )

    if ref_lines:
        for val, col in ref_lines:
            ax.axhline(val, color=col, linestyle="--", lw=1.15, alpha=0.85, zorder=2)

    for i, p_val in enumerate(df[p_col].values):
        top = max(m1[i] + s1[i], m2[i] + s2[i]) + 0.025
        add_sig_bracket(ax, x[i] - w / 2, x[i] + w / 2, top, p_to_stars(p_val))

    ax.set_xticks(x)
    ax.set_xticklabels(oars, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.18)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    if show_ylabel:
        ax.set_ylabel("Mean DSC (± SD)")
    ax.set_title(title, pad=8)
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.8)


def print_hd95_comparison(soft_df: pd.DataFrame, native_df: pd.DataFrame, oars: List[str]) -> None:
    """Prints mean and median HD95 (mm) across both HU windows for text verification."""
    rows = []
    for oar in oars:
        s_hd = soft_df.loc[soft_df["oar_name"] == oar, "HD95_mm"].dropna()
        n_hd = native_df.loc[native_df["oar_name"] == oar, "HD95_mm"].dropna()
        rows.append({
            "oar_name": oar,
            "soft_HD95_mean": float(s_hd.mean()),
            "soft_HD95_med": float(s_hd.median()),
            "native_HD95_mean": float(n_hd.mean()),
            "native_HD95_med": float(n_hd.median()),
        })
    hd_df = pd.DataFrame(rows)
    print("\n=== Bonus Audit: Zero-Shot Type A HD95 (mm) Across Both HU Windows ===")
    print(hd_df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(
        f"Overall Type A Mean HD95: [-175, 275] = {soft_df['HD95_mm'].mean():.2f} mm | "
        f"[-963.8, 1053.7] = {native_df['HD95_mm'].mean():.2f} mm"
    )


def main() -> None:
    base = Path.home() / "nvsegmentct" / "results_aim1"
    parser = argparse.ArgumentParser(
        description="Plot 2-panel Figure 7 for Native [-963.8, 1053.7] HU Calibration & Modality Parity."
    )
    parser.add_argument(
        "--soft-csv",
        type=Path,
        default=base / "zero_shot_baseline" / "zeroshot_auto_per_volume.csv",
    )
    parser.add_argument(
        "--native-csv",
        type=Path,
        default=base / "zero_shot_native_hu" / "zeroshot_auto_per_volume.csv",
    )
    parser.add_argument(
        "--out-prefix",
        type=Path,
        default=base / "zero_shot_native_hu" / "fig7_zeroshot_native_hu_comparison",
    )
    parser.add_argument(
        "--use-raw-p",
        action="store_true",
        help="Annotate raw p-values instead of Benjamini-Hochberg adjusted p-values.",
    )
    args = parser.parse_args()

    soft_a = pd.read_csv(args.soft_csv)
    soft_a = soft_a[soft_a["category"] == "Type_A"].copy()
    nat_a = pd.read_csv(args.native_csv)
    nat_a = nat_a[nat_a["category"] == "Type_A"].copy()

    # Exact alphabetical order matching Figure 6
    oars = sorted(nat_a["oar_name"].unique().tolist())

    win_df = compute_window_stats(soft_a, nat_a, oars)
    mod_nat_df = compute_modality_stats(nat_a, oars)

    p_col = "p_raw" if args.use_raw_p else "p_bh"
    p_note = "two-sided paired Wilcoxon" if args.use_raw_p else "two-sided paired Wilcoxon, BH-adjusted"

    print("\n=== Panel A: [-175, 275] HU vs. [-963.8, 1053.7] HU (n=20 patients) ===")
    print(win_df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\n=== Panel B: [-963.8, 1053.7] HU — ncCT vs. ceCT (n=20 patients) ===")
    print(mod_nat_df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print_hd95_comparison(soft_a, nat_a, oars)

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    win_df.to_csv(args.out_prefix.parent / "zeroshot_wilcoxon_hu_window.csv", index=False)
    mod_nat_df.to_csv(args.out_prefix.parent / "zeroshot_wilcoxon_modality_native.csv", index=False)

    soft_mean = float(soft_a["DSC"].mean())
    nat_mean = float(nat_a["DSC"].mean())
    nat_nc = float(nat_a.loc[nat_a["modality"] == "ncCT", "DSC"].mean())
    nat_ce = float(nat_a.loc[nat_a["modality"] == "ceCT", "DSC"].mean())

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), sharey=True)

    # Panel A: Intensity Window Comparison
    draw_grouped_panel(
        axes[0],
        win_df,
        ("soft_mean", "native_mean"),
        ("soft_sd", "native_sd"),
        (f"[-175, 275] HU (mean {soft_mean:.3f})", f"[-963.8, 1053.7] HU (mean {nat_mean:.3f})"),
        ("#64748B", "#009E73"),
        "(A) Intensity Window Calibration (n = 20)\nSoft-Tissue vs. Native VISTA3D HU",
        p_col=p_col,
        show_ylabel=True,
        ref_lines=[
            (soft_mean, "#475569"),
            (nat_mean, "#007A59"),
        ],
    )

    # Panel B: Native Window Modality Comparison (ncCT vs ceCT)
    draw_grouped_panel(
        axes[1],
        mod_nat_df,
        ("ncCT_mean", "ceCT_mean"),
        ("ncCT_sd", "ceCT_sd"),
        (f"ncCT (mean {nat_nc:.3f})", f"ceCT (mean {nat_ce:.3f})"),
        ("#56B4E9", "#E69F00"),
        "(B) Modality Comparison under [-963.8, 1053.7] HU\nncCT vs. ceCT (n = 20)",
        p_col=p_col,
        show_ylabel=False,
    )

    fig.text(
        0.5,
        -0.02,
        f"Paired patient-level tests on fixed validation cohort (n = 20, {p_note}): "
        "ns p ≥ 0.05, * p < 0.05, ** p < 0.01, *** p < 0.001",
        ha="center",
        fontsize=9.2,
        color="#444444",
    )

    plt.tight_layout()
    png_path = args.out_prefix.with_suffix(".png")
    pdf_path = args.out_prefix.with_suffix(".pdf")
    fig.savefig(png_path, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"\n[Saved] PNG -> {png_path}")
    print(f"[Saved] PDF -> {pdf_path}")


if __name__ == "__main__":
    main()
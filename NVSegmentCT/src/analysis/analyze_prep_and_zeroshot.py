from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEGRAP_45_OARS = [
    "Brain", "BrainStem", "Chiasm", "Cochlea_L", "Cochlea_R",
    "Esophagus", "ETbone_L", "ETbone_R", "Eye_L", "Eye_R",
    "Hippocampus_L", "Hippocampus_R", "IAC_L", "IAC_R", "Larynx",
    "Larynx_Glottic", "Larynx_Supraglot", "Lens_L", "Lens_R", "Mandible_L",
    "Mandible_R", "Mastoid_L", "Mastoid_R", "MiddleEar_L", "MiddleEar_R",
    "OpticNerve_L", "OpticNerve_R", "OralCavity", "Parotid_L", "Parotid_R",
    "PharynxConst", "Pituitary", "SpinalCord", "Submandibular_L", "Submandibular_R",
    "TemporalLobe_L", "TemporalLobe_R", "Thyroid", "TMjoint_L", "TMjoint_R",
    "Trachea", "TympanicCavity_L", "TympanicCavity_R", "VestibulSemi_L", "VestibulSemi_R",
]

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def analyze_preprocessing(audit_path: Path, preproc_dir: Path, out_dir: Path) -> pd.DataFrame:
    with open(audit_path, "r") as f:
        audit = json.load(f)

    rows = []
    for subj in audit:
        if subj.get("status") not in ("processed", "resumed"):
            continue
        sid = subj["subject_id"]
        for oar in SEGRAP_45_OARS:
            st = subj["organs"][oar]
            raw_v = float(st["vol_raw_mm3"])
            iso_v = float(st["vol_iso_mm3"])
            pct_err = (100.0 * (iso_v - raw_v) / raw_v) if raw_v > 0 else np.nan
            vanished = bool(st["present_raw"] and st["voxels_iso"] == 0)
            rows.append({
                "subject_id": sid,
                "oar_name": oar,
                "present_raw": st["present_raw"],
                "vol_raw_mm3": raw_v,
                "vol_iso_mm3": iso_v,
                "voxels_iso": int(st["voxels_iso"]),
                "vol_change_pct": pct_err,
                "abs_vol_change_pct": abs(pct_err) if not np.isnan(pct_err) else np.nan,
                "vanished": vanished,
            })

    df_prep = pd.DataFrame(rows)
    summary = (
        df_prep.groupby("oar_name", as_index=False)
        .agg(
            n_present_raw=("present_raw", "sum"),
            n_vanished=("vanished", "sum"),
            mean_vol_raw_mm3=("vol_raw_mm3", "mean"),
            mean_vol_iso_mm3=("vol_iso_mm3", "mean"),
            mean_voxels_iso=("voxels_iso", "mean"),
            mean_abs_vol_err_pct=("abs_vol_change_pct", "mean"),
            mean_signed_vol_err_pct=("vol_change_pct", "mean"),
        )
        .sort_values("mean_vol_iso_mm3")
        .reset_index(drop=True)
    )

    p33 = float(np.percentile(summary["mean_vol_iso_mm3"], 33.333))
    summary["size_tier_p33"] = np.where(summary["mean_vol_iso_mm3"] < p33, "small", "large")
    summary.to_csv(out_dir / "prep_organ_volume_audit.csv", index=False)

    print("\n=== 1. SECTION 2.1 PREPROCESSING & RESAMPLING AUDIT ===")
    print(f"Subjects audited: {df_prep['subject_id'].nunique()} | 33rd-pct small-organ cutoff: {p33:.1f} mm^3")
    vanished_df = df_prep[df_prep["vanished"]]
    print(f"Vanished masks (present raw -> 0 voxels at 1.5mm): {len(vanished_df)}")
    if not vanished_df.empty:
        print(vanished_df[["subject_id", "oar_name", "vol_raw_mm3"]].to_string(index=False))

    print("\n15 Smallest OARs (likely priority-oversampled in Section 3.3.3):")
    print(
        summary.head(15)[
            ["oar_name", "mean_vol_raw_mm3", "mean_vol_iso_mm3", "mean_voxels_iso", "mean_abs_vol_err_pct", "n_vanished"]
        ].to_string(index=False, float_format=lambda x: f"{x:.1f}")
    )

    # Figure 1: Resampling Volume Error & Small/Large Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    top15_err = summary.sort_values("mean_abs_vol_err_pct", ascending=False).head(15).iloc[::-1]
    colors = ["#D55E00" if v > 20 else "#0072B2" for v in top15_err["mean_abs_vol_err_pct"]]
    axes[0].barh(top15_err["oar_name"], top15_err["mean_abs_vol_err_pct"], color=colors)
    axes[0].axvline(20.0, color="black", linestyle="--", linewidth=1, label="20% distortion threshold")
    axes[0].set_xlabel("Mean Absolute Volume Error at 1.5 mm Iso (%)")
    axes[0].set_title("(A) Top 15 OARs by Resampling Volume Distortion")
    axes[0].legend(loc="lower right")

    axes[1].barh(summary["oar_name"].head(20), summary["mean_vol_iso_mm3"].head(20), color="#009E73")
    axes[1].axvline(p33, color="#CC79A7", linestyle="--", linewidth=1.5, label=f"33rd pct = {p33:.0f} mm³")
    axes[1].set_xlabel("Mean Resampled Volume at 1.5 mm Iso (mm³)")
    axes[1].set_title("(B) 20 Smallest OARs & Section 2.2 Size Cutoff")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(out_dir / "fig1_resampling_volume_audit.png", bbox_inches="tight")
    plt.close(fig)

    # Bit-packing overlap verification + Visual QC on first available subject
    first_subj = next(s for s in audit if s.get("status") in ("processed", "resumed"))
    cid = first_subj["case_id"]
    nc = np.load(preproc_dir / f"{cid}_ncCT.npy", mmap_mode="r")
    ce = np.load(preproc_dir / f"{cid}_ceCT.npy", mmap_mode="r")
    packed = np.load(preproc_dir / f"{cid}_masks_packed.npy", mmap_mode="r")
    unpacked = np.unpackbits(np.array(packed), axis=0, bitorder="big")[:47]

    brain_idx = SEGRAP_45_OARS.index("Brain")
    tl_idx = SEGRAP_45_OARS.index("TemporalLobe_L")
    bs_idx = SEGRAP_45_OARS.index("BrainStem")
    overlap_vox = int(np.logical_and(unpacked[brain_idx] > 0, unpacked[tl_idx] > 0).sum())
    tl_vox = int((unpacked[tl_idx] > 0).sum())
    print(f"\n[Bit-Pack Overlap Check | {cid}] TemporalLobe_L voxels={tl_vox} | Overlap with Brain={overlap_vox} "
          f"({100.0 * overlap_vox / max(tl_vox, 1):.1f}% preserved)")

    bbox = first_subj["organs"]["TemporalLobe_L"]["bbox_iso"]
    z_slice = (bbox[4] + bbox[5]) // 2 if bbox else nc.shape[2] // 2

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    axes[0].imshow(np.rot90(nc[:, :, z_slice]), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"{cid} ncCT (z={z_slice}, [-175, 275] HU)")
    axes[0].axis("off")

    axes[1].imshow(np.rot90(ce[:, :, z_slice]), cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"{cid} ceCT (z={z_slice}, [-175, 275] HU)")
    axes[1].axis("off")

    axes[2].imshow(np.rot90(nc[:, :, z_slice]), cmap="gray", vmin=0, vmax=1)
    axes[2].contour(np.rot90(unpacked[brain_idx, :, :, z_slice]), colors="#56B4E9", linewidths=1.2)
    axes[2].contour(np.rot90(unpacked[tl_idx, :, :, z_slice]), colors="#E69F00", linewidths=1.5)
    axes[2].contour(np.rot90(unpacked[bs_idx, :, :, z_slice]), colors="#CC79A7", linewidths=1.5)
    axes[2].set_title("Unpacked Overlapping Masks\n(Blue=Brain, Orange=TempLobe_L, Pink=BrainStem)")
    axes[2].axis("off")

    plt.tight_layout()
    fig.savefig(out_dir / "fig3_preprocessed_visual_qc.png", bbox_inches="tight")
    plt.close(fig)

    return summary


def analyze_zeroshot(zs_dir: Path, out_dir: Path) -> None:
    auto_df = pd.read_csv(zs_dir / "zeroshot_auto_per_volume.csv")
    inter_df = pd.read_csv(zs_dir / "zeroshot_interactive_baseline.csv")

    type_a_auto = auto_df[auto_df["category"] == "Type_A"].copy()
    oars = sorted(type_a_auto["oar_name"].unique())

    # Aggregate Auto + Interactive + Modality Delta
    rows = []
    for oar in oars:
        sub_a = type_a_auto[type_a_auto["oar_name"] == oar]
        sub_i = inter_df[inter_df["oar_name"] == oar]
        nc = sub_a[sub_a["modality"] == "ncCT"].set_index("subject_id")["DSC"]
        ce = sub_a[sub_a["modality"] == "ceCT"].set_index("subject_id")["DSC"]
        common = nc.index.intersection(ce.index)
        mod_delta = (ce.loc[common] - nc.loc[common]).mean()

        rows.append({
            "oar_name": oar,
            "auto_DSC_mean": sub_a["DSC"].mean(),
            "auto_DSC_std": sub_a["DSC"].std(),
            "auto_HD95_mean_mm": sub_a["HD95_mm"].mean(),
            "auto_HD95_std_mm": sub_a["HD95_mm"].std(),
            "auto_ncCT_DSC": nc.mean(),
            "auto_ceCT_DSC": ce.mean(),
            "ce_minus_nc_DSC": mod_delta,
            "inter_DSC_mean": sub_i["DSC"].mean(),
            "inter_HD95_mean_mm": sub_i["HD95_mm"].mean(),
        })

    zs_summary = pd.DataFrame(rows)
    zs_summary.to_csv(out_dir / "zeroshot_typeA_summary.csv", index=False)

    print("\n=== 2. SECTION 3.3.1 ZERO-SHOT TYPE A SUMMARY (DSC & HD95) ===")
    print(zs_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\nPer-Subject Mean Type A DSC (ncCT vs ceCT):")
    piv = type_a_auto.pivot_table(index="subject_id", columns="modality", values="DSC", aggfunc="mean")
    piv["ce_minus_nc"] = piv["ceCT"] - piv["ncCT"]
    print(piv.to_string(float_format=lambda x: f"{x:.4f}"))

    # Figure 2: 3-Panel Zero-Shot Diagnostic
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    x = np.arange(len(oars))
    w = 0.36

    # Panel A: Auto DSC with SD error bars + HD95 annotations
    bars = axes[0].bar(x, zs_summary["auto_DSC_mean"], yerr=zs_summary["auto_DSC_std"],
                       capsize=4, color="#0072B2", alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(oars, rotation=20, ha="right")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Dice Similarity Coefficient (DSC)")
    axes[0].set_title("(A) Zero-Shot Automatic Branch\n(Annotated with Mean HD95)")
    for i, b in enumerate(bars):
        hd = zs_summary.loc[i, "auto_HD95_mean_mm"]
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + zs_summary.loc[i, "auto_DSC_std"] + 0.03,
                     f"{hd:.1f}mm", ha="center", va="bottom", fontsize=8.5, color="#333333")

    # Panel B: Paired ncCT vs ceCT
    axes[1].bar(x - w / 2, zs_summary["auto_ncCT_DSC"], w, label="ncCT", color="#56B4E9")
    axes[1].bar(x + w / 2, zs_summary["auto_ceCT_DSC"], w, label="ceCT", color="#E69F00")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(oars, rotation=20, ha="right")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Mean DSC")
    axes[1].set_title("(B) Modality Comparison (ncCT vs. ceCT)")
    axes[1].legend()

    # Panel C: Auto vs Interactive Baseline
    axes[2].bar(x - w / 2, zs_summary["auto_DSC_mean"], w, label="Automatic Branch", color="#0072B2")
    axes[2].bar(x + w / 2, zs_summary["inter_DSC_mean"], w, label="Interactive (1-Click)", color="#009E73")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(oars, rotation=20, ha="right")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("Mean DSC")
    axes[2].set_title("(C) Automatic vs. Frozen Interactive Baseline")
    axes[2].legend()

    plt.tight_layout()
    fig.savefig(out_dir / "fig2_zeroshot_typeA_analysis.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    user = os.getenv("USER", "mjung3")
    lustre_root = Path(f"/expanse/lustre/scratch/{user}/temp_project/segrap_nv_project")

    parser = argparse.ArgumentParser(description="Analyze Section 2.1 & Section 3.3.1 N=5 Outputs")
    parser.add_argument("--audit-json", type=Path, default=lustre_root / "manifests_v2" / "preprocessing_audit.json")
    parser.add_argument("--preproc-dir", type=Path, default=lustre_root / "preprocessed_v2")
    parser.add_argument("--zeroshot-dir", type=Path, default=Path.home() / "nvsegmentct" / "results_aim1" / "zero_shot_splitA_N5_pilot")
    parser.add_argument("--out-dir", type=Path, default=Path.home() / "nvsegmentct" / "results_aim1" / "zero_shot_splitA_N5_pilot")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    analyze_preprocessing(args.audit_json, args.preproc_dir, args.out_dir)
    analyze_zeroshot(args.zeroshot_dir, args.out_dir)
    print(f"\n[Done] Saved CSVs and 300-dpi PNGs to: {args.out_dir}")


if __name__ == "__main__":
    main()
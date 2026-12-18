#!/usr/bin/env python3
"""
Generates the Section 1.4 end-to-end segmentation workflow figure using real
preprocessed axial CT slices and overlapping OAR contours from SegRap2023.

Outputs both a vector PDF (recommended for Overleaf) and a 300-dpi PNG.
Runs on CPU / Expanse login node in ~2 seconds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # Headless rendering on Expanse login node
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


# Exact channel ordering from src/preprocess_nv.py (channels 0..44 = 45 OARs)
SEGRAP_45_OARS: List[str] = [
    "Brain", "BrainStem", "Chiasm", "Cochlea_L", "Cochlea_R", "Esophagus",
    "ETbone_L", "ETbone_R", "Eye_L", "Eye_R", "Hippocampus_L", "Hippocampus_R",
    "IAC_L", "IAC_R", "Larynx", "Larynx_Glottic", "Larynx_Supraglot", "Lens_L",
    "Lens_R", "Mandible_L", "Mandible_R", "Mastoid_L", "Mastoid_R", "MiddleEar_L",
    "MiddleEar_R", "OpticNerve_L", "OpticNerve_R", "OralCavity", "Parotid_L",
    "Parotid_R", "PharynxConst", "Pituitary", "SpinalCord", "Submandibular_L",
    "Submandibular_R", "TemporalLobe_L", "TemporalLobe_R", "Thyroid", "TMjoint_L",
    "TMjoint_R", "Trachea", "TympanicCavity_L", "TympanicCavity_R",
    "VestibulSemi_L", "VestibulSemi_R",
]
OAR_IDX: Dict[str, int] = {name: i for i, name in enumerate(SEGRAP_45_OARS)}

# Contours chosen to illustrate both overlapping labels (TemporalLobe inside Brain)
# and extreme multi-scale anatomy (Brain vs. microscopic Cochlea).
OVERLAY_SPECS: List[Tuple[str, str, str]] = [
    ("Brain", "#38BDF8", "Brain (Large)"),
    ("TemporalLobe_L", "#F59E0B", "TemporalLobe_L (Overlap)"),
    ("TemporalLobe_R", "#F59E0B", None),  # Shared color/legend entry with _L
    ("BrainStem", "#F43F5E", "BrainStem (Midline)"),
    ("Cochlea_L", "#10B981", "Cochlea_L/R (Small)"),
    ("Cochlea_R", "#10B981", None),
]


def choose_informative_slice(masks: np.ndarray) -> int:
    """Selects an axial slice showing Brain, TemporalLobe, BrainStem, and Cochlea."""
    n_z = masks.shape[-1]
    scores = np.zeros(n_z, dtype=np.float32)

    has_brain = masks[OAR_IDX["Brain"]].sum(axis=(0, 1)) > 50
    has_tl_l = masks[OAR_IDX["TemporalLobe_L"]].sum(axis=(0, 1)) > 20
    has_tl_r = masks[OAR_IDX["TemporalLobe_R"]].sum(axis=(0, 1)) > 20
    has_bs = masks[OAR_IDX["BrainStem"]].sum(axis=(0, 1)) > 20
    has_coch_l = masks[OAR_IDX["Cochlea_L"]].sum(axis=(0, 1)) > 0
    has_coch_r = masks[OAR_IDX["Cochlea_R"]].sum(axis=(0, 1)) > 0

    scores += 2.0 * has_brain
    scores += 3.0 * has_tl_l + 1.5 * has_tl_r
    scores += 4.0 * has_bs
    scores += 5.0 * (has_coch_l | has_coch_r)
    scores += 3.0 * (has_coch_l & has_coch_r)

    # Tie-break toward slices with larger Cochlea + BrainStem cross-sections
    area_tiebreak = (
        masks[OAR_IDX["Cochlea_L"]].sum(axis=(0, 1))
        + masks[OAR_IDX["Cochlea_R"]].sum(axis=(0, 1))
        + 0.01 * masks[OAR_IDX["BrainStem"]].sum(axis=(0, 1))
    )
    scores += np.clip(area_tiebreak / (area_tiebreak.max() + 1e-6), 0.0, 0.9)
    return int(np.argmax(scores))


def crop_square_head(
    slc_nc: np.ndarray,
    slc_ce: np.ndarray,
    slc_masks: np.ndarray,
    pad: int = 12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tightly crops empty background air around the head into a clean square."""
    fg = (slc_nc > 0.03) | (slc_masks.sum(axis=0) > 0)
    if not fg.any():
        return slc_nc, slc_ce, slc_masks

    ys, xs = np.where(fg)
    H, W = slc_nc.shape
    y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)

    # Expand shorter side so the crop stays square without distorting anatomy
    h, w = y1 - y0, x1 - x0
    side = max(h, w)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0 = max(0, cy - side // 2)
    y1 = min(H, y0 + side)
    y0 = max(0, y1 - side)
    x0 = max(0, cx - side // 2)
    x1 = min(W, x0 + side)
    x0 = max(0, x1 - side)

    return (
        slc_nc[y0:y1, x0:x1],
        slc_ce[y0:y1, x0:x1],
        slc_masks[:, y0:y1, x0:x1],
    )


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    lw: float = 1.4,
    rounding: float = 0.012,
    zorder: int = 2,
    linestyle: str = "-",
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(
    ax: plt.Axes,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    color: str = "#475569",
    lw: float = 1.8,
    rad: float = 0.0,
    zorder: int = 5,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=6.0,head_width=3.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_step_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    accent: str,
    bg: str = "#FFFFFF",
    title_size: float = 8.6,
    body_size: float = 7.7,
) -> None:
    draw_box(ax, x, y, w, h, facecolor=bg, edgecolor=accent, lw=1.3, rounding=0.010, zorder=3)
    # Top accent bar
    draw_box(
        ax, x, y + h - 0.036, w, 0.036,
        facecolor=accent, edgecolor=accent, lw=0.8, rounding=0.008, zorder=4,
    )
    ax.text(
        x + w / 2, y + h - 0.018, title,
        ha="center", va="center", fontsize=title_size, fontweight="bold",
        color="#FFFFFF", zorder=5,
    )
    ax.text(
        x + w / 2, y + (h - 0.036) / 2, body,
        ha="center", va="center", fontsize=body_size, color="#1E293B",
        linespacing=1.32, zorder=5,
    )


def build_figure(
    prep_dir: Path,
    case_id: str,
    out_prefix: Path,
    slice_z: int | None = None,
    rotate_k: int = 1,
) -> None:
    nc_path = prep_dir / f"{case_id}_ncCT.npy"
    ce_path = prep_dir / f"{case_id}_ceCT.npy"
    mask_path = prep_dir / f"{case_id}_masks_packed.npy"
    meta_path = prep_dir / f"{case_id}_meta.json"

    for p in (nc_path, ce_path, mask_path):
        if not p.exists():
            raise FileNotFoundError(f"Required preprocessed file not found: {p}")

    nc = np.load(nc_path).astype(np.float32)
    ce = np.load(ce_path).astype(np.float32)
    packed = np.load(mask_path)
    masks = np.unpackbits(packed, axis=0, bitorder="big")[:45]

    orig_spacing_txt = "~0.55 × 0.55 × 3.0 mm"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        sp = meta.get("orig_spacing") or meta.get("original_spacing")
        if isinstance(sp, (list, tuple)) and len(sp) == 3:
            orig_spacing_txt = f"{sp[0]:.2f} × {sp[1]:.2f} × {sp[2]:.1f} mm"

    z = choose_informative_slice(masks) if slice_z is None else slice_z
    if not (0 <= z < nc.shape[-1]):
        raise ValueError(f"slice_z={z} out of bounds for depth {nc.shape[-1]}")

    # Extract axial slice and orient anterior-up (rot90 by rotate_k)
    slc_nc = np.rot90(nc[:, :, z], k=rotate_k)
    slc_ce = np.rot90(ce[:, :, z], k=rotate_k)
    slc_masks = np.stack([np.rot90(masks[i, :, :, z], k=rotate_k) for i in range(45)], axis=0)
    slc_nc, slc_ce, slc_masks = crop_square_head(slc_nc, slc_ce, slc_masks, pad=12)

    present_oars = [
        name for name, _, _ in OVERLAY_SPECS if slc_masks[OAR_IDX[name]].any()
    ]
    print(f"[{case_id}] Selected axial slice z={z}/{nc.shape[-1]-1} | Visible target OARs: {present_oars}")

    # -------------------------------------------------------------------------
    # Create Master Canvas (16.5 x 9.2 inches -> 0..1 normalized coordinates)
    # -------------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,  # TrueType editable text in PDF
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(16.5, 9.2), facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Title Bar
    ax.text(
        0.50, 0.968,
        "End-to-End 3D Head-and-Neck CT Segmentation Workflow Under Label Scarcity",
        ha="center", va="center", fontsize=14.5, fontweight="bold", color="#0F172A",
    )
    ax.text(
        0.50, 0.938,
        f"Example walkthrough for test patient {case_id} (axial slice z = {z} at 1.5 mm RAS) across supervised nnU-Net and foundation NV-Segment-CT tracks",
        ha="center", va="center", fontsize=9.6, color="#475569",
    )

    # =========================================================================
    # COLUMN 1: Paired Input CT Scans (x = 0.015 .. 0.205)
    # =========================================================================
    draw_box(ax, 0.015, 0.165, 0.190, 0.745, facecolor="#F8FAFC", edgecolor="#94A3B8", lw=1.5, rounding=0.014)
    draw_box(ax, 0.015, 0.865, 0.190, 0.045, facecolor="#334155", edgecolor="#334155", lw=1.0, rounding=0.012)
    ax.text(0.110, 0.8875, "1. Input CT Pair", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#FFFFFF")

    # ncCT slice axes
    ax.text(0.110, 0.844, "Non-Contrast CT (ncCT)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1E293B")
    ax_nc = fig.add_axes([0.032, 0.578, 0.156, 0.250])
    ax_nc.imshow(slc_nc, cmap="gray", vmin=0.0, vmax=1.0, aspect="equal")
    ax_nc.set_xticks([])
    ax_nc.set_yticks([])
    for sp in ax_nc.spines.values():
        sp.set_edgecolor("#64748B")
        sp.set_linewidth(1.2)

    # ceCT slice axes
    ax.text(0.110, 0.546, "Contrast-Enhanced CT (ceCT)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1E293B")
    ax_ce = fig.add_axes([0.032, 0.280, 0.156, 0.250])
    ax_ce.imshow(slc_ce, cmap="gray", vmin=0.0, vmax=1.0, aspect="equal")
    ax_ce.set_xticks([])
    ax_ce.set_yticks([])
    for sp in ax_ce.spines.values():
        sp.set_edgecolor("#64748B")
        sp.set_linewidth(1.2)

    # Input metadata badge
    draw_box(ax, 0.025, 0.180, 0.170, 0.082, facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=1.1, rounding=0.008, zorder=3)
    ax.text(
        0.110, 0.221,
        f"Patient: {case_id}\nNative: {orig_spacing_txt}\nTargets: 45 OARs (GTVs excl.)",
        ha="center", va="center", fontsize=7.6, color="#334155", linespacing=1.35, zorder=4,
    )

    # =========================================================================
    # COLUMN 2A (TOP SWIMLANE): Supervised Baseline — nnU-Net (y = 0.555 .. 0.910)
    # =========================================================================
    draw_box(ax, 0.240, 0.555, 0.515, 0.355, facecolor="#EFF6FF", edgecolor="#2563EB", lw=1.5, rounding=0.014)
    draw_box(ax, 0.240, 0.865, 0.515, 0.045, facecolor="#1D4ED8", edgecolor="#1D4ED8", lw=1.0, rounding=0.012)
    ax.text(
        0.4975, 0.8875,
        "2A. Supervised Baseline Track — nnU-Net (3d_fullres, Trained from Scratch)",
        ha="center", va="center", fontsize=10.0, fontweight="bold", color="#FFFFFF",
    )

    nn_y, nn_h = 0.585, 0.250
    draw_step_card(
        ax, 0.254, nn_y, 0.148, nn_h,
        title="2-Channel Input",
        body="Stack co-registered\nncCT (0000) + ceCT (0001)\ninto synchronized 2-ch\n3D volume per patient",
        accent="#2563EB",
    )
    draw_step_card(
        ax, 0.424, nn_y, 0.148, nn_h,
        title="Auto Fingerprinting",
        body="Anisotropic resampling\nto median spacing;\nper-channel CT clipping\n& z-score normalization",
        accent="#2563EB",
    )
    draw_step_card(
        ax, 0.594, nn_y, 0.148, nn_h,
        title="5-Fold Ensemble",
        body="Internal 5-fold CV\n(mirroring disabled);\nregion-based sigmoids\n→ 45-OAR binary masks",
        accent="#2563EB",
    )
    draw_arrow(ax, (0.402, nn_y + nn_h / 2), (0.424, nn_y + nn_h / 2), color="#1D4ED8")
    draw_arrow(ax, (0.572, nn_y + nn_h / 2), (0.594, nn_y + nn_h / 2), color="#1D4ED8")

    # =========================================================================
    # COLUMN 2B (BOTTOM SWIMLANE): Foundation Model — NV-Segment-CT (y = 0.165 .. 0.525)
    # =========================================================================
    draw_box(ax, 0.240, 0.165, 0.515, 0.360, facecolor="#FFF7ED", edgecolor="#EA580C", lw=1.5, rounding=0.014)
    draw_box(ax, 0.240, 0.480, 0.515, 0.045, facecolor="#C2410C", edgecolor="#C2410C", lw=1.0, rounding=0.012)
    ax.text(
        0.4975, 0.5025,
        "2B. Foundation Model Track — NV-Segment-CT (VISTA3D Pretrained Backbone)",
        ha="center", va="center", fontsize=10.0, fontweight="bold", color="#FFFFFF",
    )

    nv_y, nv_h = 0.195, 0.255
    nv_w = 0.112
    nv_xs = [0.252, 0.378, 0.504, 0.630]

    draw_step_card(
        ax, nv_xs[0], nv_y, nv_w, nv_h,
        title="1-Ch Inputs",
        body="Process ncCT &\nceCT separately\nas independent\n1-ch volumes\n(2N train scans)",
        accent="#EA580C",
        title_size=8.2,
        body_size=7.4,
    )
    draw_step_card(
        ax, nv_xs[1], nv_y, nv_w, nv_h,
        title="Preprocess",
        body="RAS orient;\n1.5 mm isotropic;\nnative CT window\n[-963.8, 1053.7]\nHU → [0, 1]",
        accent="#EA580C",
        title_size=8.2,
        body_size=7.4,
    )
    draw_step_card(
        ax, nv_xs[2], nv_y, nv_w, nv_h,
        title="Fine-Tune & SWI",
        body="Frozen SegResNet\n+ tuned auto head;\nType A/B/C init;\n128³ sliding-\nwindow inference",
        accent="#EA580C",
        title_size=8.2,
        body_size=7.4,
    )
    draw_step_card(
        ax, nv_xs[3], nv_y, nv_w, nv_h,
        title="Phase Fusion",
        body="Voxel-wise avg of\nncCT & ceCT\nsigmoid maps;\nthreshold at 0.5\n→ 1 patient mask",
        accent="#EA580C",
        title_size=8.2,
        body_size=7.4,
    )
    for i in range(3):
        draw_arrow(
            ax,
            (nv_xs[i] + nv_w, nv_y + nv_h / 2),
            (nv_xs[i + 1], nv_y + nv_h / 2),
            color="#C2410C",
        )

    # Branching Arrows: Column 1 -> Column 2A & Column 2B
    draw_arrow(ax, (0.205, 0.70), (0.240, 0.73), color="#1D4ED8", lw=2.2)
    draw_arrow(ax, (0.205, 0.39), (0.240, 0.35), color="#C2410C", lw=2.2)

    # =========================================================================
    # COLUMN 3: Shared 45-OAR Reference Overlay & Evaluation (x = 0.790 .. 0.985)
    # =========================================================================
    draw_box(ax, 0.790, 0.165, 0.195, 0.745, facecolor="#F0FDF4", edgecolor="#16A34A", lw=1.5, rounding=0.014)
    draw_box(ax, 0.790, 0.865, 0.195, 0.045, facecolor="#15803D", edgecolor="#15803D", lw=1.0, rounding=0.012)
    ax.text(0.8875, 0.8875, "3. Shared Evaluation", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#FFFFFF")

    # Ground-truth overlapping contour thumbnail
    ax.text(0.8875, 0.844, "Overlapping & Multi-Scale OARs", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#14532D")
    ax_ov = fig.add_axes([0.810, 0.578, 0.155, 0.250])
    ax_ov.imshow(slc_nc, cmap="gray", vmin=0.0, vmax=1.0, aspect="equal")

    legend_handles: List[Line2D] = []
    seen_labels = set()
    for name, color, label in OVERLAY_SPECS:
        m = slc_masks[OAR_IDX[name]]
        if m.any():
            ax_ov.contour(m, levels=[0.5], colors=[color], linewidths=1.45)
            if label and label not in seen_labels:
                legend_handles.append(Line2D([0], [0], color=color, lw=2.0, label=label))
                seen_labels.add(label)

    ax_ov.set_xticks([])
    ax_ov.set_yticks([])
    for sp in ax_ov.spines.values():
        sp.set_edgecolor("#16A34A")
        sp.set_linewidth(1.4)

    # Compact legend box directly under overlay
    draw_box(ax, 0.802, 0.452, 0.171, 0.112, facecolor="#FFFFFF", edgecolor="#BBF7D0", lw=1.0, rounding=0.008, zorder=3)
    if legend_handles:
        leg = ax.legend(
            handles=legend_handles,
            loc="center",
            bbox_to_anchor=(0.8875, 0.508),
            frameon=False,
            fontsize=7.1,
            handlelength=1.4,
            labelspacing=0.45,
        )
        leg.set_zorder(5)

    draw_arrow(ax, (0.8875, 0.450), (0.8875, 0.415), color="#15803D", lw=1.8)

    # Shared Quantitative Evaluation Card
    draw_step_card(
        ax, 0.802, 0.180, 0.171, 0.232,
        title="Held-Out Test Metrics",
        body=(
            "Compare against identical\n"
            "45 binary OAR masks\n"
            "• Per-organ DSC & HD95\n"
            "• 45-OAR Macro-Average\n"
            "• Paired Wilcoxon (N=20)\n"
            "• Stratify: Size & Type A/B/C"
        ),
        accent="#16A34A",
        title_size=8.4,
        body_size=7.4,
    )

    # Converging Arrows: Column 2A & Column 2B -> Column 3
    draw_arrow(ax, (0.755, 0.72), (0.790, 0.70), color="#1D4ED8", lw=2.2)
    draw_arrow(ax, (0.755, 0.33), (0.790, 0.30), color="#C2410C", lw=2.2)

    # =========================================================================
    # BOTTOM FOOTER BANNER: Label-Scarcity Regimes (Aims I - III) (y = 0.02 .. 0.135)
    # =========================================================================
    draw_box(ax, 0.015, 0.020, 0.970, 0.118, facecolor="#F8FAFC", edgecolor="#64748B", lw=1.3, rounding=0.012)
    draw_box(ax, 0.015, 0.020, 0.125, 0.118, facecolor="#334155", edgecolor="#334155", lw=1.0, rounding=0.010)
    ax.text(
        0.0775, 0.079,
        "Training Regimes\nEvaluated\n(Aims I–III)",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#FFFFFF", linespacing=1.3,
    )

    aim_cards = [
        (
            0.152, 0.268, "#2563EB",
            "Aim I — Patient-Level Scarcity (Dense)",
            "Nested fully labeled budgets N ∈ {5, 10, 20, 40, 60, 80}\n"
            "Example: 5 full patients × 45 OARs = 225 masks (5/OAR)",
        ),
        (
            0.432, 0.268, "#0D9488",
            "Aim II — Distributed Budget (Sparse vs. Dense)",
            "Matched total & per-organ mask counts across cohorts\n"
            "Example: 15 partial patients × 15 OARs = 225 masks (5/OAR)",
        ),
        (
            0.712, 0.262, "#7C3AED",
            "Aim III — Value of Pretraining (Controlled)",
            "Pretrained vs. scratch NV-Segment-CT at N ∈ {5, 20, 80}\n"
            "Isolates ΔDSC_pretrain stratified by size & Type A/B/C",
        ),
    ]
    for cx, cw, accent, title, desc in aim_cards:
        draw_box(ax, cx, 0.032, cw, 0.094, facecolor="#FFFFFF", edgecolor=accent, lw=1.2, rounding=0.008, zorder=3)
        ax.text(cx + cw / 2, 0.104, title, ha="center", va="center", fontsize=8.3, fontweight="bold", color=accent, zorder=4)
        ax.text(cx + cw / 2, 0.060, desc, ha="center", va="center", fontsize=7.4, color="#334155", linespacing=1.32, zorder=4)

    # Save vector PDF + 300-dpi PNG
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_prefix.with_suffix(".pdf")
    png_path = out_prefix.with_suffix(".png")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved vector PDF -> {pdf_path}")
    print(f"Saved 300-dpi PNG -> {png_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Section 1.4 end-to-end overview figure.")
    parser.add_argument(
        "--prep-dir",
        type=Path,
        default=Path("/expanse/lustre/scratch/mjung3/temp_project/segrap_nv_project/preprocessed_v2"),
        help="Directory containing preprocessed *_ncCT.npy, *_ceCT.npy, and *_masks_packed.npy files.",
    )
    parser.add_argument("--case-id", type=str, default="segrap_0000", help="Patient case ID to visualize.")
    parser.add_argument(
        "--out-prefix",
        type=Path,
        default=Path.home() / "nvsegmentct/results_aim1/fig_section1_4_overview",
        help="Output path prefix (writes .pdf and .png).",
    )
    parser.add_argument(
        "--slice-z",
        type=int,
        default=None,
        help="Optional manual axial slice index override (auto-selected if omitted).",
    )
    parser.add_argument(
        "--rotate-k",
        type=int,
        default=1,
        help="Number of 90-degree counterclockwise rotations for axial display (default: 1).",
    )
    args = parser.parse_args()
    build_figure(args.prep_dir, args.case_id, args.out_prefix, args.slice_z, args.rotate_k)


if __name__ == "__main__":
    main()
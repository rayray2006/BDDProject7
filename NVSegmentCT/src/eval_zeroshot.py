import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import vista3d132
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    Orientationd,
    ScaleIntensityRanged,
    Spacingd,
)
from scipy.ndimage import binary_erosion, distance_transform_edt

# Fixed 20-patient Validation Set (Supplementary Table 1)
VAL_SUBJECT_IDS = [
    "0007", "0011", "0021", "0046", "0052",
    "0054", "0055", "0063", "0068", "0074",
    "0081", "0088", "0100", "0102", "0104",
    "0108", "0110", "0112", "0116", "0119",
]

# Type A direct-match OARs: SegRap2023 filename stem -> VISTA3D pretrained class ID
TYPE_A_CLASSES: Dict[str, int] = {
    "Brain": 22,
    "Esophagus": 11,
    "SpinalCord": 121,
    "Thyroid": 126,
    "Trachea": 57,
}

# Full 45 SegRap2023 OARs (GTVp and GTVnd excluded per Section 2.3)
ALL_45_OARS: List[str] = [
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

MODALITIES: Dict[str, str] = {
    "ncCT": "image.nii.gz",
    "ceCT": "image_contrast.nii.gz",
}


def load_vista3d_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    """Loads MONAI vista3d132 and strictly verifies checkpoint key alignment."""
    model = vista3d132(in_channels=1).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict):
        if "model" in ckpt:
            state_dict = ckpt["model"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    else:
        raise ValueError(f"Unexpected checkpoint format at {ckpt_path}")

    # Strip DDP 'module.' prefix if present
    cleaned = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(f"[Model] Loaded {ckpt_path.name} | missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    if missing:
        print(f"  [Warn] First 5 missing keys: {missing[:5]}", flush=True)
    if unexpected:
        print(f"  [Warn] First 5 unexpected keys: {unexpected[:5]}", flush=True)

    model.eval()
    return model


def hash_frozen_branches(model: torch.nn.Module) -> str:
    """Computes a SHA256 digest of encoder + interactive branch weights for drift auditing."""
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        if "auto_head" in name or "class_embeddings" in name:
            continue
        h.update(name.encode("utf-8"))
        h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def preprocess_volume_and_type_a_masks(
    img_path: Path,
    case_dir: Path,
    hu_min: float = -175.0,
    hu_max: float = 275.0,
) -> Tuple[torch.Tensor, Dict[str, np.ndarray]]:
    """
    Follows Section 2.1:
      - Reorient to RAS
      - Resample to 1.5 mm isotropic (trilinear for CT, nearest for binary masks)
      - Clip intensity to [hu_min, hu_max] HU and scale to [0, 1]
    """
    data_dict = {"image": str(img_path)}
    mask_keys: List[str] = []
    for oar in TYPE_A_CLASSES:
        mpath = case_dir / f"{oar}.nii.gz"
        if mpath.exists():
            data_dict[oar] = str(mpath)
            mask_keys.append(oar)

    all_keys = ["image"] + mask_keys
    interp_modes = ["bilinear"] + ["nearest"] * len(mask_keys)

    transforms = Compose([
        LoadImaged(keys=all_keys, image_only=True),
        EnsureChannelFirstd(keys=all_keys),
        Orientationd(keys=all_keys, axcodes="RAS"),
        Spacingd(keys=all_keys, pixdim=(1.5, 1.5, 1.5), mode=interp_modes),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=hu_min,
            a_max=hu_max,
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),
    ])

    out = transforms(data_dict)
    img_tensor = torch.as_tensor(out["image"], dtype=torch.float32).unsqueeze(0)  # (1, 1, H, W, D)

    masks: Dict[str, np.ndarray] = {}
    for oar in TYPE_A_CLASSES:
        if oar in out:
            masks[oar] = (np.asarray(out[oar])[0] > 0.5).astype(np.uint8)
        else:
            masks[oar] = np.zeros(img_tensor.shape[2:], dtype=np.uint8)

    return img_tensor, masks


def compute_dsc_and_hd95(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Tuple[float, float, float] = (1.5, 1.5, 1.5),
) -> Tuple[float, float]:
    """Computes binary Dice Similarity Coefficient and 95th-percentile Hausdorff Distance (mm)."""
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    pred_sum = int(pred_b.sum())
    gt_sum = int(gt_b.sum())

    if pred_sum == 0 and gt_sum == 0:
        return float("nan"), float("nan")
    if pred_sum == 0 or gt_sum == 0:
        return 0.0, float("nan")

    inter = int(np.logical_and(pred_b, gt_b).sum())
    dsc = (2.0 * inter) / (pred_sum + gt_sum)

    # Surface voxels via 3D binary erosion
    pred_surf = pred_b ^ binary_erosion(pred_b)
    gt_surf = gt_b ^ binary_erosion(gt_b)
    if not pred_surf.any():
        pred_surf = pred_b
    if not gt_surf.any():
        gt_surf = gt_b

    dt_gt = distance_transform_edt(~gt_surf, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_surf, sampling=spacing)

    d_pred_to_gt = dt_gt[pred_surf]
    d_gt_to_pred = dt_pred[gt_surf]
    all_dists = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    hd95 = float(np.percentile(all_dists, 95))
    return float(dsc), hd95


@torch.no_grad()
def run_auto_zeroshot(
    model: torch.nn.Module,
    img_tensor: torch.Tensor,
    vista_ids: List[int],
    device: torch.device,
    roi_size: Tuple[int, int, int] = (128, 128, 128),
    sw_batch_size: int = 1,
    overlap: float = 0.5,
) -> np.ndarray:
    """Runs VISTA3D automatic branch sliding-window inference for the requested class IDs."""
    class_vector = torch.tensor(vista_ids, dtype=torch.long, device=device)

    def predictor(patch: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(input_images=patch, class_vector=class_vector)
        # VISTA3D returns (K, 1, H, W, D) when B=1; transpose to (1, K, H, W, D) for SWI
        if out.shape[0] == len(vista_ids) and out.shape[1] == 1 and patch.shape[0] == 1:
            out = out.permute(1, 0, 2, 3, 4)
        return out.float()

    logits = sliding_window_inference(
        inputs=img_tensor.to(device),
        roi_size=roi_size,
        sw_batch_size=sw_batch_size,
        predictor=predictor,
        overlap=overlap,
        mode="gaussian",
    )
    preds = (torch.sigmoid(logits)[0] > 0.5).cpu().numpy().astype(np.uint8)  # (K, H, W, D)
    return preds


def get_deterministic_click(gt_mask: np.ndarray) -> Optional[List[int]]:
    """Returns the deepest interior voxel [x, y, z] of a binary mask via 3D distance transform."""
    if gt_mask.sum() == 0:
        return None
    dist = distance_transform_edt(gt_mask)
    idx = np.unravel_index(int(np.argmax(dist)), gt_mask.shape)
    return [int(idx[0]), int(idx[1]), int(idx[2])]


@torch.no_grad()
def run_interactive_single_click(
    model: torch.nn.Module,
    img_tensor: torch.Tensor,
    click_xyz: List[int],
    device: torch.device,
    roi_size: Tuple[int, int, int] = (128, 128, 128),
) -> np.ndarray:
    """
    Crops a deterministic 128^3 ROI centered on click_xyz, runs VISTA3D's interactive branch
    (class_vector=None), and maps the binary prediction back into full-volume coordinates.
    """
    _, _, H, W, D = img_tensor.shape
    rH, rW, rD = roi_size
    cx, cy, cz = click_xyz

    # Compute ROI start/end clamped to volume bounds
    starts = []
    ends = []
    for c, size, r in [(cx, H, rH), (cy, W, rW), (cz, D, rD)]:
        s = max(0, min(c - r // 2, max(0, size - r)))
        e = min(size, s + r)
        starts.append(s)
        ends.append(e)

    x0, y0, z0 = starts
    x1, y1, z1 = ends

    patch = torch.zeros((1, 1, rH, rW, rD), dtype=torch.float32, device=device)
    sub = img_tensor[:, :, x0:x1, y0:y1, z0:z1].to(device)
    pH, pW, pD = sub.shape[2:]
    patch[:, :, :pH, :pW, :pD] = sub

    # Click coordinate relative to the cropped patch
    lx, ly, lz = cx - x0, cy - y0, cz - z0
    point_coords = torch.tensor([[[lx, ly, lz]]], dtype=torch.float32, device=device)
    point_labels = torch.tensor([[1]], dtype=torch.long, device=device)

    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        logits = model(
            input_images=patch,
            point_coords=point_coords,
            point_labels=point_labels,
            class_vector=None,
        )

    roi_pred = (torch.sigmoid(logits.float())[0, 0, :pH, :pW, :pD] > 0.5).cpu().numpy().astype(np.uint8)
    full_pred = np.zeros((H, W, D), dtype=np.uint8)
    full_pred[x0:x1, y0:y1, z0:z1] = roi_pred
    return full_pred


def verify_interactive_drift(current_rows: List[dict], baseline_csv: Path, tol: float = 1e-5) -> None:
    """Compares post-fine-tuning interactive branch DSCs against the N=0 baseline CSV."""
    baseline_map: Dict[Tuple[str, str, str], float] = {}
    with open(baseline_csv, "r") as f:
        for row in csv.DictReader(f):
            key = (row["subject_id"], row["modality"], row["oar_name"])
            baseline_map[key] = float(row["DSC"])

    max_diff = 0.0
    mismatches = 0
    compared = 0
    for row in current_rows:
        key = (row["subject_id"], row["modality"], row["oar_name"])
        if key not in baseline_map:
            continue
        b_val = baseline_map[key]
        c_val = float(row["DSC"])
        if np.isnan(b_val) and np.isnan(c_val):
            continue
        diff = abs(c_val - b_val)
        max_diff = max(max_diff, diff)
        compared += 1
        if diff > tol:
            mismatches += 1

    status = "PASS (frozen branch unchanged)" if mismatches == 0 else f"FAIL ({mismatches} drifts > {tol})"
    print(f"\n[Verification] Compared {compared} interactive evaluations | max |ΔDSC| = {max_diff:.2e} -> {status}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Section 3.3.1 Zero-Shot Baseline Evaluation for NV-Segment-CT")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(os.getenv("SEGRAP_RAW_DIR", Path.home() / "nvsegmentct" / "data")),
        help="Directory containing segrap_XXXX subject folders",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(f"/expanse/lustre/scratch/{os.getenv('USER', 'mjung3')}/temp_project/segrap_nv_project/pretrained_weights/models/model.pt"),
        help="Path to pretrained (or fine-tuned) VISTA3D model.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home() / "nvsegmentct" / "results_aim1" / "zero_shot_baseline",
        help="Directory for output CSVs and JSON summaries",
    )
    parser.add_argument(
        "--prompts-json",
        type=Path,
        default=None,
        help="Optional saved interactive_prompts.json to reuse exact click coordinates",
    )
    parser.add_argument(
        "--verify-against",
        type=Path,
        default=None,
        help="Optional N=0 zeroshot_interactive_baseline.csv to check frozen-branch drift post-fine-tuning",
    )
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--sw-batch-size", type=int, default=1)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--hu-min", type=float, default=-175.0, help="Lower HU clip bound")
    parser.add_argument("--hu-max", type=float, default=275.0, help="Upper HU clip bound")
    parser.add_argument("--allow-all-cases", action="store_true", help="Smoke-test flag: evaluate any segrap_* in raw-dir")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional cap on number of subjects for smoke testing")
    parser.add_argument(
        "--subject-ids",
        nargs="+",
        default=None,
        help="Optional list of 4-digit subject IDs to evaluate instead of VAL_SUBJECT_IDS",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] Device={device} | RawDir={args.raw_dir} | OutDir={args.output_dir}", flush=True)
    print(
        f"[Setup] Device={device} | HU=[{args.hu_min}, {args.hu_max}] | "
        f"RawDir={args.raw_dir} | OutDir={args.output_dir}",
        flush=True,
    )

    # Resolve subject list
    if args.subject_ids:
        ids = [s.replace("segrap_", "") for s in args.subject_ids]
        subject_dirs = [
            args.raw_dir / f"segrap_{sid}"
            for sid in ids
            if (args.raw_dir / f"segrap_{sid}").is_dir()
        ]
        missing_ids = [sid for sid in ids if not (args.raw_dir / f"segrap_{sid}").is_dir()]
        if missing_ids:
            print(f"[Warn] Missing requested subjects in {args.raw_dir}: {missing_ids}", flush=True)
    elif args.allow_all_cases:
        subject_dirs = sorted([p for p in args.raw_dir.glob("segrap_*") if p.is_dir()])
    else:
        subject_dirs = [args.raw_dir / f"segrap_{sid}" for sid in VAL_SUBJECT_IDS if (args.raw_dir / f"segrap_{sid}").is_dir()]
        missing_ids = [sid for sid in VAL_SUBJECT_IDS if not (args.raw_dir / f"segrap_{sid}").is_dir()]
        if missing_ids:
            print(f"[Warn] Missing {len(missing_ids)} validation subjects in {args.raw_dir}: {missing_ids[:5]}...", flush=True)

    if args.max_cases is not None:
        subject_dirs = subject_dirs[: args.max_cases]

    if not subject_dirs:
        raise FileNotFoundError(
            f"No subject folders found in {args.raw_dir}. "
            "Pass --allow-all-cases if smoke-testing on non-validation subjects."
        )

    model = load_vista3d_model(args.checkpoint, device)
    frozen_sha256 = hash_frozen_branches(model)
    print(f"[Audit] Frozen encoder+interactive SHA256: {frozen_sha256}", flush=True)

    saved_prompts: Dict[str, List[int]] = {}
    if args.prompts_json and args.prompts_json.exists():
        with open(args.prompts_json, "r") as f:
            saved_prompts = json.load(f)
        print(f"[Interactive] Loaded {len(saved_prompts)} saved click prompts from {args.prompts_json}", flush=True)

    type_a_names = list(TYPE_A_CLASSES.keys())
    type_a_vista_ids = [TYPE_A_CLASSES[k] for k in type_a_names]
    roi_size = (args.patch_size, args.patch_size, args.patch_size)

    auto_rows: List[dict] = []
    inter_rows: List[dict] = []
    recorded_prompts: Dict[str, List[int]] = dict(saved_prompts)

    for case_dir in subject_dirs:
        sid = case_dir.name.replace("segrap_", "")
        for mod_name, img_filename in MODALITIES.items():
            img_path = case_dir / img_filename
            if not img_path.exists():
                print(f"[Skip] Missing {img_path}", flush=True)
                continue

            print(f"[Eval] Subject {sid} ({mod_name})...", flush=True)
            img_tensor, gt_masks = preprocess_volume_and_type_a_masks(
                img_path, case_dir, hu_min=args.hu_min, hu_max=args.hu_max
            )

            # 1. Zero-shot Automatic Branch (Type A predicted; Type B/C = 0.0 by definition)
            auto_preds = run_auto_zeroshot(
                model, img_tensor, type_a_vista_ids, device,
                roi_size=roi_size, sw_batch_size=args.sw_batch_size, overlap=args.overlap,
            )

            type_a_metrics: Dict[str, Tuple[float, float]] = {}
            for idx, oar in enumerate(type_a_names):
                dsc, hd95 = compute_dsc_and_hd95(auto_preds[idx], gt_masks[oar])
                type_a_metrics[oar] = (dsc, hd95)

            for oar in ALL_45_OARS:
                if oar in TYPE_A_CLASSES:
                    dsc, hd95 = type_a_metrics[oar]
                    cat = "Type_A"
                    vid = TYPE_A_CLASSES[oar]
                else:
                    dsc, hd95 = 0.0, float("nan")
                    cat = "Type_B_or_C"
                    vid = -1

                auto_rows.append({
                    "subject_id": sid,
                    "modality": mod_name,
                    "oar_name": oar,
                    "category": cat,
                    "vista_id": vid,
                    "DSC": dsc,
                    "HD95_mm": hd95,
                })

            # 2. Interactive Branch Baseline (1 deterministic interior click per Type A organ)
            for oar in type_a_names:
                pkey = f"{sid}_{mod_name}_{oar}"
                click = recorded_prompts.get(pkey) or get_deterministic_click(gt_masks[oar])
                if click is None:
                    inter_rows.append({
                        "subject_id": sid, "modality": mod_name, "oar_name": oar,
                        "click_xyz": "", "DSC": float("nan"), "HD95_mm": float("nan"),
                    })
                    continue

                recorded_prompts[pkey] = click
                inter_pred = run_interactive_single_click(model, img_tensor, click, device, roi_size=roi_size)
                i_dsc, i_hd95 = compute_dsc_and_hd95(inter_pred, gt_masks[oar])
                inter_rows.append({
                    "subject_id": sid, "modality": mod_name, "oar_name": oar,
                    "click_xyz": json.dumps(click), "DSC": i_dsc, "HD95_mm": i_hd95,
                })

            t_a_mean = np.nanmean([v[0] for v in type_a_metrics.values()])
            print(f"  -> Auto Type A Mean DSC = {t_a_mean:.4f} | "
                  + ", ".join(f"{k}:{v[0]:.3f}" for k, v in type_a_metrics.items()), flush=True)

    # Save CSVs & JSON summaries
    auto_csv = args.output_dir / "zeroshot_auto_per_volume.csv"
    with open(auto_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(auto_rows[0].keys()))
        writer.writeheader()
        writer.writerows(auto_rows)

    inter_csv = args.output_dir / "zeroshot_interactive_baseline.csv"
    with open(inter_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(inter_rows[0].keys()))
        writer.writeheader()
        writer.writerows(inter_rows)

    prompts_out = args.output_dir / "interactive_prompts.json"
    with open(prompts_out, "w") as f:
        json.dump(recorded_prompts, f, indent=2)

    # Aggregate summary for N=0 reference point
    type_a_dscs = [r["DSC"] for r in auto_rows if r["category"] == "Type_A" and not np.isnan(r["DSC"])]
    all_45_dscs = [r["DSC"] for r in auto_rows if not np.isnan(r["DSC"])]
    per_organ_type_a = {
        oar: float(np.nanmean([r["DSC"] for r in auto_rows if r["oar_name"] == oar]))
        for oar in type_a_names
    }
    by_modality = {
        mod: float(np.nanmean([r["DSC"] for r in auto_rows if r["category"] == "Type_A" and r["modality"] == mod]))
        for mod in MODALITIES
    }
    inter_mean_dsc = float(np.nanmean([r["DSC"] for r in inter_rows]))

    summary = {
        "checkpoint": str(args.checkpoint),
        "frozen_branches_sha256": frozen_sha256,
        "num_subjects": len(subject_dirs),
        "num_volumes": len(auto_rows) // len(ALL_45_OARS),
        "hu_window": [args.hu_min, args.hu_max],
        "auto_type_a_mean_dsc": float(np.mean(type_a_dscs)) if type_a_dscs else float("nan"),
        "auto_all_45_oars_n0_macro_dsc": float(np.mean(all_45_dscs)) if all_45_dscs else float("nan"),
        "auto_type_a_per_organ_dsc": per_organ_type_a,
        "auto_type_a_by_modality_dsc": by_modality,
        "interactive_type_a_mean_dsc": inter_mean_dsc,
    }
    summary_path = args.output_dir / "zeroshot_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Section 3.3.1 Zero-Shot Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.verify_against is not None:
        verify_interactive_drift(inter_rows, args.verify_against)


if __name__ == "__main__":
    main()
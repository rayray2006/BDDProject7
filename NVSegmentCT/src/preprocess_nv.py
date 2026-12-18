from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
from monai.data import MetaTensor
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    Orientationd,
    ScaleIntensityRanged,
    Spacingd,
)

# -------------------------------------------------------------------------
# 1. Proposal Constants: 45 OARs + 2 GTVs (Section 2.1 & 2.3)
# -------------------------------------------------------------------------
SEGRAP_45_OARS: List[str] = [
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

# Channel 45 = GTVnx (raw filename GTVp.nii.gz or GTVnx.nii.gz), Channel 46 = GTVnd
GTV_CHANNELS: List[Tuple[str, List[str]]] = [
    ("GTVnx", ["GTVp.nii.gz", "GTVnx.nii.gz"]),
    ("GTVnd", ["GTVnd.nii.gz"]),
]

ALL_47_CHANNELS: List[str] = SEGRAP_45_OARS + [name for name, _ in GTV_CHANNELS]
LOSS_MASK_47: List[float] = [1.0] * len(SEGRAP_45_OARS) + [0.0] * len(GTV_CHANNELS)

# -------------------------------------------------------------------------
# 2. Supplementary Table 1: Exact Nested Splits + Fixed Val/Test
# -------------------------------------------------------------------------
VAL_IDS: List[str] = [
    "0007", "0011", "0021", "0046", "0052", "0054", "0055", "0063", "0068", "0074",
    "0081", "0088", "0100", "0102", "0104", "0108", "0110", "0112", "0116", "0119",
]

TEST_IDS: List[str] = [
    "0000", "0003", "0004", "0018", "0019", "0031", "0048", "0056", "0069", "0071",
    "0076", "0077", "0079", "0082", "0084", "0086", "0087", "0092", "0096", "0103",
]

NESTED_SPLIT_INCREMENTS: Dict[str, Dict[int, List[str]]] = {
    "A": {
        5:  ["0023", "0070", "0085", "0089", "0099"],
        10: ["0025", "0034", "0051", "0057", "0090"],
        20: ["0020", "0039", "0044", "0049", "0059", "0062", "0072", "0095", "0109", "0115"],
        40: ["0001", "0012", "0013", "0015", "0017", "0026", "0028", "0032", "0035", "0040",
             "0041", "0045", "0050", "0061", "0066", "0067", "0073", "0078", "0080", "0093"],
        60: ["0002", "0008", "0022", "0029", "0038", "0042", "0043", "0047", "0053", "0060",
             "0075", "0083", "0091", "0098", "0101", "0106", "0111", "0113", "0114", "0117"],
        80: ["0005", "0006", "0009", "0010", "0014", "0016", "0024", "0027", "0030", "0033",
             "0036", "0037", "0058", "0064", "0065", "0094", "0097", "0105", "0107", "0118"],
    },
    "B": {
        5:  ["0009", "0043", "0066", "0067", "0091"],
        10: ["0050", "0061", "0094", "0097", "0109"],
        20: ["0008", "0013", "0022", "0035", "0041", "0044", "0049", "0064", "0075", "0118"],
        40: ["0012", "0020", "0027", "0039", "0040", "0045", "0053", "0058", "0062", "0070",
             "0072", "0073", "0078", "0080", "0085", "0089", "0098", "0099", "0106", "0113"],
        60: ["0001", "0005", "0010", "0015", "0016", "0017", "0025", "0028", "0029", "0030",
             "0034", "0037", "0059", "0060", "0083", "0090", "0105", "0114", "0115", "0117"],
        80: ["0002", "0006", "0014", "0023", "0024", "0026", "0032", "0033", "0036", "0038",
             "0042", "0047", "0051", "0057", "0065", "0093", "0095", "0101", "0107", "0111"],
    },
    "C": {
        5:  ["0022", "0029", "0034", "0065", "0073"],
        10: ["0010", "0017", "0040", "0059", "0113"],
        20: ["0001", "0013", "0023", "0047", "0060", "0067", "0072", "0078", "0111", "0114"],
        40: ["0002", "0006", "0024", "0027", "0028", "0035", "0039", "0042", "0043", "0044",
             "0045", "0049", "0057", "0058", "0064", "0070", "0075", "0095", "0098", "0105"],
        60: ["0005", "0008", "0009", "0014", "0025", "0026", "0030", "0032", "0033", "0036",
             "0037", "0041", "0053", "0062", "0066", "0089", "0090", "0091", "0107", "0117"],
        80: ["0012", "0015", "0016", "0020", "0038", "0050", "0051", "0061", "0080", "0083",
             "0085", "0093", "0094", "0097", "0099", "0101", "0106", "0109", "0115", "0118"],
    },
}


def build_nested_splits() -> Dict[str, Dict[int, List[str]]]:
    """Constructs and validates cumulative nested splits from Supplementary Table 1."""
    val_set = set(VAL_IDS)
    test_set = set(TEST_IDS)
    assert len(val_set) == 20 and len(test_set) == 20
    assert val_set.isdisjoint(test_set), "Val and Test cohorts overlap!"

    cumulative: Dict[str, Dict[int, List[str]]] = {}
    pool_sets = []
    for split_name, incs in NESTED_SPLIT_INCREMENTS.items():
        cumulative[split_name] = {}
        running: List[str] = []
        for budget in (5, 10, 20, 40, 60, 80):
            running = running + incs[budget]
            assert len(running) == budget, f"Split {split_name} N={budget} has {len(running)} IDs"
            assert len(set(running)) == budget, f"Duplicate IDs in Split {split_name} N={budget}"
            cumulative[split_name][budget] = list(running)
        pool = set(running)
        assert pool.isdisjoint(val_set), f"Split {split_name} leaks into Val!"
        assert pool.isdisjoint(test_set), f"Split {split_name} leaks into Test!"
        pool_sets.append(pool)

    assert pool_sets[0] == pool_sets[1] == pool_sets[2], "N=80 training pools differ across splits!"
    return cumulative


# -------------------------------------------------------------------------
# 3. MONAI Section 2.1 Transforms & Bit-Packing Helpers
# -------------------------------------------------------------------------
def _build_image_transform(hu_min: float, hu_max: float) -> Compose:
    return Compose([
        EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=(1.5, 1.5, 1.5), mode="bilinear"),
        ScaleIntensityRanged(
            keys=["image"], a_min=hu_min, a_max=hu_max, b_min=0.0, b_max=1.0, clip=True
        ),
        EnsureTyped(keys=["image"], dtype=torch.float32),
    ])


def _build_mask_transform() -> Compose:
    return Compose([
        EnsureChannelFirstd(keys=["mask"], channel_dim="no_channel"),
        Orientationd(keys=["mask"], axcodes="RAS"),
        Spacingd(keys=["mask"], pixdim=(1.5, 1.5, 1.5), mode="nearest"),
        EnsureTyped(keys=["mask"], dtype=torch.uint8),
    ])


def _load_meta(path: Path, is_label: bool) -> Tuple[MetaTensor, Tuple[float, float, float]]:
    nii = nib.load(str(path))
    spacing = tuple(float(z) for z in nii.header.get_zooms()[:3])
    data = np.asarray(nii.dataobj, dtype=np.uint8 if is_label else np.float32)
    return MetaTensor(data, affine=nii.affine), spacing


def _compute_bbox(mask_bool: np.ndarray) -> Optional[List[int]]:
    coords = np.argwhere(mask_bool)
    if coords.size == 0:
        return None
    mins = coords.min(axis=0).tolist()
    maxs = (coords.max(axis=0) + 1).tolist()
    return [int(mins[0]), int(maxs[0]), int(mins[1]), int(maxs[1]), int(mins[2]), int(maxs[2])]


def process_single_patient(
    case_dir: Path,
    out_dir: Path,
    hu_min: float = -175.0,
    hu_max: float = 275.0,
    save_fp16: bool = False,
    overwrite: bool = False,
) -> Dict[str, object]:
    """
    Preprocesses one SegRap2023 subject into:
      - segrap_XXXX_ncCT.npy          (H, W, D) float32/float16
      - segrap_XXXX_ceCT.npy          (H, W, D) float32/float16
      - segrap_XXXX_masks_packed.npy  (6, H, W, D) uint8 (47 binary channels bit-packed on axis=0)
      - segrap_XXXX_meta.json         (shape, spacing, per-organ volumes & bboxes)
    """
    t0 = time.time()
    case_id = case_dir.name
    sid = case_id.replace("segrap_", "")

    nc_out = out_dir / f"{case_id}_ncCT.npy"
    ce_out = out_dir / f"{case_id}_ceCT.npy"
    mask_out = out_dir / f"{case_id}_masks_packed.npy"
    meta_out = out_dir / f"{case_id}_meta.json"

    if not overwrite and nc_out.exists() and ce_out.exists() and mask_out.exists() and meta_out.exists():
        with open(meta_out, "r") as f:
            meta = json.load(f)
        meta["status"] = "resumed"
        return meta

    nc_path = case_dir / "image.nii.gz"
    ce_path = case_dir / "image_contrast.nii.gz"
    if not nc_path.exists() or not ce_path.exists():
        return {"subject_id": sid, "case_id": case_id, "status": "skipped_missing_ct"}

    img_tf = _build_image_transform(hu_min, hu_max)
    mask_tf = _build_mask_transform()
    img_dtype = np.float16 if save_fp16 else np.float32

    # 1. Preprocess ncCT and ceCT identically as independent 1-channel volumes
    nc_meta, orig_spacing = _load_meta(nc_path, is_label=False)
    nc_res = img_tf({"image": nc_meta})["image"][0].numpy().astype(img_dtype)  # (H, W, D)
    target_shape = tuple(int(s) for s in nc_res.shape)

    ce_meta, _ = _load_meta(ce_path, is_label=False)
    ce_res = img_tf({"image": ce_meta})["image"][0].numpy().astype(img_dtype)
    if ce_res.shape != target_shape:
        # Align ceCT to ncCT grid if tiny rounding differs by 1 voxel
        ce_t = torch.from_numpy(ce_res.astype(np.float32))[None, None]
        ce_res = torch.nn.functional.interpolate(
            ce_t, size=target_shape, mode="trilinear", align_corners=False
        )[0, 0].numpy().astype(img_dtype)

    # 2. Resample all 47 binary masks individually (low peak RAM) and bit-pack into 6 uint8 planes
    num_channels = len(ALL_47_CHANNELS)
    num_packed_bytes = (num_channels + 7) // 8  # 6 bytes for 47 channels
    packed_masks = np.zeros((num_packed_bytes, *target_shape), dtype=np.uint8)

    orig_vox_vol = float(np.prod(orig_spacing))
    iso_vox_vol = 1.5 ** 3
    organ_stats: Dict[str, Dict[str, object]] = {}

    def _resolve_mask_path(ch_idx: int, name: str) -> Optional[Path]:
        if ch_idx < len(SEGRAP_45_OARS):
            p = case_dir / f"{name}.nii.gz"
            return p if p.exists() else None
        candidates = GTV_CHANNELS[ch_idx - len(SEGRAP_45_OARS)][1]
        for fname in candidates:
            p = case_dir / fname
            if p.exists():
                return p
        return None

    for ch_idx, ch_name in enumerate(ALL_47_CHANNELS):
        mpath = _resolve_mask_path(ch_idx, ch_name)
        if mpath is None:
            organ_stats[ch_name] = {
                "present_raw": False,
                "vol_raw_mm3": 0.0,
                "vol_iso_mm3": 0.0,
                "voxels_iso": 0,
                "bbox_iso": None,
            }
            continue

        m_meta, _ = _load_meta(mpath, is_label=True)
        raw_vox = int((m_meta.numpy() > 0).sum())
        res_m = mask_tf({"mask": m_meta})["mask"][0].numpy() > 0  # (H, W, D) bool

        if res_m.shape != target_shape:
            mt = torch.from_numpy(res_m.astype(np.float32))[None, None]
            res_m = (
                torch.nn.functional.interpolate(mt, size=target_shape, mode="nearest")[0, 0].numpy() > 0.5
            )

        # Pack bit into packed_masks[byte_idx] using MSB-first order (matches np.unpackbits)
        byte_idx = ch_idx // 8
        bit_pos = 7 - (ch_idx % 8)
        if res_m.any():
            packed_masks[byte_idx] |= (res_m.astype(np.uint8) << bit_pos)

        iso_vox = int(res_m.sum())
        organ_stats[ch_name] = {
            "present_raw": raw_vox > 0,
            "vol_raw_mm3": round(raw_vox * orig_vox_vol, 2),
            "vol_iso_mm3": round(iso_vox * iso_vox_vol, 2),
            "voxels_iso": iso_vox,
            "bbox_iso": _compute_bbox(res_m) if iso_vox > 0 else None,
        }

    # 3. Write memory-mappable .npy files and metadata JSON
    np.save(nc_out, nc_res)
    np.save(ce_out, ce_res)
    np.save(mask_out, packed_masks)

    meta = {
        "subject_id": sid,
        "case_id": case_id,
        "status": "processed",
        "orig_spacing_mm": [round(s, 4) for s in orig_spacing],
        "iso_spacing_mm": [1.5, 1.5, 1.5],
        "hu_window": [hu_min, hu_max],
        "shape_ras": list(target_shape),
        "image_dtype": str(img_dtype.__name__),
        "num_mask_channels": num_channels,
        "ncCT_file": nc_out.name,
        "ceCT_file": ce_out.name,
        "masks_packed_file": mask_out.name,
        "elapsed_sec": round(time.time() - t0, 2),
        "organs": organ_stats,
    }
    with open(meta_out, "w") as f:
        json.dump(meta, f, indent=2)

    return meta


def generate_manifests(
    processed_sids: set,
    out_dir: Path,
    manifest_dir: Path,
) -> None:
    """
    Writes Aim I manifests from Supplementary Table 1:
      - val_manifest.json (20 patients -> 40 1-channel volumes)
      - test_manifest.json (20 patients -> 40 1-channel volumes)
      - aim1_split{A,B,C}_N{5,10,20,40,60,80}.json (N patients -> 2N 1-channel volumes)
    """
    manifest_dir.mkdir(parents=True, exist_ok=True)
    nested_splits = build_nested_splits()

    def _expand_entries(subject_ids: List[str]) -> List[Dict[str, object]]:
        entries = []
        for sid in subject_ids:
            if sid not in processed_sids:
                continue
            cid = f"segrap_{sid}"
            for mod in ("ncCT", "ceCT"):
                entries.append({
                    "subject_id": sid,
                    "case_id": cid,
                    "modality": mod,
                    "image_file": f"{cid}_{mod}.npy",
                    "masks_packed_file": f"{cid}_masks_packed.npy",
                    "meta_file": f"{cid}_meta.json",
                })
        return entries

    shared_header = {
        "preprocessed_dir": str(out_dir),
        "channel_names": ALL_47_CHANNELS,
        "num_oars": len(SEGRAP_45_OARS),
        "loss_mask": LOSS_MASK_47,
        "packbits_order": "big",
    }

    for cohort_name, id_list in [("val", VAL_IDS), ("test", TEST_IDS)]:
        entries = _expand_entries(id_list)
        payload = {
            **shared_header,
            "cohort": cohort_name,
            "expected_patients": len(id_list),
            "available_patients": len(entries) // 2,
            "num_volumes": len(entries),
            "samples": entries,
        }
        with open(manifest_dir / f"{cohort_name}_manifest.json", "w") as f:
            json.dump(payload, f, indent=2)

    for split_name, budgets in nested_splits.items():
        for budget, id_list in budgets.items():
            entries = _expand_entries(id_list)
            payload = {
                **shared_header,
                "split": split_name,
                "budget_N": budget,
                "expected_patients": budget,
                "available_patients": len(entries) // 2,
                "num_volumes": len(entries),
                "samples": entries,
            }
            with open(manifest_dir / f"aim1_split{split_name}_N{budget}.json", "w") as f:
                json.dump(payload, f, indent=2)

    print(f"[Manifests] Wrote Val, Test, and 18 Aim I nested split manifests to {manifest_dir}", flush=True)


def main() -> None:
    user = os.getenv("USER", "mjung3")
    default_lustre = Path(f"/expanse/lustre/scratch/{user}/temp_project/segrap_nv_project")

    parser = argparse.ArgumentParser(description="Section 2.1 NV-Segment-CT Preprocessing Pipeline")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(os.getenv("SEGRAP_RAW_DIR", Path.home() / "nvsegmentct" / "data")),
        help="Directory containing raw segrap_XXXX folders",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_lustre / "preprocessed_v2",
        help="Output directory on Lustre for 1-channel .npy images and bit-packed binary masks",
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=default_lustre / "manifests_v2",
        help="Output directory for Supplementary Table 1 manifests and volume audit",
    )
    parser.add_argument("--hu-min", type=float, default=-175.0)
    parser.add_argument("--hu-max", type=float, default=275.0)
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU worker processes")
    parser.add_argument("--fp16", action="store_true", help="Save CT images as float16 instead of float32")
    parser.add_argument("--overwrite", action="store_true", help="Reprocess even if outputs already exist")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional cap for smoke testing")
    parser.add_argument(
        "--subject-ids",
        nargs="+",
        default=None,
        help="Optional list of 4-digit subject IDs (e.g., 0023 0070 0085 0089 0099)",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)

    case_dirs = sorted([p for p in args.raw_dir.glob("segrap_*") if p.is_dir()])
    if args.subject_ids:
        target_set = {s.replace("segrap_", "") for s in args.subject_ids}
        case_dirs = [p for p in case_dirs if p.name.replace("segrap_", "") in target_set]
    if args.max_cases is not None:
        case_dirs = case_dirs[: args.max_cases]

    if not case_dirs:
        raise FileNotFoundError(f"No segrap_* folders found in {args.raw_dir}")

    print(
        f"[Init] Found {len(case_dirs)} subjects in {args.raw_dir} | "
        f"workers={args.workers} | out={args.out_dir}",
        flush=True,
    )

    t_start = time.time()
    all_meta: List[Dict[str, object]] = []
    processed_sids = set()

    if args.workers <= 1:
        for i, cdir in enumerate(case_dirs, 1):
            meta = process_single_patient(
                cdir, args.out_dir, args.hu_min, args.hu_max, args.fp16, args.overwrite
            )
            all_meta.append(meta)
            if meta.get("status") in ("processed", "resumed"):
                processed_sids.add(meta["subject_id"])
            print(
                f"[{i}/{len(case_dirs)}] {meta['case_id']} -> {meta['status']} "
                f"(shape={meta.get('shape_ras')}, {meta.get('elapsed_sec', 0)}s)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {
                ex.submit(
                    process_single_patient,
                    cdir, args.out_dir, args.hu_min, args.hu_max, args.fp16, args.overwrite,
                ): cdir.name
                for cdir in case_dirs
            }
            for i, fut in enumerate(as_completed(futures), 1):
                meta = fut.result()
                all_meta.append(meta)
                if meta.get("status") in ("processed", "resumed"):
                    processed_sids.add(meta["subject_id"])
                print(
                    f"[{i}/{len(case_dirs)}] {meta['case_id']} -> {meta['status']} "
                    f"(shape={meta.get('shape_ras')}, {meta.get('elapsed_sec', 0)}s)",
                    flush=True,
                )

    # Save dataset-wide preprocessing & volume-retention audit
    audit_path = args.manifest_dir / "preprocessing_audit.json"
    with open(audit_path, "w") as f:
        json.dump(sorted(all_meta, key=lambda x: str(x["subject_id"])), f, indent=2)

    generate_manifests(processed_sids, args.out_dir, args.manifest_dir)
    print(
        f"[Done] Processed/resumed {len(processed_sids)}/{len(case_dirs)} subjects "
        f"in {(time.time() - t_start) / 60:.1f} min | Audit -> {audit_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
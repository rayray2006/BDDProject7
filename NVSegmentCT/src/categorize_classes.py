from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from monai.data import MetaTensor
from monai.inferers import sliding_window_inference
from monai.networks.nets import vista3d132
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    Orientationd,
    ScaleIntensityRanged,
    Spacingd,
)

from src.config import BASE_REPO_DIR, PRETRAINED_WEIGHTS_PATH, RAW_DATA_DIR

# -------------------------------------------------------------------------
# 1. Proposal Constants: 45 SegRap2023 OARs, Type A Lookup, & Fixed Splits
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

# Section 2.2 / Fig. 2: Direct-match Type A classes -> VISTA3D class IDs
TYPE_A_MAPPING: Dict[str, int] = {
    "Brain": 22,
    "Esophagus": 11,
    "SpinalCord": 121,
    "Thyroid": 126,
    "Trachea": 57,
}

# Supplementary Table 1: Fixed Validation (N=20) and Test (N=20) IDs
VAL_IDS = {
    "0007", "0011", "0021", "0046", "0052", "0054", "0055", "0063", "0068", "0074",
    "0081", "0088", "0100", "0102", "0104", "0108", "0110", "0112", "0116", "0119",
}
TEST_IDS = {
    "0000", "0003", "0004", "0018", "0019", "0031", "0048", "0056", "0069", "0071",
    "0076", "0077", "0079", "0082", "0084", "0086", "0087", "0092", "0096", "0103",
}


# -------------------------------------------------------------------------
# 2. VISTA3D / NV-Segment-CT Model & Aligned Feature Space Extraction
# -------------------------------------------------------------------------
def load_frozen_vista3d(weights_path: Path, device: torch.device) -> torch.nn.Module:
    """Loads pretrained VISTA3D (NV-Segment-CT) weights and freezes all parameters."""
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Pretrained weights not found at {weights_path}. "
            "Pass --weights-path or verify PRETRAINED_WEIGHTS_PATH in src/config.py."
        )

    model = vista3d132(encoder_embed_dim=48, in_channels=1)
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt.get("network_weights", ckpt))
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"[Model] Loaded VISTA3D weights from {weights_path}")
    print(f"[Model] Missing keys: {len(missing)} | Unexpected keys: {len(unexpected)}")

    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


@torch.no_grad()
def get_projected_class_embeddings(
    model: torch.nn.Module, device: torch.device, num_classes: int = 127
) -> torch.Tensor:
    """
    Computes the 127 foreground class embeddings in the exact post-MLP space
    that ClassMappingClassify.forward() dots against image_post_mapping(out_auto).
    Returns tensor of shape [127, 48] on CPU.
    """
    # Shape [127, 1] matches VISTA3D's class_vector convention for InstanceNorm1d(1)
    class_vec = torch.arange(1, num_classes + 1, dtype=torch.long, device=device).unsqueeze(1)
    embs = model.class_head.class_embeddings(class_vec)  # [127, 1, 48]
    if getattr(model.class_head, "use_mlp", False):
        embs = model.class_head.mlp(embs)  # [127, 1, 48]
    return embs.squeeze(1).detach().float().cpu()  # [127, 48]


def extract_auto_decoder_features_patch(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    Passes a 3D CT patch [B, 1, D, H, W] through the frozen automatic branch
    (out_auto -> image_post_mapping), matching ClassMappingClassify.forward().
    """
    _, out_auto = model.image_encoder(x, with_point=False, with_label=True)
    feat = model.class_head.image_post_mapping(out_auto)
    return feat


# -------------------------------------------------------------------------
# 3. Section 2.1 Preprocessing Helper (RAS, 1.5 mm Isotropic, [-175, 275] HU)
# -------------------------------------------------------------------------
def load_nifti_as_meta(path: Path, is_label: bool = False) -> MetaTensor:
    nii = nib.load(str(path))
    data = np.asarray(nii.dataobj, dtype=np.uint8 if is_label else np.float32)
    return MetaTensor(data, affine=nii.affine)


def build_image_transform() -> Compose:
    return Compose([
        EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=(1.5, 1.5, 1.5), mode="bilinear"),
        ScaleIntensityRanged(
            keys=["image"], a_min=-175.0, a_max=275.0, b_min=0.0, b_max=1.0, clip=True
        ),
        EnsureTyped(keys=["image"], dtype=torch.float32),
    ])


def build_mask_transform() -> Compose:
    return Compose([
        EnsureChannelFirstd(keys=["mask"], channel_dim="no_channel"),
        Orientationd(keys=["mask"], axcodes="RAS"),
        Spacingd(keys=["mask"], pixdim=(1.5, 1.5, 1.5), mode="nearest"),
        EnsureTyped(keys=["mask"], dtype=torch.uint8),
    ])


# -------------------------------------------------------------------------
# 4. Main Categorization Pipeline (Section 2.2)
# -------------------------------------------------------------------------
def discover_training_cases(
    raw_dir: Path,
    allow_all: bool,
    max_cases: Optional[int],
    subject_ids: Optional[List[str]] = None,
) -> List[Path]:
    if subject_ids:
        target_ids = [s.replace("segrap_", "") for s in subject_ids]
        selected = [raw_dir / f"segrap_{sid}" for sid in target_ids if (raw_dir / f"segrap_{sid}").is_dir()]
        missing = [sid for sid in target_ids if not (raw_dir / f"segrap_{sid}").is_dir()]
        if missing:
            print(f"[Warn] Missing requested subjects in {raw_dir}: {missing}", flush=True)
    else:
        all_dirs = sorted([p for p in raw_dir.iterdir() if p.is_dir() and p.name.startswith("segrap_")])
        selected = [
            p for p in all_dirs
            if allow_all or (p.name.replace("segrap_", "") not in VAL_IDS and p.name.replace("segrap_", "") not in TEST_IDS)
        ]

    if max_cases is not None:
        selected = selected[:max_cases]
    if not selected:
        raise RuntimeError(f"No matching subject folders found in {raw_dir}.")
    return selected


@torch.no_grad()
def run_categorization(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Init] Device: {device} | Raw dir: {args.raw_dir}")

    case_dirs = discover_training_cases(args.raw_dir, args.allow_all_cases, args.max_cases, args.subject_ids)
    print(f"[Data] Processing {len(case_dirs)} training patient(s)...")

    # Load frozen NV-Segment-CT and extract 127 post-MLP class embeddings
    model = load_frozen_vista3d(args.weights_path, device)
    projected_embs = get_projected_class_embeddings(model, device, num_classes=127)  # [127, 48]
    emb_dim = projected_embs.shape[1]
    print(f"[Model] Projected class embedding matrix shape: {tuple(projected_embs.shape)}")

    # Within-model nearest-neighbor cosine similarity distribution (apples-to-apples with max-sim lookup)
    # Mean-center the 127 embeddings to remove the shared background-suppression cone
    embs_centered = projected_embs - projected_embs.mean(dim=0, keepdim=True)
    embs_norm = F.normalize(embs_centered, p=2, dim=1)  # [127, 48]
    sim_matrix = torch.mm(embs_norm, embs_norm.T).numpy()
    np.fill_diagonal(sim_matrix, -np.inf)
    nn_sims = sim_matrix.max(axis=1)
    sim_p25 = float(np.percentile(nn_sims, 25))
    print(
        f"[Threshold] Centered within-model nearest-neighbor cosine similarity: "
        f"min={nn_sims.min():.4f}, 25th pct (Type B/C cutoff)={sim_p25:.4f}, "
        f"median={np.median(nn_sims):.4f}, max={nn_sims.max():.4f}"
    )

    img_tf = build_image_transform()
    mask_tf = build_mask_transform()
    voxel_vol_mm3 = 1.5 ** 3  # 3.375 mm^3 per 1.5 mm isotropic voxel

    # Accumulators (compute prototypes for ALL 45 OARs so Type A serves as an alignment sanity check)
    oar_volumes: Dict[str, List[float]] = {oar: [] for oar in SEGRAP_45_OARS}
    proto_sum: Dict[str, torch.Tensor] = {
        oar: torch.zeros(emb_dim, dtype=torch.float64) for oar in SEGRAP_45_OARS
    }
    proto_count: Dict[str, int] = {oar: 0 for oar in SEGRAP_45_OARS}
    global_feat_sum = torch.zeros(emb_dim, dtype=torch.float64)
    global_feat_count = 0

    roi_size = (args.patch_size, args.patch_size, args.patch_size)

    for idx, case_dir in enumerate(case_dirs, start=1):
        case_id = case_dir.name
        print(f"[{idx}/{len(case_dirs)}] Processing {case_id}...")

        # 1. Load & resample all 45 independent binary OAR masks once per patient
        resampled_masks: Dict[str, np.ndarray] = {}
        for oar in SEGRAP_45_OARS:
            mask_path = case_dir / f"{oar}.nii.gz"
            if not mask_path.exists():
                oar_volumes[oar].append(0.0)
                continue
            mt_mask = load_nifti_as_meta(mask_path, is_label=True)
            res_mask = mask_tf({"mask": mt_mask})["mask"][0].numpy() > 0  # [D, H, W] bool
            vol_mm3 = float(res_mask.sum()) * voxel_vol_mm3
            oar_volumes[oar].append(vol_mm3)
            if res_mask.any():
                resampled_masks[oar] = res_mask

        # 2. Extract frozen automatic-branch decoder features from ncCT and ceCT independently
        for ct_name in ("image.nii.gz", "image_contrast.nii.gz"):
            ct_path = case_dir / ct_name
            if not ct_path.exists():
                continue

            mt_ct = load_nifti_as_meta(ct_path, is_label=False)
            res_ct = img_tf({"image": mt_ct})["image"].unsqueeze(0).to(device)  # [1, 1, D, H, W]

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                feat_map = sliding_window_inference(
                    inputs=res_ct,
                    roi_size=roi_size,
                    sw_batch_size=args.sw_batch_size,
                    predictor=lambda patch: extract_auto_decoder_features_patch(model, patch),
                    overlap=0.25,
                    sw_device=device,
                    device=torch.device("cpu"),
                )  # [1, 48, D, H, W] on CPU

            # feat_map = feat_map[0].float()  # [48, D, H, W]
            # global_feat_sum += feat_map.double().sum(dim=(1, 2, 3))
            feat_map = feat_map[0] # After (keeps native fp16 from autocast and accumulates directly in fp64 with ~0 extra RAM)
            global_feat_sum += feat_map.sum(dim=(1, 2, 3), dtype=torch.float64)
            global_feat_count += int(feat_map.shape[1] * feat_map.shape[2] * feat_map.shape[3])

            for oar, mask_bool in resampled_masks.items():
                if mask_bool.shape != feat_map.shape[1:]:
                    m_t = torch.from_numpy(mask_bool[None, None].astype(np.float32))
                    m_t = F.interpolate(m_t, size=feat_map.shape[1:], mode="nearest")
                    mask_t = m_t[0, 0] > 0.5
                else:
                    mask_t = torch.from_numpy(mask_bool)

                n_vox = int(mask_t.sum().item())
                if n_vox == 0:
                    continue
                vox_feats = feat_map[:, mask_t]  # [48, N_vox]
                # proto_sum[oar] += vox_feats.double().sum(dim=1)
                proto_sum[oar] += vox_feats.sum(dim=1, dtype=torch.float64)
                proto_count[oar] += n_vox

            del res_ct, feat_map
            if device.type == "cuda":
                torch.cuda.empty_cache()
        
        del resampled_masks
        gc.collect()

    # ---------------------------------------------------------------------
    # 5. Compute Size (33rd pct) and Type A/B/C (25th pct NN) Classifications
    # ---------------------------------------------------------------------
    mean_vols = {oar: float(np.mean(oar_volumes[oar])) for oar in SEGRAP_45_OARS}
    vol_p33 = float(np.percentile(list(mean_vols.values()), 33))
    print(f"[Threshold] 33rd percentile mean volume (1.5mm iso): {vol_p33:.2f} mm^3")

    rows = []
    config_out: Dict[str, object] = {
        "metadata": {
            "num_training_patients": len(case_dirs),
            "isotropic_spacing_mm": 1.5,
            "volume_33rd_percentile_mm3": round(vol_p33, 4),
            "within_model_nn_sim_25th_percentile": round(sim_p25, 6),
            "within_model_nn_sim_median": round(float(np.median(nn_sims)), 6),
        },
        "classes": {},
    }
    
    global_feat_mean = (global_feat_sum / max(global_feat_count, 1)).float()  # [48]
    for class_idx, oar in enumerate(SEGRAP_45_OARS, start=1):
        m_vol = mean_vols[oar]
        size_cat = "small" if m_vol < vol_p33 else "large"
        sampling_weight = 2.0 if size_cat == "small" else 1.0

        # Compute prototype similarity against all 127 projected VISTA3D embeddings
        if proto_count[oar] > 0:
            proto = (proto_sum[oar] / proto_count[oar]).float() - global_feat_mean
            proto_norm = F.normalize(proto.unsqueeze(0), p=2, dim=1)  # [1, 48]
            cos_sims = torch.mm(proto_norm, embs_norm.T).squeeze(0)   # [127]
            best_val, best_idx = torch.max(cos_sims, dim=0)
            proto_max_sim: Optional[float] = float(best_val.item())
            proto_nearest_id: Optional[int] = int(best_idx.item()) + 1
        else:
            proto_max_sim = None
            proto_nearest_id = None

        if oar in TYPE_A_MAPPING:
            overlap_type = "A"
            init_vista_id: Optional[int] = TYPE_A_MAPPING[oar]
            init_strategy = "reuse_l2_regularized"
        else:
            if proto_max_sim is not None and proto_max_sim >= sim_p25:
                overlap_type = "B"
                init_vista_id = proto_nearest_id
                init_strategy = "copy_nearest_embedding"
            else:
                overlap_type = "C"
                init_vista_id = None
                init_strategy = "random_gaussian"

        entry = {
            "segrap_id": class_idx,
            "name": oar,
            "filename": f"{oar}.nii.gz",
            "mean_vol_mm3": round(m_vol, 3),
            "size_category": size_cat,
            "sampling_weight": sampling_weight,
            "overlap_type": overlap_type,
            "init_vista_id": init_vista_id,
            "proto_nearest_vista_id": proto_nearest_id,
            "proto_max_cosine_sim": None if proto_max_sim is None else round(proto_max_sim, 5),
            "init_strategy": init_strategy,
            "prototype_voxel_count": proto_count.get(oar, 0),
        }
        config_out["classes"][str(class_idx)] = entry
        rows.append(entry)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(args.out_json, "w") as f:
        json.dump(config_out, f, indent=2)

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)

    print("\n================ Section 2.2 Categorization Summary ================")
    print("Size counts:\n", df["size_category"].value_counts().to_string())
    print("\nType A/B/C counts:\n", df["overlap_type"].value_counts().sort_index().to_string())
    print("\nType A alignment sanity check:")
    print(
        df[df["overlap_type"] == "A"][
            ["name", "init_vista_id", "proto_nearest_vista_id", "proto_max_cosine_sim"]
        ].to_string(index=False)
    )
    print(f"\nSaved JSON config -> {args.out_json}")
    print(f"Saved CSV table   -> {args.out_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Section 2.2: Categorize SegRap2023 45 OARs.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--weights-path", type=Path, default=PRETRAINED_WEIGHTS_PATH)
    parser.add_argument(
        "--out-json", type=Path, default=BASE_REPO_DIR / "configs" / "segrap_class_categories.json"
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=BASE_REPO_DIR / "results_aim1" / "section2_2_class_categorization.csv",
    )
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--sw-batch-size", type=int, default=2)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument(
        "--subject-ids",
        nargs="+",
        default=None,
        help="Optional list of 4-digit subject IDs (e.g., 0023 0070 0085 0089 0099).",
    )
    parser.add_argument(
        "--allow-all-cases",
        action="store_true",
        help="Include val/test IDs (ONLY for smoke-testing on a small subset like 0000..0004).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_categorization(parse_args())
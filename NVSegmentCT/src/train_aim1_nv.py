#!/usr/bin/env python3
"""
Section 3.3.3: NV-Segment-CT Automatic Branch Fine-Tuning (Aim I).

Features matching the updated proposal:
- Reads preprocessed 1.5 mm RAS .npy volumes and bit-packed 47-channel masks via mmap.
- Treats ncCT and ceCT as independent 1-channel samples (2N volumes per split).
- 50% random patch sampling / 50% priority-weighted sampling favoring small & Type B/C OARs.
- On-the-fly 3D intensity & geometry-safe augmentations (no L/R flips).
- Independent per-channel binary DiceCE loss with GTVnx/GTVnd loss weights = 0.0.
- Type A L2 anchor penalty toward pretrained weights + differential LR for Type C.
- CosineAnnealingLR over 50 epochs, AMP mixed precision.
- Per-epoch automatic-branch sliding-window validation on the fixed N=20 val cohort.
- Checkpoint selection by mean Type B DSC, with secondary monitoring for small-structure
  stagnation and Type A degradation below the Section 3.3.1 zero-shot baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from torch.utils.data import DataLoader, Dataset

from src.embedding_init import (
    EmbeddingLayout,
    build_finetune_vista3d,
    build_optimizer_param_groups,
    export_standard_state_dict,
)


# ---------------------------------------------------------------------------
# 1. Manifest & Preprocessed Volume Loading
# ---------------------------------------------------------------------------
def load_manifest_entries(manifest_path: Path, preprocessed_dir: Path) -> List[Dict[str, str]]:
    """
    Loads volume entries from manifests_v2/*.json.
    Returns list of dicts: {"subject_id", "modality", "image_path", "mask_path"}.
    """
    with open(manifest_path, "r") as f:
        data = json.load(f)

    raw_list = None
    if isinstance(data, list):
        raw_list = data
    elif isinstance(data, dict):
        for key in ("volumes", "samples", "items", "entries", "data"):
            if key in data and isinstance(data[key], list):
                raw_list = data[key]
                break

    if not raw_list:
        raise ValueError(f"Could not find volume list in manifest: {manifest_path}")

    entries: List[Dict[str, str]] = []
    for item in raw_list:
        img_p = item.get("image_file") or item.get("image_path") or item.get("image")
        msk_p = item.get("masks_packed_file") or item.get("mask_path") or item.get("mask")
        sid = str(item.get("subject_id") or item.get("case_id") or Path(img_p).stem)
        mod = str(item.get("modality") or ("ceCT" if "contrast" in str(img_p) or "ceCT" in str(img_p) else "ncCT"))

        img_path = Path(img_p)
        msk_path = Path(msk_p)
        if not img_path.is_absolute():
            img_path = preprocessed_dir / img_path
        if not msk_path.is_absolute():
            msk_path = preprocessed_dir / msk_path

        if not img_path.exists() or not msk_path.exists():
            raise FileNotFoundError(f"Missing preprocessed file(s): {img_path} | {msk_path}")

        entries.append(
            {
                "subject_id": sid,
                "modality": mod,
                "image_path": str(img_path),
                "mask_path": str(msk_path),
            }
        )
    return entries


def pad_to_min_size(
    img: np.ndarray,
    packed_mask: np.ndarray,
    patch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-pads (D, H, W) image and (6, D, H, W) packed mask if any axis < patch_size."""
    d, h, w = img.shape
    pd = max(0, patch_size - d)
    ph = max(0, patch_size - h)
    pw = max(0, patch_size - w)
    if pd == 0 and ph == 0 and pw == 0:
        return img, packed_mask
    pad_img = ((pd // 2, pd - pd // 2), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2))
    pad_msk = ((0, 0),) + pad_img
    return (
        np.pad(img, pad_img, mode="constant", constant_values=0.0),
        np.pad(packed_mask, pad_msk, mode="constant", constant_values=0),
    )


# ---------------------------------------------------------------------------
# 2. 50/50 Priority-Weighted 3D Patch Dataset
# ---------------------------------------------------------------------------
class SegRapPatchDataset(Dataset):
    """
    Samples 3D 128^3 patches on-the-fly from mmap'd preprocessed volumes:
      - 50% random crops
      - 50% priority-weighted crops centered on a foreground voxel of a sampled OAR,
        with higher probability for small and Type B/C (out-of-distribution) OARs.
    """

    def __init__(
        self,
        entries: List[Dict[str, str]],
        layout: EmbeddingLayout,
        patch_size: int = 128,
        patches_per_volume: int = 2,
        priority_prob: float = 0.5,
        small_weight: float = 3.0,
        ood_weight: float = 2.0,
        augment: bool = True,
    ) -> None:
        self.entries = entries
        self.layout = layout
        self.patch_size = patch_size
        self.patches_per_volume = patches_per_volume
        self.priority_prob = priority_prob
        self.augment = augment

        # Build per-OAR priority weights (channels 0..44)
        small_set = set(layout.small_channels)
        ood_set = set(layout.type_b_channels) | set(layout.type_c_channels)
        self.oar_weights = np.ones(45, dtype=np.float64)
        for ch in range(45):
            if ch in small_set:
                self.oar_weights[ch] *= small_weight
            if ch in ood_set:
                self.oar_weights[ch] *= ood_weight

        # Precompute compact foreground bounding boxes per volume per OAR once at startup
        # (fast, low RAM; avoids scanning 350^3 volumes every step)
        print(f"[Data] Indexing foreground coordinates for {len(entries)} training volumes...", flush=True)
        t0 = time.time()
        self.fg_coords: List[Dict[int, np.ndarray]] = []
        self.shapes: List[Tuple[int, int, int]] = []
        for ent in entries:
            packed = np.load(ent["mask_path"], mmap_mode="r")
            self.shapes.append(tuple(int(s) for s in packed.shape[1:]))
            unpacked = np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=0, bitorder="big")[:45]
            vol_coords: Dict[int, np.ndarray] = {}
            for ch in range(45):
                pts = np.argwhere(unpacked[ch] > 0)
                if len(pts) > 0:
                    # Subsample to at most 512 coordinates per organ per volume to save RAM
                    if len(pts) > 512:
                        idx = np.linspace(0, len(pts) - 1, 512, dtype=np.int64)
                        pts = pts[idx]
                    vol_coords[ch] = pts.astype(np.int16)
            self.fg_coords.append(vol_coords)
        print(f"[Data] Indexed {len(entries)} volumes in {time.time() - t0:.1f}s.", flush=True)

    def __len__(self) -> int:
        return len(self.entries) * self.patches_per_volume

    def _choose_crop_origin(self, vol_idx: int, shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
        d, h, w = shape
        ps = self.patch_size
        max_x = max(0, d - ps)
        max_y = max(0, h - ps)
        max_z = max(0, w - ps)

        vol_coords = self.fg_coords[vol_idx]
        if random.random() < self.priority_prob and len(vol_coords) > 0:
            avail_chs = list(vol_coords.keys())
            probs = self.oar_weights[avail_chs]
            probs = probs / probs.sum()
            chosen_ch = int(np.random.choice(avail_chs, p=probs))
            pts = vol_coords[chosen_ch]
            center = pts[random.randint(0, len(pts) - 1)]
            # Add small random jitter (+/- 16 voxels) around the organ voxel
            cx = int(center[0]) + random.randint(-16, 16)
            cy = int(center[1]) + random.randint(-16, 16)
            cz = int(center[2]) + random.randint(-16, 16)
            x0 = min(max(0, cx - ps // 2), max_x)
            y0 = min(max(0, cy - ps // 2), max_y)
            z0 = min(max(0, cz - ps // 2), max_z)
            return x0, y0, z0

        return (
            random.randint(0, max_x),
            random.randint(0, max_y),
            random.randint(0, max_z),
        )

    def _augment_patch(self, img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Geometry-safe on-the-fly augmentations (no L/R flips to preserve bilateral labels):
          - Random intensity shift (+/- 0.08) & scale (0.90..1.10)
          - Random Gaussian noise (sigma up to 0.03)
          - Random gamma adjustment (0.85..1.15)
          - Random slight AP/SI flips are avoided to keep anatomical orientation consistent
            with frozen pretrained SegResNet encoder filters.
        """
        if random.random() < 0.5:
            scale = random.uniform(0.90, 1.10)
            shift = random.uniform(-0.08, 0.08)
            img = np.clip(img * scale + shift, 0.0, 1.0)
        if random.random() < 0.3:
            gamma = random.uniform(0.85, 1.15)
            img = np.clip(img, 0.0, 1.0) ** gamma
        if random.random() < 0.3:
            sigma = random.uniform(0.005, 0.03)
            img = np.clip(img + np.random.normal(0.0, sigma, size=img.shape).astype(np.float32), 0.0, 1.0)
        return img, mask

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        vol_idx = idx % len(self.entries)
        ent = self.entries[vol_idx]

        img_mm = np.load(ent["image_path"], mmap_mode="r")
        msk_mm = np.load(ent["mask_path"], mmap_mode="r")
        shape = img_mm.shape
        ps = self.patch_size

        if shape[0] < ps or shape[1] < ps or shape[2] < ps:
            img_full, msk_full = pad_to_min_size(np.array(img_mm, dtype=np.float32), np.array(msk_mm, dtype=np.uint8), ps)
            x0, y0, z0 = self._choose_crop_origin(vol_idx, img_full.shape)
            img_patch = img_full[x0 : x0 + ps, y0 : y0 + ps, z0 : z0 + ps]
            packed_patch = msk_full[:, x0 : x0 + ps, y0 : y0 + ps, z0 : z0 + ps]
        else:
            x0, y0, z0 = self._choose_crop_origin(vol_idx, shape)
            img_patch = np.array(img_mm[x0 : x0 + ps, y0 : y0 + ps, z0 : z0 + ps], dtype=np.float32)
            packed_patch = np.array(msk_mm[:, x0 : x0 + ps, y0 : y0 + ps, z0 : z0 + ps], dtype=np.uint8)

        mask_patch = np.unpackbits(packed_patch, axis=0, bitorder="big")[:47].astype(np.float32)

        if self.augment:
            img_patch, mask_patch = self._augment_patch(img_patch, mask_patch)

        img_t = torch.from_numpy(img_patch[None, ...].copy())   # [1, 128, 128, 128]
        msk_t = torch.from_numpy(mask_patch.copy())             # [47, 128, 128, 128]
        return img_t, msk_t


# ---------------------------------------------------------------------------
# 3. Masked Independent Per-Channel DiceCE Loss & Forward Helper
# ---------------------------------------------------------------------------
def forward_auto_logits(
    model: nn.Module,
    x: torch.Tensor,
    class_vector: torch.Tensor,
) -> torch.Tensor:
    """
    Runs VISTA3D automatic branch on [1, 1, D, H, W] and guarantees output shape
    [1, C, D, H, W] regardless of MONAI version returning [C, 1, D, H, W].
    """
    out = model(input_images=x, class_vector=class_vector)
    if out.ndim == 5 and out.shape[0] == class_vector.shape[0] and out.shape[1] == 1:
        out = out.permute(1, 0, 2, 3, 4)
    return out


class MaskedBinaryDiceCELoss(nn.Module):
    """
    Independent per-channel sigmoid Dice + BCE loss across 47 channels,
    multiplied by a per-class loss_mask (1.0 for 45 OARs, 0.0 for GTVnx/GTVnd).
    """

    def __init__(self, loss_mask: torch.Tensor, smooth: float = 1e-5) -> None:
        super().__init__()
        self.register_buffer("loss_mask", loss_mask.float())  # [47]
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits, targets: [B, 47, D, H, W]
        # BCE per channel
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        bce_per_ch = bce.mean(dim=(0, 2, 3, 4))  # [47]

        # Soft Dice per channel
        probs = torch.sigmoid(logits)
        dims = (0, 2, 3, 4)
        inter = (probs * targets).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice_loss_per_ch = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)  # [47]

        per_ch = 0.5 * (bce_per_ch + dice_loss_per_ch)
        mask = self.loss_mask.to(device=logits.device, dtype=per_ch.dtype)
        return (per_ch * mask).sum() / mask.sum().clamp_min(1.0)


# ---------------------------------------------------------------------------
# 4. Per-Epoch Validation on Fixed N=20 Cohort
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    val_entries: List[Dict[str, str]],
    layout: EmbeddingLayout,
    device: torch.device,
    patch_size: int = 128,
    overlap: float = 0.25,
) -> Dict[str, object]:
    """
    Evaluates automatic branch only (no clicks) on all 40 validation volumes.
    Computes per-OAR DSC averaged across volumes, plus Type B, Small, Type A,
    Type C, and All-45 macro-averages.
    """
    model.eval()
    oar_class_vec = torch.tensor(layout.channel_to_row_id[:45], dtype=torch.long, device=device).unsqueeze(1)
    per_organ_dsc_lists: List[List[float]] = [[] for _ in range(45)]

    def predictor(patch: torch.Tensor) -> torch.Tensor:
        return forward_auto_logits(model, patch, oar_class_vec)

    for ent in val_entries:
        img = np.load(ent["image_path"]).astype(np.float32)
        packed = np.load(ent["mask_path"]).astype(np.uint8)
        gt = np.unpackbits(packed, axis=0, bitorder="big")[:45]  # [45, D, H, W]

        img_t = torch.from_numpy(img[None, None, ...]).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = sliding_window_inference(
                inputs=img_t,
                roi_size=(patch_size, patch_size, patch_size),
                sw_batch_size=1,
                predictor=predictor,
                overlap=overlap,
                mode="gaussian",
            )
        preds = (torch.sigmoid(logits[0]) > 0.5).cpu().numpy().astype(np.uint8)  # [45, D, H, W]

        for ch in range(45):
            p = preds[ch]
            g = gt[ch]
            p_sum = int(p.sum())
            g_sum = int(g.sum())
            if g_sum == 0 and p_sum == 0:
                dsc = 1.0
            elif g_sum == 0 or p_sum == 0:
                dsc = 0.0
            else:
                inter = int(np.logical_and(p, g).sum())
                dsc = (2.0 * inter) / (p_sum + g_sum)
            per_organ_dsc_lists[ch].append(dsc)

    per_organ_mean = {
        layout.oar_names[ch]: float(np.mean(per_organ_dsc_lists[ch])) for ch in range(45)
    }
    arr = np.array([per_organ_mean[n] for n in layout.oar_names], dtype=np.float64)

    return {
        "mean_all_45": float(arr.mean()),
        "mean_type_a": float(arr[layout.type_a_channels].mean()),
        "mean_type_b": float(arr[layout.type_b_channels].mean()),
        "mean_type_c": float(arr[layout.type_c_channels].mean()),
        "mean_small": float(arr[layout.small_channels].mean()),
        "mean_large": float(arr[layout.large_channels].mean()),
        "per_organ": per_organ_mean,
    }


def load_zeroshot_type_a_floor(zeroshot_summary_json: Optional[Path]) -> Dict[str, float]:
    """Loads per-organ Type A zero-shot validation DSC floor for Section 3.5 drift alerts."""
    if zeroshot_summary_json is None or not zeroshot_summary_json.exists():
        return {}
    with open(zeroshot_summary_json, "r") as f:
        data = json.load(f)
    return dict(data.get("auto_type_a_per_organ_dsc", {}))


# ---------------------------------------------------------------------------
# 5. Main Training Loop
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Section 3.3.2 & 3.3.3 NV-Segment-CT Aim I Fine-Tuning")
    p.add_argument("--train-manifest", type=Path, required=True, help="Path to aim1_splitX_NY.json")
    p.add_argument("--val-manifest", type=Path, required=True, help="Path to val_manifest.json")
    p.add_argument("--preprocessed-dir", type=Path, required=True, help="Path to preprocessed_v2/")
    p.add_argument("--pretrained-ckpt", type=Path, required=True, help="Path to VISTA3D model.pt")
    p.add_argument("--categories-json", type=Path, default=Path("configs/segrap_class_categories.json"))
    p.add_argument("--zeroshot-summary", type=Path, default=None, help="Optional N=0 summary JSON for Type A drift check")
    p.add_argument("--output-dir", type=Path, required=True, help="Directory for checkpoints and logs")

    # Hyperparameters (Section 3.3.3)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patch-size", type=int, default=128)
    p.add_argument("--patches-per-volume", type=int, default=4, help="Patches sampled per volume per epoch")
    p.add_argument("--grad-accum-steps", type=int, default=2, help="Gradient accumulation steps (batch_size=1 per VISTA3D)")
    p.add_argument("--lr-base", type=float, default=1e-4, help="LR for auto decoder, MLP, Type A & Type B")
    p.add_argument("--lr-type-c", type=float, default=3e-4, help="LR for Type C embeddings (2e-4 to 5e-4)")
    p.add_argument("--type-a-l2-lambda", type=float, default=1e-3, help="L2 regularization strength toward pretrained Type A rows")
    p.add_argument("--small-weight", type=float, default=3.0, help="Sampling priority multiplier for small OARs")
    p.add_argument("--ood-weight", type=float, default=2.0, help="Sampling priority multiplier for Type B/C OARs")
    p.add_argument("--val-overlap", type=float, default=0.25, help="Sliding-window overlap for per-epoch validation")
    p.add_argument("--val-every", type=int, default=1, help="Validate every K epochs (default 1 per Section 3.3.3)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] Device={device} | Output={args.output_dir} | Seed={args.seed}", flush=True)

    # Save run config for reproducibility
    with open(args.output_dir / "run_config.json", "w") as f:
        json.dump({k: str(v) for k, v in vars(args).items()}, f, indent=2)

    # 1. Build model with Section 3.3.2 embedding initialization & Section 3.3.3 freezing
    model, layout = build_finetune_vista3d(
        pretrained_ckpt=args.pretrained_ckpt,
        categories_json=args.categories_json,
        device=device,
        seed=args.seed,
    )

    # Save embedding row mapping so test-time evaluation knows exact E_c row IDs
    with open(args.output_dir / "embedding_layout.json", "w") as f:
        json.dump(layout.__dict__, f, indent=2)

    # 2. Load train & fixed validation manifests
    train_entries = load_manifest_entries(args.train_manifest, args.preprocessed_dir)
    val_entries = load_manifest_entries(args.val_manifest, args.preprocessed_dir)
    print(
        f"[Data] Train volumes: {len(train_entries)} | Val volumes: {len(val_entries)} | "
        f"Patches/epoch: {len(train_entries) * args.patches_per_volume}",
        flush=True,
    )

    train_ds = SegRapPatchDataset(
        entries=train_entries,
        layout=layout,
        patch_size=args.patch_size,
        patches_per_volume=args.patches_per_volume,
        priority_prob=0.5,
        small_weight=args.small_weight,
        ood_weight=args.ood_weight,
        augment=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=1,  # VISTA3D ClassMappingClassify operates natively at B=1
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    # 3. Loss, Optimizer, Cosine Annealing Scheduler
    loss_mask = torch.ones(47, dtype=torch.float32)
    loss_mask[45:] = 0.0  # Exclude GTVnx & GTVnd per Section 2.3
    criterion = MaskedBinaryDiceCELoss(loss_mask=loss_mask).to(device)

    all_class_vec = torch.tensor(layout.channel_to_row_id, dtype=torch.long, device=device).unsqueeze(1)  # [47, 1]
    param_groups = build_optimizer_param_groups(
        model, lr_base=args.lr_base, lr_type_c=args.lr_type_c
    )
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    zeroshot_floor = load_zeroshot_type_a_floor(args.zeroshot_summary)

    # 4. Epoch CSV logger
    csv_path = args.output_dir / "epoch_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "train_loss", "train_l2_type_a", "lr_base", "lr_type_c",
            "val_type_b_dsc", "val_small_dsc", "val_type_a_dsc",
            "val_type_c_dsc", "val_all45_dsc", "val_large_dsc", "epoch_sec",
        ])

    best_type_b = -1.0
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        # Keep frozen encoder/interactive BatchNorm/InstanceNorm stats fixed
        model.image_encoder.eval()
        model.point_head.eval()

        running_loss = 0.0
        running_l2 = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, (img_t, msk_t) in enumerate(train_loader, start=1):
            img_t = img_t.to(device, non_blocking=True)
            msk_t = msk_t.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = forward_auto_logits(model, img_t, all_class_vec)
                seg_loss = criterion(logits, msk_t)
                l2_pen = model.class_head.class_embeddings.type_a_l2_penalty()
                total_loss = (seg_loss + args.type_a_l2_lambda * l2_pen) / args.grad_accum_steps

            scaler.scale(total_loss).backward()

            if step % args.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(seg_loss.item())
            running_l2 += float(l2_pen.item())

        scheduler.step()
        mean_train_loss = running_loss / max(len(train_loader), 1)
        mean_l2 = running_l2 / max(len(train_loader), 1)
        lr_b = optimizer.param_groups[0]["lr"]
        lr_c = optimizer.param_groups[2]["lr"]

        # Validation
        val_res = None
        if epoch % args.val_every == 0 or epoch == args.epochs:
            val_res = evaluate_validation(
                model=model,
                val_entries=val_entries,
                layout=layout,
                device=device,
                patch_size=args.patch_size,
                overlap=args.val_overlap,
            )

            ep_sec = time.time() - t_ep
            print(
                f"[Epoch {epoch:02d}/{args.epochs:02d}] "
                f"loss={mean_train_loss:.4f} | l2_A={mean_l2:.5f} | "
                f"Val TypeB={val_res['mean_type_b']:.4f} (best={max(best_type_b, val_res['mean_type_b']):.4f}) | "
                f"Small={val_res['mean_small']:.4f} | TypeA={val_res['mean_type_a']:.4f} | "
                f"TypeC={val_res['mean_type_c']:.4f} | All45={val_res['mean_all_45']:.4f} | "
                f"{ep_sec:.1f}s",
                flush=True,
            )

            # Section 3.5 monitoring: flag any Type A organ dropping below N=0 baseline
            if zeroshot_floor:
                degraded = [
                    f"{org}:{val_res['per_organ'][org]:.3f}<{base:.3f}"
                    for org, base in zeroshot_floor.items()
                    if org in val_res["per_organ"] and val_res["per_organ"][org] < base - 0.02
                ]
                if degraded:
                    print(f"  [Warn Sec 3.5] Type A below N=0 baseline: {', '.join(degraded)}", flush=True)

            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    epoch, f"{mean_train_loss:.6f}", f"{mean_l2:.6f}", f"{lr_b:.6e}", f"{lr_c:.6e}",
                    f"{val_res['mean_type_b']:.6f}", f"{val_res['mean_small']:.6f}",
                    f"{val_res['mean_type_a']:.6f}", f"{val_res['mean_type_c']:.6f}",
                    f"{val_res['mean_all_45']:.6f}", f"{val_res['mean_large']:.6f}", f"{ep_sec:.1f}",
                ])

            # Primary checkpoint selection: highest mean Type B validation DSC
            if val_res["mean_type_b"] > best_type_b:
                best_type_b = val_res["mean_type_b"]
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "best_type_b_dsc": best_type_b,
                        "val_summary": val_res,
                        "embedding_layout": layout.__dict__,
                        "state_dict": export_standard_state_dict(model),
                    },
                    args.output_dir / "best_typeB.pt",
                )
                with open(args.output_dir / "best_val_per_organ.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["oar_name", "val_dsc"])
                    for name, score in val_res["per_organ"].items():
                        w.writerow([name, f"{score:.6f}"])
        else:
            ep_sec = time.time() - t_ep
            print(f"[Epoch {epoch:02d}/{args.epochs:02d}] loss={mean_train_loss:.4f} | {ep_sec:.1f}s", flush=True)

    # Save final epoch checkpoint too
    torch.save(
        {
            "epoch": args.epochs,
            "best_epoch": best_epoch,
            "best_type_b_dsc": best_type_b,
            "embedding_layout": layout.__dict__,
            "state_dict": export_standard_state_dict(model),
        },
        args.output_dir / "last_epoch.pt",
    )
    print(f"[Done] Best Type B Val DSC = {best_type_b:.4f} at epoch {best_epoch} -> {args.output_dir / 'best_typeB.pt'}", flush=True)


if __name__ == "__main__":
    main()
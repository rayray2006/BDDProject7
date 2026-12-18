#!/usr/bin/env python3
"""
Section 3.3.2: NV-Segment-CT (VISTA3D) Embedding Initialization & Branch Freezing.

- Retains all 127 pretrained rows of E_c (indices 1..127, plus 0=background).
- Type A (5 OARs): reuses pretrained E_c rows; L2-regularized toward original weights.
- Type B (23 OARs): appends new rows copied from nearest pretrained class (cosine sim).
- Type C (17 OARs): appends new rows with random Gaussian init + higher learning rate.
- GTVnx / GTVnd (2 channels): appends frozen buffer rows (zero gradient + zero loss mask).
- Freezes SegResNet encoder and interactive branch; unfreezes auto-branch decoder,
  class_head.image_post_mapping, class_head.mlp, and Type A/B/C embeddings.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from monai.networks.nets import vista3d132


@dataclass
class EmbeddingLayout:
    oar_names: List[str]                  # 45 OAR names in channel order 0..44
    all_channel_names: List[str]          # 47 names (45 OARs + GTVnx + GTVnd)
    channel_to_row_id: List[int]          # length 47: E_c row index per mask channel
    type_a_channels: List[int]            # indices in 0..44
    type_b_channels: List[int]            # indices in 0..44
    type_c_channels: List[int]            # indices in 0..44
    small_channels: List[int]             # indices in 0..44
    large_channels: List[int]             # indices in 0..44
    gtv_channels: List[int]               # [45, 46]
    type_a_row_ids: List[int]
    type_b_row_ids: List[int]
    type_c_row_ids: List[int]
    gtv_row_ids: List[int]
    total_rows: int


class PartitionedClassEmbedding(nn.Module):
    """
    Drop-in replacement for vista3d.class_head.class_embeddings that exposes
    Type A, Type B, and Type C rows as separate nn.Parameters so AdamW can apply
    distinct learning rates and Type A L2 anchor regularization while keeping
    all untouched pretrained rows and GTV rows strictly frozen.
    """

    def __init__(
        self,
        base_table: torch.Tensor,         # [total_rows, dim] initialized weights
        type_a_rows: List[int],
        type_b_rows: List[int],
        type_c_rows: List[int],
        gtv_rows: List[int],
    ) -> None:
        super().__init__()
        self.num_embeddings, self.embedding_dim = base_table.shape

        # Frozen base table (holds background, untouched pretrained rows, and frozen GTV rows)
        self.register_buffer("frozen_table", base_table.detach().clone())

        # Frozen anchor copy of Type A pretrained rows for L2 regularization (Section 3.3.2)
        self.register_buffer("type_a_idx", torch.tensor(type_a_rows, dtype=torch.long))
        self.register_buffer("type_b_idx", torch.tensor(type_b_rows, dtype=torch.long))
        self.register_buffer("type_c_idx", torch.tensor(type_c_rows, dtype=torch.long))
        self.register_buffer("gtv_idx", torch.tensor(gtv_rows, dtype=torch.long))

        self.register_buffer("type_a_anchor", base_table[self.type_a_idx].detach().clone())

        # Separate trainable Parameter tensors for optimizer param groups
        self.type_a_embs = nn.Parameter(base_table[self.type_a_idx].detach().clone())
        self.type_b_embs = nn.Parameter(base_table[self.type_b_idx].detach().clone())
        self.type_c_embs = nn.Parameter(base_table[self.type_c_idx].detach().clone())

    def assemble_table(self) -> torch.Tensor:
        """Differentiably assemble the full [total_rows, dim] embedding table."""
        table = self.frozen_table.to(dtype=self.type_a_embs.dtype)
        table = table.index_copy(0, self.type_a_idx, self.type_a_embs)
        table = table.index_copy(0, self.type_b_idx, self.type_b_embs)
        table = table.index_copy(0, self.type_c_idx, self.type_c_embs)
        return table

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        table = self.assemble_table()
        return table[indices]

    def type_a_l2_penalty(self) -> torch.Tensor:
        """Mean squared drift of Type A embeddings from their pretrained values."""
        diff = self.type_a_embs - self.type_a_anchor.to(dtype=self.type_a_embs.dtype)
        return (diff ** 2).mean()


def parse_class_categories(cat_json_path: Path) -> List[Dict]:
    """
    Loads configs/segrap_class_categories.json and returns a 45-element list of
    OAR dicts sorted by SegRap2023 channel index (0..44).
    Supports both list-under-'classes' and dict-keyed JSON formats.
    """
    with open(cat_json_path, "r") as f:
        raw = json.load(f)

    if isinstance(raw, dict) and "classes" in raw:
        items = raw["classes"]
        if isinstance(items, dict):
            records = []
            for k, v in items.items():
                rec = dict(v)
                rec.setdefault("name", k)
                records.append(rec)
        else:
            records = list(items)
    elif isinstance(raw, list):
        records = list(raw)
    elif isinstance(raw, dict):
        records = []
        for k, v in raw.items():
            if isinstance(v, dict) and "overlap_type" in v:
                rec = dict(v)
                rec.setdefault("name", k)
                records.append(rec)
    else:
        raise ValueError(f"Unrecognized JSON schema in {cat_json_path}")

    # Sort by channel/class index if present so channel 0..44 matches preprocessed masks
    for key in ("channel_idx", "class_idx", "segrap_id", "index"):
        if records and key in records[0]:
            records.sort(key=lambda r: int(r[key]))
            break

    if len(records) != 45:
        raise ValueError(
            f"Expected 45 OAR records in {cat_json_path}, found {len(records)}."
        )
    return records


def build_finetune_vista3d(
    pretrained_ckpt: Path,
    categories_json: Path,
    device: torch.device,
    seed: int = 42,
) -> Tuple[nn.Module, EmbeddingLayout]:
    """
    Loads pretrained vista3d132, applies Section 3.3.2 embedding initialization,
    and enforces Section 3.3.3 freezing (SegResNet encoder + interactive branch frozen).
    """
    if not pretrained_ckpt.exists():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {pretrained_ckpt}")

    model = vista3d132(encoder_embed_dim=48, in_channels=1)
    ckpt = torch.load(pretrained_ckpt, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt.get("network_weights", ckpt))
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(
        f"[Init] Loaded pretrained VISTA3D ({pretrained_ckpt.name}) | "
        f"missing={len(missing)}, unexpected={len(unexpected)}",
        flush=True,
    )

    records = parse_class_categories(categories_json)

    # Extract original pretrained embedding matrix E_c
    orig_emb_weight = model.class_head.class_embeddings.weight.data.detach().float().clone()
    orig_rows, emb_dim = orig_emb_weight.shape
    if orig_rows < 128:
        raise RuntimeError(f"Expected >= 128 pretrained rows in E_c, got {orig_rows}")

    # Retain rows 0..127 (background + all 127 pretrained classes); append new rows starting at max(orig_rows, 128)
    # Using base_offset = orig_rows guarantees zero collision with any existing VISTA3D slot.
    next_row = orig_rows
    pretrained_std = float(orig_emb_weight[1:128].std().item())
    gen = torch.Generator().manual_seed(seed)

    appended_rows: List[torch.Tensor] = []
    oar_names: List[str] = []
    channel_to_row_id: List[int] = []
    type_a_ch, type_b_ch, type_c_ch = [], [], []
    small_ch, large_ch = [], []
    type_a_rows, type_b_rows, type_c_rows = [], [], []

    for ch_idx, rec in enumerate(records):
        name = rec["name"]
        oar_names.append(name)
        otype = str(rec["overlap_type"]).strip().upper()
        size_cat = str(rec["size_category"]).strip().lower()

        if size_cat == "small":
            small_ch.append(ch_idx)
        else:
            large_ch.append(ch_idx)

        if otype == "A":
            vista_id = int(rec["init_vista_id"])
            channel_to_row_id.append(vista_id)
            type_a_ch.append(ch_idx)
            type_a_rows.append(vista_id)
        elif otype == "B":
            vista_id = int(rec.get("init_vista_id") or rec["proto_nearest_vista_id"])
            new_vec = orig_emb_weight[vista_id].clone()
            appended_rows.append(new_vec)
            channel_to_row_id.append(next_row)
            type_b_ch.append(ch_idx)
            type_b_rows.append(next_row)
            next_row += 1
        elif otype == "C":
            new_vec = torch.randn(emb_dim, generator=gen) * pretrained_std
            appended_rows.append(new_vec)
            channel_to_row_id.append(next_row)
            type_c_ch.append(ch_idx)
            type_c_rows.append(next_row)
            next_row += 1
        else:
            raise ValueError(f"Unknown overlap_type '{otype}' for OAR '{name}'")

    # Append 2 frozen tumor rows (GTVnx, GTVnd) per Section 2.3
    gtv_rows: List[int] = []
    for _ in ("GTVnx", "GTVnd"):
        appended_rows.append(torch.zeros(emb_dim, dtype=torch.float32))
        channel_to_row_id.append(next_row)
        gtv_rows.append(next_row)
        next_row += 1

    full_table = torch.cat([orig_emb_weight, torch.stack(appended_rows, dim=0)], dim=0)

    # Swap class_embeddings with PartitionedClassEmbedding
    model.class_head.class_embeddings = PartitionedClassEmbedding(
        base_table=full_table,
        type_a_rows=type_a_rows,
        type_b_rows=type_b_rows,
        type_c_rows=type_c_rows,
        gtv_rows=gtv_rows,
    )

    layout = EmbeddingLayout(
        oar_names=oar_names,
        all_channel_names=oar_names + ["GTVnx", "GTVnd"],
        channel_to_row_id=channel_to_row_id,
        type_a_channels=type_a_ch,
        type_b_channels=type_b_ch,
        type_c_channels=type_c_ch,
        small_channels=small_ch,
        large_channels=large_ch,
        gtv_channels=[45, 46],
        type_a_row_ids=type_a_rows,
        type_b_row_ids=type_b_rows,
        type_c_row_ids=type_c_rows,
        gtv_row_ids=gtv_rows,
        total_rows=full_table.shape[0],
    )

    # Apply Section 3.3.3 freezing using exact graph tracing
    _freeze_encoder_and_interactive_branch(model, device)

    print(
        f"[Embeddings] Total E_c rows={layout.total_rows} (retained 0..{orig_rows - 1}, "
        f"appended {len(appended_rows)}) | Type A={len(type_a_ch)}, "
        f"Type B={len(type_b_ch)}, Type C={len(type_c_ch)}, GTV=2 (frozen)",
        flush=True,
    )
    return model, layout


def _freeze_encoder_and_interactive_branch(model: nn.Module, device: torch.device) -> None:
    """
    Strictly freezes the shared SegResNet encoder and the interactive branch
    (point_head + any image_encoder layers used when with_point=True).
    Unfreezes only automatic-branch-exclusive decoder params, class_head.image_post_mapping,
    class_head.mlp, and Type A/B/C embedding parameters.
    """
    model.to(device)

    # Trace which image_encoder parameters are touched by the interactive vs automatic path
    for p in model.image_encoder.parameters():
        p.requires_grad = True

    dummy = torch.zeros((1, 1, 32, 32, 32), device=device)

    model.zero_grad(set_to_none=True)
    out_pt, _ = model.image_encoder(dummy, with_point=True, with_label=False)
    if out_pt is not None:
        out_pt.sum().backward()
    interactive_param_ids = {
        id(p) for p in model.image_encoder.parameters() if p.grad is not None
    }

    model.zero_grad(set_to_none=True)
    _, out_auto = model.image_encoder(dummy, with_point=False, with_label=True)
    if out_auto is not None:
        out_auto.sum().backward()
    auto_param_ids = {
        id(p) for p in model.image_encoder.parameters() if p.grad is not None
    }
    model.zero_grad(set_to_none=True)

    auto_only_encoder_ids = auto_param_ids - interactive_param_ids

    # Step 1: Freeze everything globally
    for p in model.parameters():
        p.requires_grad = False

    # Step 2: Unfreeze auto-only decoder parameters inside image_encoder
    unfrozen_decoder_names = []
    for name, p in model.image_encoder.named_parameters():
        if id(p) in auto_only_encoder_ids:
            p.requires_grad = True
            unfrozen_decoder_names.append(f"image_encoder.{name}")

    # Step 3: Unfreeze class_head (image_post_mapping, mlp, and PartitionedClassEmbedding params)
    for name, p in model.class_head.named_parameters():
        p.requires_grad = True

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(
        f"[Freeze] Trainable params: {n_train:,} | Frozen params: {n_frozen:,} | "
        f"Auto-only image_encoder tensors unfrozen: {len(unfrozen_decoder_names)}",
        flush=True,
    )


def build_optimizer_param_groups(
    model: nn.Module,
    lr_base: float = 1e-4,
    lr_type_c: float = 3e-4,
    weight_decay_decoder: float = 1e-5,
) -> List[Dict]:
    """
    Constructs AdamW param groups per Section 3.3.3:
      - Auto decoder + class_head.image_post_mapping + class_head.mlp: lr_base, small weight_decay
      - Type A & Type B embeddings: lr_base, weight_decay=0.0 (Type A uses explicit anchor L2)
      - Type C embeddings: lr_type_c (2e-4 to 5e-4), weight_decay=0.0
    """
    emb_mod: PartitionedClassEmbedding = model.class_head.class_embeddings
    emb_param_ids = {
        id(emb_mod.type_a_embs),
        id(emb_mod.type_b_embs),
        id(emb_mod.type_c_embs),
    }

    decoder_and_mlp_params = [
        p for p in model.parameters() if p.requires_grad and id(p) not in emb_param_ids
    ]

    return [
        {
            "name": "auto_decoder_and_mlp",
            "params": decoder_and_mlp_params,
            "lr": lr_base,
            "weight_decay": weight_decay_decoder,
        },
        {
            "name": "embeddings_type_a_b",
            "params": [emb_mod.type_a_embs, emb_mod.type_b_embs],
            "lr": lr_base,
            "weight_decay": 0.0,
        },
        {
            "name": "embeddings_type_c",
            "params": [emb_mod.type_c_embs],
            "lr": lr_type_c,
            "weight_decay": 0.0,
        },
    ]


def export_standard_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Exports a state_dict compatible with standard MONAI vista3d132 (replacing
    PartitionedClassEmbedding keys with class_head.class_embeddings.weight),
    while also preserving the full expanded embedding table.
    """
    emb_mod: PartitionedClassEmbedding = model.class_head.class_embeddings
    full_table = emb_mod.assemble_table().detach().cpu()

    raw_sd = model.state_dict()
    std_sd: Dict[str, torch.Tensor] = {}
    prefix = "class_head.class_embeddings."
    for k, v in raw_sd.items():
        if k.startswith(prefix):
            continue
        std_sd[k] = v.detach().cpu()
    std_sd["class_head.class_embeddings.weight"] = full_table
    return std_sd
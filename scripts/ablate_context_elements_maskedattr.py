#!/usr/bin/env python3
"""Element-level context ablation for a masked attribute prediction.

For each sampled target text slot, this script predicts the masked attribute
once with the full context, then hides each other valid element one-at-a-time
from the element-stage key/value mask and measures how much the target
prediction changes.

The JSONL output intentionally follows the rollout visualizer record shape:
`top` contains the highest-effect source slots rather than attention scores.
"""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.heads import (  # noqa: E402
    apply_size_output_activation,
    load_decoder_state,
    make_decoder,
    size_output_config_from_checkpoint,
)
from models.two_stage_transformer import AttributeStage, ElementStage  # noqa: E402


def normalize_poster_id(value):
    if value is None:
        return ""
    value = str(value)
    for ch in ('"', "'", "(", ")", ","):
        value = value.replace(ch, "")
    return value.strip()


def load_poster_ids(index_path):
    poster_ids = []
    if not os.path.exists(index_path):
        return poster_ids
    with open(index_path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            next(reader)
        except StopIteration:
            return poster_ids
        for row in reader:
            poster_ids.append(normalize_poster_id(row[0]) if row else "")
    return poster_ids


def source_split_name(split):
    return split.split("_", 1)[0] if split else ""


def default_elements_path(base_dir, split):
    source = source_split_name(split)
    suffix = split.split("_", 1)[1] if split and "_" in split else ""
    candidates = []
    if source and suffix:
        candidates.append(Path(base_dir) / f"crello_{source}_elements_per_image_{suffix}.parquet")
        candidates.append(Path(base_dir) / f"crello_{source}_elements_per_image_{suffix}.csv")
    if source:
        candidates.append(Path(base_dir) / f"crello_{source}_elements_per_image.parquet")
        candidates.append(Path(base_dir) / f"crello_{source}_elements_per_image.csv")
    for path in candidates:
        if path.exists():
            return path
    return None


def parse_context_mask_attrs(value, ckpt_args, mask_attr, tokenizer_order):
    if value == "auto":
        raw = ckpt_args.get("mask_attrs")
        if isinstance(raw, str) and raw not in ("random", "all"):
            attrs = [part.strip() for part in raw.split(",") if part.strip()]
            if mask_attr in attrs:
                return attrs
        return [mask_attr]
    attrs = [part.strip() for part in value.split(",") if part.strip()]
    if not attrs:
        return [mask_attr]
    for name in attrs:
        if name == "aspect":
            raise ValueError("aspect is a visible condition token and cannot be context-masked")
        if name not in tokenizer_order:
            raise ValueError(f"Unknown context mask attr {name!r}; valid: {tokenizer_order}")
    if mask_attr not in attrs:
        attrs.append(mask_attr)
    return attrs


def compute_aspect_ratio(size, transform="log", eps=1e-6):
    width = torch.clamp(size[..., 0], min=eps)
    height = torch.clamp(size[..., 1], min=eps)
    ratio = width / height
    if transform == "log":
        ratio = torch.log(ratio)
    elif transform != "raw":
        raise ValueError(f"Unknown aspect-ratio transform: {transform}")
    return ratio.unsqueeze(-1)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-ckpt", required=True)
    parser.add_argument("--split", default="test_textae_tighttext")
    parser.add_argument("--base-dir", default="data/crello")
    parser.add_argument("--elements-file", default=None)
    parser.add_argument("--out-dir", default="evaluations/ablation")
    parser.add_argument("--mask-attr", default="size")
    parser.add_argument(
        "--mask-size-dim",
        choices=["auto", "both", "width", "height"],
        default="auto",
        help="Use auto to read checkpoint metadata.",
    )
    parser.add_argument("--size-mask-value", type=float, default=None)
    parser.add_argument(
        "--context-mask-attrs",
        default="auto",
        help="Attributes to mask on the target slot; auto reads checkpoint --mask-attrs.",
    )
    parser.add_argument("--random-targets", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--align-threshold", type=float, default=0.06)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--keep-target-visible", action="store_true")
    parser.add_argument("--allow-non-text-size", action="store_true")
    return parser.parse_args()


def load_element_groups(path, poster_ids):
    if path is None:
        return {}
    path = Path(path)
    wanted = set(str(pid) for pid in poster_ids)
    if not wanted:
        return {}
    columns = [
        "poster_id",
        "element_index",
        "image_pos",
        "type",
        "left",
        "top",
        "width",
        "height",
        "font",
        "font_size",
        "text",
        "element_text",
        "canvas_width",
        "canvas_height",
    ]
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq

            available = set(pq.read_schema(path).names)
        except Exception:
            available = set(columns)
        usecols = [col for col in columns if col in available]
        df = pd.read_parquet(path, columns=usecols)
    else:
        df = pd.read_csv(path, usecols=lambda col: col in columns)
    df["poster_id"] = df["poster_id"].astype(str)
    df = df[df["poster_id"].isin(wanted)].copy()
    for col in ["element_index", "image_pos", "type", "left", "top", "width", "height", "font", "font_size", "canvas_width", "canvas_height"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    grouped = {}
    for pid, group in df.groupby("poster_id", sort=False):
        grouped[str(pid)] = group.sort_values(["element_index", "image_pos"]).reset_index(drop=True)
    return grouped


def row_value(row, name, default=np.nan):
    if row is None or name not in row:
        return default
    value = row[name]
    try:
        if pd.isna(value):
            return default
    except TypeError:
        pass
    return value


def bbox_iou(a, b):
    if a is None or b is None:
        return np.nan
    ax0, ay0 = float(row_value(a, "left", 0)), float(row_value(a, "top", 0))
    aw, ah = float(row_value(a, "width", 0)), float(row_value(a, "height", 0))
    bx0, by0 = float(row_value(b, "left", 0)), float(row_value(b, "top", 0))
    bw, bh = float(row_value(b, "width", 0)), float(row_value(b, "height", 0))
    ax1, ay1 = ax0 + max(0.0, aw), ay0 + max(0.0, ah)
    bx1, by1 = bx0 + max(0.0, bw), by0 + max(0.0, bh)
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter
    return inter / area if area > 0 else np.nan


def relation_features(target_row, source_row, align_threshold):
    if target_row is None or source_row is None:
        return {
            "center_distance": np.nan,
            "abs_dx": np.nan,
            "abs_dy": np.nan,
            "same_column": "",
            "same_row": "",
            "same_font": "",
            "bbox_iou": np.nan,
        }
    canvas_w = float(row_value(target_row, "canvas_width", 1000.0) or 1000.0)
    canvas_h = float(row_value(target_row, "canvas_height", 1000.0) or 1000.0)
    tx = (float(row_value(target_row, "left", 0.0)) + float(row_value(target_row, "width", 0.0)) / 2.0) / canvas_w
    ty = (float(row_value(target_row, "top", 0.0)) + float(row_value(target_row, "height", 0.0)) / 2.0) / canvas_h
    sx = (float(row_value(source_row, "left", 0.0)) + float(row_value(source_row, "width", 0.0)) / 2.0) / canvas_w
    sy = (float(row_value(source_row, "top", 0.0)) + float(row_value(source_row, "height", 0.0)) / 2.0) / canvas_h
    dx = abs(sx - tx)
    dy = abs(sy - ty)
    target_font = int(float(row_value(target_row, "font", 0) or 0))
    source_font = int(float(row_value(source_row, "font", 0) or 0))
    return {
        "center_distance": float(math.hypot(dx, dy)),
        "abs_dx": float(dx),
        "abs_dy": float(dy),
        "same_column": bool(dx <= align_threshold),
        "same_row": bool(dy <= align_threshold),
        "same_font": bool(target_font != 0 and target_font == source_font),
        "bbox_iou": float(bbox_iou(target_row, source_row)),
    }


def make_models(ckpt, schema, fields, tokenizer_order, font_all, type_all, slots):
    num_fonts = schema.get("font", {}).get("num_fonts", int(font_all.max() + 1))
    if "attr_stage" in ckpt and "tokenizer.font_emb.weight" in ckpt["attr_stage"]:
        num_fonts = int(ckpt["attr_stage"]["tokenizer.font_emb.weight"].shape[0])
    num_roles = schema.get("type", {}).get("num_types", int(type_all.max() + 1))
    attr_stage = AttributeStage(
        img_dim=fields["image"]["dim"],
        text_render_dim=fields.get("text_render", {}).get("dim", 0),
        txt_dim=fields["text"]["dim"],
        aspect_dim=1 if "aspect" in tokenizer_order else 0,
        d_attr=128,
        D_elem=256,
        num_fonts=num_fonts,
    )
    elem_stage = ElementStage(
        D_elem=256,
        num_roles=num_roles,
        max_slots=slots,
        num_attributes=len(tokenizer_order),
    )
    return attr_stage, elem_stage


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.model_ckpt, map_location="cpu")
    ckpt_args = ckpt.get("args") or {}
    ckpt_task = ckpt.get("task") or {}
    tokenizer_order = ckpt.get("tokenizer_order", ["image", "text", "pos", "size", "angle", "opacity", "font"])
    if args.mask_attr not in tokenizer_order:
        raise ValueError(f"--mask-attr {args.mask_attr!r} is not in tokenizer_order {tokenizer_order}")
    if args.mask_attr != "size":
        raise ValueError("This script currently supports --mask-attr size.")

    if args.mask_size_dim == "auto":
        mask_size_dim = ckpt_args.get("mask_size_dim") or ckpt_task.get("size_mask_dim") or "both"
    else:
        mask_size_dim = args.mask_size_dim
    if mask_size_dim not in ("both", "width", "height"):
        mask_size_dim = "both"
    partial_size_mask = mask_size_dim != "both"
    size_dim_index = {"width": 0, "height": 1}.get(mask_size_dim)
    size_mask_value = (
        args.size_mask_value
        if args.size_mask_value is not None
        else ckpt_args.get("size_mask_value", ckpt_task.get("size_mask_value", -1.0))
    )
    context_mask_attrs = parse_context_mask_attrs(args.context_mask_attrs, ckpt_args, args.mask_attr, tokenizer_order)
    use_aspect_ratio = bool(ckpt_args.get("use_aspect_ratio") or "aspect" in tokenizer_order)
    aspect_ratio_transform = ckpt_args.get("aspect_ratio_transform") or ckpt_task.get("aspect_ratio_transform") or "log"
    size_output_config = size_output_config_from_checkpoint(ckpt)

    prefix = f"poster_input_{args.split}"
    base = args.base_dir
    x_all = np.load(os.path.join(base, f"{prefix}_X.npy"), mmap_mode="r")
    mask_all = np.load(os.path.join(base, f"{prefix}_mask.npy"), mmap_mode="r")
    font_all = np.load(os.path.join(base, f"{prefix}_font_idx.npy"), mmap_mode="r")
    type_all = np.load(os.path.join(base, f"{prefix}_type_idx.npy"), mmap_mode="r")
    with open(os.path.join(base, f"{prefix}_schema.json"), encoding="utf-8") as handle:
        schema = json.load(handle)
    fields = {field["name"]: field for field in schema["fields"]}
    poster_ids = load_poster_ids(os.path.join(base, f"{prefix}_index.csv"))
    slots = x_all.shape[1]

    valid_all = np.asarray(mask_all == 1)
    if args.mask_attr == "size" and not args.allow_non_text_size:
        present_all = np.asarray(font_all != 0)
    else:
        present_all = np.ones_like(valid_all, dtype=bool)
    target_posters, target_slots = np.nonzero(valid_all & present_all)
    if len(target_posters) == 0:
        raise ValueError("No eligible target slots found.")
    rng = np.random.default_rng(int(args.seed))
    sample_count = min(int(args.random_targets), len(target_posters))
    chosen = rng.choice(len(target_posters), size=sample_count, replace=False)
    targets = [(int(target_posters[idx]), int(target_slots[idx])) for idx in chosen]
    targets.sort()

    elements_path = Path(args.elements_file) if args.elements_file else default_elements_path(base, args.split)
    grouped_rows = load_element_groups(elements_path, [poster_ids[i] for i, _slot in targets if i < len(poster_ids)])

    attr_stage, elem_stage = make_models(ckpt, schema, fields, tokenizer_order, font_all, type_all, slots)
    decoder = make_decoder(256, fields[args.mask_attr]["dim"])
    attr_stage.load_state_dict(ckpt["attr_stage"])
    elem_stage.load_state_dict(ckpt["elem_stage"])
    load_decoder_state(decoder, ckpt["decoders"][args.mask_attr])
    attr_stage.to(device).eval()
    elem_stage.to(device).eval()
    decoder.to(device).eval()

    source_records = []
    target_records = []
    jsonl_records = []
    tok_idx = tokenizer_order.index(args.mask_attr)

    for target_rank, (poster_idx, target_slot) in enumerate(targets, start=1):
        x_np = np.array(x_all[poster_idx : poster_idx + 1])
        mask_np = np.array(mask_all[poster_idx : poster_idx + 1])
        font_np = np.array(font_all[poster_idx : poster_idx + 1])
        type_np = np.array(type_all[poster_idx : poster_idx + 1])
        valid_sources = [int(j) for j in np.nonzero(mask_np[0] == 1)[0] if int(j) != target_slot]
        if not valid_sources:
            continue

        batch_n = len(valid_sources) + 1
        x = torch.from_numpy(np.repeat(x_np, batch_n, axis=0)).float().to(device)
        valid_mask = torch.from_numpy(np.repeat(mask_np, batch_n, axis=0)).to(device) == 1
        font = torch.from_numpy(np.repeat(font_np, batch_n, axis=0)).long().to(device)
        typ = torch.from_numpy(np.repeat(type_np, batch_n, axis=0)).long().to(device)

        img = x[:, :, fields["image"]["offset"][0] : fields["image"]["offset"][1]]
        text_render = (
            x[:, :, fields["text_render"]["offset"][0] : fields["text_render"]["offset"][1]]
            if "text_render" in fields
            else None
        )
        text = x[:, :, fields["text"]["offset"][0] : fields["text"]["offset"][1]]
        pos = x[:, :, fields["pos"]["offset"][0] : fields["pos"]["offset"][1]]
        size = x[:, :, fields["size"]["offset"][0] : fields["size"]["offset"][1]]
        angle = x[:, :, fields["angle"]["offset"][0] : fields["angle"]["offset"][1]]
        opacity = x[:, :, fields["opacity"]["offset"][0] : fields["opacity"]["offset"][1]]

        sampled = torch.zeros((batch_n, slots), dtype=torch.bool, device=device)
        sampled[:, target_slot] = True
        slot_attr_mask = torch.zeros((batch_n, slots, len(tokenizer_order)), dtype=torch.bool, device=device)
        masked_attr_id = torch.zeros((batch_n, slots), dtype=torch.long, device=device)
        for attr_name in context_mask_attrs:
            attr_idx = tokenizer_order.index(attr_name)
            if not (partial_size_mask and attr_name == "size"):
                slot_attr_mask[:, :, attr_idx] = sampled
            masked_attr_id[sampled] = attr_idx + 1

        input_mask = valid_mask.clone()
        if not args.keep_target_visible:
            input_mask[sampled] = False
        for row_idx, source_slot in enumerate(valid_sources, start=1):
            input_mask[row_idx, source_slot] = False

        size_input = size
        elem_mask_attr_mask = slot_attr_mask
        if partial_size_mask:
            elem_mask_attr_mask = slot_attr_mask.clone()
            size_input = size.clone()
            elem_mask_attr_mask[:, :, tok_idx] |= sampled
            selected_dim = size_input[:, :, size_dim_index]
            size_input[:, :, size_dim_index] = torch.where(
                sampled,
                torch.full_like(selected_dim, float(size_mask_value)),
                selected_dim,
            )
        aspect = compute_aspect_ratio(size, aspect_ratio_transform) if use_aspect_ratio else None

        with torch.no_grad():
            elem_emb = attr_stage(
                img,
                text,
                pos,
                size_input,
                angle,
                opacity,
                font,
                text_render=text_render,
                aspect=aspect,
                slot_attr_mask=slot_attr_mask,
            )
            ctx = elem_stage(
                elem_emb,
                role_idx=typ,
                mask=input_mask,
                masked_attr_id=masked_attr_id,
                masked_attr_mask=elem_mask_attr_mask,
            )
            pred = decoder(ctx)
            pred = apply_size_output_activation(pred, size_output_config)

        pred_np = pred[:, target_slot].detach().cpu().numpy().astype(float)
        base_pred = pred_np[0]
        gt = x_np[0, target_slot, fields["size"]["offset"][0] : fields["size"]["offset"][1]].astype(float)
        base_abs_err = np.abs(base_pred - gt)

        poster_id = poster_ids[poster_idx] if poster_idx < len(poster_ids) else ""
        group = grouped_rows.get(str(poster_id))
        target_row = group.iloc[target_slot].to_dict() if group is not None and target_slot < len(group) else None

        rows_for_target = []
        for row_idx, source_slot in enumerate(valid_sources, start=1):
            ablated_pred = pred_np[row_idx]
            delta = ablated_pred - base_pred
            effect = np.abs(delta)
            ablated_abs_err = np.abs(ablated_pred - gt)
            source_row = group.iloc[source_slot].to_dict() if group is not None and source_slot < len(group) else None
            rel = relation_features(target_row, source_row, args.align_threshold)
            source_font = int(float(row_value(source_row, "font", int(font_np[0, source_slot])) or 0))
            source_type = int(float(row_value(source_row, "type", int(type_np[0, source_slot])) or 0))
            rec = {
                "target_rank": target_rank,
                "poster_idx": poster_idx,
                "poster_id": poster_id,
                "target_slot": target_slot,
                "source_slot": source_slot,
                "source_is_text": bool(source_font != 0),
                "source_font": source_font,
                "source_type": source_type,
                "target_font": int(font_np[0, target_slot]),
                "target_type": int(type_np[0, target_slot]),
                "n_valid_elements": int((mask_np[0] == 1).sum()),
                "n_text_elements": int(((mask_np[0] == 1) & (font_np[0] != 0)).sum()),
                "gt_width": float(gt[0]),
                "gt_height": float(gt[1]),
                "base_pred_width": float(base_pred[0]),
                "base_pred_height": float(base_pred[1]),
                "ablated_pred_width": float(ablated_pred[0]),
                "ablated_pred_height": float(ablated_pred[1]),
                "delta_width": float(delta[0]),
                "delta_height": float(delta[1]),
                "effect_width": float(effect[0]),
                "effect_height": float(effect[1]),
                "effect_mean_abs": float(effect.mean()),
                "effect_l2": float(np.linalg.norm(delta)),
                "base_abs_err_width": float(base_abs_err[0]),
                "base_abs_err_height": float(base_abs_err[1]),
                "ablated_abs_err_width": float(ablated_abs_err[0]),
                "ablated_abs_err_height": float(ablated_abs_err[1]),
                "delta_abs_err_width": float(ablated_abs_err[0] - base_abs_err[0]),
                "delta_abs_err_height": float(ablated_abs_err[1] - base_abs_err[1]),
                "delta_abs_err_mean": float((ablated_abs_err - base_abs_err).mean()),
                **rel,
            }
            rows_for_target.append(rec)
            source_records.append(rec)

        rows_for_target.sort(key=lambda item: item["effect_mean_abs"], reverse=True)
        top = [[int(item["source_slot"]), float(item["effect_mean_abs"])] for item in rows_for_target[: args.top_k]]
        top_text_count = sum(1 for item in rows_for_target[: args.top_k] if item["source_is_text"])
        top_same_col_count = sum(1 for item in rows_for_target[: args.top_k] if item["same_column"] is True)
        top_same_row_count = sum(1 for item in rows_for_target[: args.top_k] if item["same_row"] is True)
        nearest_text_slot = None
        finite_text = [item for item in source_records if item["poster_idx"] == poster_idx and item["target_slot"] == target_slot and item["source_is_text"] and np.isfinite(item["center_distance"])]
        if finite_text:
            nearest_text_slot = min(finite_text, key=lambda item: item["center_distance"])["source_slot"]
        target_summary = {
            "target_rank": target_rank,
            "poster_idx": poster_idx,
            "poster_id": poster_id,
            "target_slot": target_slot,
            "n_valid_elements": int((mask_np[0] == 1).sum()),
            "n_text_elements": int(((mask_np[0] == 1) & (font_np[0] != 0)).sum()),
            "gt_width": float(gt[0]),
            "gt_height": float(gt[1]),
            "base_pred_width": float(base_pred[0]),
            "base_pred_height": float(base_pred[1]),
            "base_abs_err_width": float(base_abs_err[0]),
            "base_abs_err_height": float(base_abs_err[1]),
            "base_abs_err_mean": float(base_abs_err.mean()),
            "top1_source_slot": int(rows_for_target[0]["source_slot"]) if rows_for_target else "",
            "top1_effect_mean_abs": float(rows_for_target[0]["effect_mean_abs"]) if rows_for_target else np.nan,
            "top1_source_is_text": bool(rows_for_target[0]["source_is_text"]) if rows_for_target else "",
            "top1_same_column": rows_for_target[0]["same_column"] if rows_for_target else "",
            "top1_same_row": rows_for_target[0]["same_row"] if rows_for_target else "",
            "top1_center_distance": rows_for_target[0]["center_distance"] if rows_for_target else np.nan,
            "top6_text_count": int(top_text_count),
            "top6_same_column_count": int(top_same_col_count),
            "top6_same_row_count": int(top_same_row_count),
            "nearest_text_slot": "" if nearest_text_slot is None else int(nearest_text_slot),
            "nearest_text_in_top6": "" if nearest_text_slot is None else bool(nearest_text_slot in [slot for slot, _score in top]),
            "sum_effect_mean_abs": float(sum(item["effect_mean_abs"] for item in rows_for_target)),
            "mean_effect_mean_abs": float(np.mean([item["effect_mean_abs"] for item in rows_for_target])) if rows_for_target else np.nan,
        }
        target_records.append(target_summary)
        jsonl_records.append(
            {
                "poster_idx": poster_idx,
                "poster_id": poster_id,
                "slot": target_slot,
                "font_idx": int(font_np[0, target_slot]),
                "is_text": bool(font_np[0, target_slot] != 0),
                "mask_attr": args.mask_attr,
                "context_mask_attrs": context_mask_attrs,
                "mask_size_dim": mask_size_dim,
                "size_mask_value": float(size_mask_value),
                "top": top,
                "gt": gt.tolist(),
                "pred": base_pred.tolist(),
                "pred_display": base_pred.tolist(),
                "abs_err": base_abs_err.tolist(),
                "score_label": "Ablation effect",
                "source_label": "top ablation source",
                "title_prefix": "Ablation Overlay",
                "ablation": {
                    "method": "hide_source_from_element_stage_key_value_mask",
                    "effect": "mean_abs_change_in_target_size_prediction",
                },
            }
        )

    stem = f"element_ablation_{args.mask_attr}_{args.split}_random{sample_count}_seed{args.seed}"
    source_csv = out_dir / f"{stem}_sources.csv"
    target_csv = out_dir / f"{stem}_targets.csv"
    summary_csv = out_dir / f"{stem}_summary.csv"
    jsonl_path = out_dir / f"{stem}.jsonl"

    pd.DataFrame(source_records).to_csv(source_csv, index=False)
    pd.DataFrame(target_records).to_csv(target_csv, index=False)
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for rec in jsonl_records:
            handle.write(json.dumps([rec]) + "\n")

    source_df = pd.DataFrame(source_records)
    target_df = pd.DataFrame(target_records)
    summary = []
    if not source_df.empty:
        summary.append({"metric": "n_targets", "value": float(len(target_df))})
        summary.append({"metric": "n_source_ablations", "value": float(len(source_df))})
        summary.append({"metric": "base_width_mae", "value": float(target_df["base_abs_err_width"].mean())})
        summary.append({"metric": "base_height_mae", "value": float(target_df["base_abs_err_height"].mean())})
        summary.append({"metric": "base_avg_mae", "value": float(target_df["base_abs_err_mean"].mean())})
        summary.append({"metric": "mean_source_effect", "value": float(source_df["effect_mean_abs"].mean())})
        summary.append({"metric": "median_source_effect", "value": float(source_df["effect_mean_abs"].median())})
        summary.append({"metric": "p95_source_effect", "value": float(source_df["effect_mean_abs"].quantile(0.95))})
        summary.append({"metric": "top1_mean_effect", "value": float(target_df["top1_effect_mean_abs"].mean())})
        summary.append({"metric": "top1_text_rate", "value": float(target_df["top1_source_is_text"].astype(float).mean())})
        summary.append({"metric": "top6_text_count_mean", "value": float(target_df["top6_text_count"].mean())})
        summary.append({"metric": "top6_same_column_count_mean", "value": float(target_df["top6_same_column_count"].mean())})
        summary.append({"metric": "top6_same_row_count_mean", "value": float(target_df["top6_same_row_count"].mean())})
        nearest = target_df["nearest_text_in_top6"]
        nearest = nearest[nearest != ""]
        if len(nearest) > 0:
            summary.append({"metric": "nearest_text_in_top6_rate", "value": float(nearest.astype(float).mean())})
        by_text = source_df.groupby("source_is_text")["effect_mean_abs"].agg(["count", "mean", "median"]).reset_index()
        for _, row in by_text.iterrows():
            prefix = "text_source" if bool(row["source_is_text"]) else "nontext_source"
            summary.append({"metric": f"{prefix}_count", "value": float(row["count"])})
            summary.append({"metric": f"{prefix}_mean_effect", "value": float(row["mean"])})
            summary.append({"metric": f"{prefix}_median_effect", "value": float(row["median"])})
    pd.DataFrame(summary).to_csv(summary_csv, index=False)

    print(f"Wrote {len(source_records)} source ablations to {source_csv}")
    print(f"Wrote {len(target_records)} target summaries to {target_csv}")
    print(f"Wrote summary to {summary_csv}")
    print(f"Wrote visualizer JSONL to {jsonl_path}")
    if summary:
        print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Attribute-stage attention and own-attribute ablation analysis.

For sampled target text slots, this script:

1. Masks a target attribute such as size or pos.
2. Captures attention rollout inside the AttributeStage transformer for the
   target element.
3. Ablates each other attribute token of the same target element one at a time.
4. Measures how much the final masked-attribute prediction changes.

This complements element-stage rollout/ablation:

* element stage: source element -> target element
* attribute stage: own source attribute -> masked target attribute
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
from models.one_stage_transformer import architecture_from_checkpoint, build_stages  # noqa: E402


def normalize_poster_id(value):
    if value is None:
        return ""
    value = str(value)
    for ch in ('"', "'", "(", ")", ","):
        value = value.replace(ch, "")
    return value.strip()


def load_poster_ids(index_path):
    poster_ids = []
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


def load_canvas_sizes(base_dir, split, expected_count, coord_scale=1000.0):
    poster_ids = load_poster_ids(Path(base_dir) / f"poster_input_{split}_index.csv")
    if len(poster_ids) != expected_count:
        raise ValueError(
            f"Poster index count mismatch for {split}: "
            f"{len(poster_ids)} ids vs {expected_count} inputs"
        )
    csv_path = Path(base_dir) / f"crello_{source_split_name(split)}.csv"
    canvas_by_id = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pid = normalize_poster_id(row.get("id") or row.get("poster_id"))
            if not pid:
                continue
            try:
                canvas_by_id[pid] = (
                    float(row["canvas_width"]) / float(coord_scale),
                    float(row["canvas_height"]) / float(coord_scale),
                )
            except (KeyError, TypeError, ValueError):
                continue
    missing = [pid for pid in poster_ids if pid not in canvas_by_id]
    if missing:
        raise ValueError(f"Missing canvas size for {len(missing)} posters; first={missing[:5]}")
    return np.asarray([canvas_by_id[pid] for pid in poster_ids], dtype=np.float32)


def compute_aspect_ratio(size, transform="log", eps=1e-6):
    width = size[..., 0:1].clamp_min(eps)
    height = size[..., 1:2].clamp_min(eps)
    ratio = width / height
    if transform == "raw":
        return ratio
    if transform != "log":
        raise ValueError(f"Unknown aspect-ratio transform: {transform}")
    return torch.log(ratio)


def convert_pos_prediction_for_display(
    pred_vec,
    size_vec,
    pos_dim_index,
    transform,
    normalization="fixed",
    canvas_size_vec=None,
    eps=1e-9,
):
    pred_vec = pred_vec.copy()
    if pos_dim_index is None:
        coord_pred = pred_vec.copy()
    else:
        coord_pred = float(pred_vec[pos_dim_index])
    if normalization == "canvas":
        if canvas_size_vec is None:
            raise ValueError("Canvas-normalized position prediction requires canvas_size_vec")
        if pos_dim_index is None:
            coord_pred = coord_pred * np.maximum(canvas_size_vec, eps)
        else:
            coord_pred *= max(float(canvas_size_vec[pos_dim_index]), eps)
    elif normalization != "fixed":
        raise ValueError(f"Unknown position target normalization: {normalization}")

    if transform == "coordinate":
        if normalization == "fixed":
            return pred_vec
        if pos_dim_index is None:
            pred_vec = coord_pred
        else:
            pred_vec[pos_dim_index] = coord_pred
        return pred_vec
    if transform == "center":
        if pos_dim_index is not None:
            raise ValueError("center position transform expects full position prediction")
        return coord_pred - 0.5 * size_vec
    if transform == "vertical-center":
        if pos_dim_index != 1:
            raise ValueError("vertical-center position transform expects top prediction")
        pred_vec[pos_dim_index] = coord_pred - 0.5 * size_vec[1]
        return pred_vec
    raise ValueError(f"Unknown position target transform: {transform}")


def parse_context_mask_attrs(value, ckpt_args, mask_attr, tokenizer_order):
    if value == "auto":
        raw = ckpt_args.get("mask_attrs")
        if isinstance(raw, str) and raw not in ("random", "all"):
            attrs = [part.strip() for part in raw.split(",") if part.strip()]
            attrs = [name for name in attrs if name in tokenizer_order and name != "aspect"]
            if mask_attr in attrs:
                return attrs
        return [mask_attr]
    attrs = [part.strip() for part in value.split(",") if part.strip()]
    if not attrs:
        return [mask_attr]
    if mask_attr not in attrs:
        attrs.append(mask_attr)
    return attrs


def register_attention_hooks(transformer_encoder, store):
    for layer in transformer_encoder.layers:
        mha = layer.self_attn
        original_forward = mha.forward

        def make_forward(orig):
            def wrapped_forward(query, key, value, *args, **kwargs):
                kwargs["need_weights"] = True
                kwargs["average_attn_weights"] = False
                out = orig(query, key, value, *args, **kwargs)
                if isinstance(out, tuple) and len(out) >= 2:
                    store.append(out[1].detach().cpu())
                return out

            return wrapped_forward

        mha.forward = make_forward(original_forward)


def compute_rollout(attns, n_head, seq_len):
    mats = []
    for attn in attns:
        if attn.dim() == 4:
            mats.append(attn.mean(dim=1).numpy())
        elif attn.dim() == 3:
            batch_or_heads, m, n = attn.shape
            if n_head > 1 and batch_or_heads % n_head == 0:
                batch = batch_or_heads // n_head
                mats.append(attn.view(batch, n_head, m, n).mean(dim=1).numpy())
            else:
                mats.append(attn.numpy())
        else:
            raise ValueError(f"Unexpected attention shape: {tuple(attn.shape)}")
    mats = np.stack(mats, axis=0)
    for layer_idx in range(mats.shape[0]):
        mats[layer_idx] = mats[layer_idx] + np.eye(seq_len)[None, :, :]
        mats[layer_idx] = mats[layer_idx] / (mats[layer_idx].sum(axis=-1, keepdims=True) + 1e-12)
    rollout = np.eye(seq_len)[None, :, :].repeat(mats.shape[1], axis=0)
    for layer_idx in range(mats.shape[0]):
        rollout = np.matmul(rollout, mats[layer_idx])
    return rollout


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 2 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    x = pd.Series(np.asarray(x, dtype=np.float64))
    y = pd.Series(np.asarray(y, dtype=np.float64))
    return pearson(x.rank(method="average").to_numpy(), y.rank(method="average").to_numpy())


def make_models(ckpt, schema, fields, tokenizer_order, font_all, type_all, slots):
    ckpt_args = ckpt.get("args") or {}
    ckpt_task = ckpt.get("task") or {}
    use_aspect_ratio = bool(ckpt_args.get("use_aspect_ratio") or "aspect" in tokenizer_order)
    num_fonts = schema.get("font", {}).get("num_fonts", int(font_all.max() + 1))
    if "attr_stage" in ckpt and "tokenizer.font_emb.weight" in ckpt["attr_stage"]:
        num_fonts = int(ckpt["attr_stage"]["tokenizer.font_emb.weight"].shape[0])
    num_roles = schema.get("type", {}).get("num_types", int(type_all.max() + 1))
    architecture, one_stage_layers = architecture_from_checkpoint(ckpt)
    attr_stage, elem_stage = build_stages(
        architecture,
        img_dim=fields["image"]["dim"],
        text_render_dim=fields.get("text_render", {}).get("dim", 0),
        txt_dim=fields["text"]["dim"],
        aspect_dim=1 if use_aspect_ratio else 0,
        d_attr=128,
        D_elem=256,
        num_fonts=num_fonts,
        num_roles=num_roles,
        max_slots=slots,
        num_attributes=len(tokenizer_order),
        one_stage_layers=one_stage_layers,
        patch_dim=int((ckpt.get("model_config") or {}).get("patch_dim", 0)),
    )
    return attr_stage, elem_stage, ckpt_args, ckpt_task


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-ckpt", required=True)
    parser.add_argument("--split", default="test_textae_tighttext")
    parser.add_argument("--base-dir", default="data/crello")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mask-attr", choices=["size", "pos"], required=True)
    parser.add_argument("--random-targets", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--context-mask-attrs", default="auto")
    parser.add_argument("--top-k", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.model_ckpt, map_location="cpu")
    tokenizer_order = ckpt.get("tokenizer_order", ["image", "text", "pos", "size", "angle", "opacity", "font"])
    if args.mask_attr not in tokenizer_order:
        raise ValueError(f"{args.mask_attr!r} is not in tokenizer_order={tokenizer_order}")

    prefix = Path(args.base_dir) / f"poster_input_{args.split}"
    x_all = np.load(f"{prefix}_X.npy", mmap_mode="r")
    mask_all = np.load(f"{prefix}_mask.npy", mmap_mode="r")
    font_all = np.load(f"{prefix}_font_idx.npy", mmap_mode="r")
    type_all = np.load(f"{prefix}_type_idx.npy", mmap_mode="r")
    with open(f"{prefix}_schema.json", "r", encoding="utf-8") as handle:
        schema = json.load(handle)
    fields = {field["name"]: field for field in schema["fields"]}
    poster_ids = load_poster_ids(f"{prefix}_index.csv")

    attr_stage, elem_stage, ckpt_args, ckpt_task = make_models(
        ckpt, schema, fields, tokenizer_order, font_all, type_all, x_all.shape[1]
    )
    attr_stage.load_state_dict(ckpt["attr_stage"])
    elem_stage.load_state_dict(ckpt["elem_stage"])
    decoder = make_decoder(256, fields[args.mask_attr]["dim"])
    load_decoder_state(decoder, ckpt["decoders"][args.mask_attr])
    size_output_config = size_output_config_from_checkpoint(ckpt)

    attr_stage.to(device).eval()
    elem_stage.to(device).eval()
    decoder.to(device).eval()

    ckpt_args = ckpt_args or {}
    ckpt_task = ckpt_task or {}
    context_mask_attrs = parse_context_mask_attrs(
        args.context_mask_attrs, ckpt_args, args.mask_attr, tokenizer_order
    )
    use_aspect_ratio = bool(ckpt_args.get("use_aspect_ratio") or "aspect" in tokenizer_order)
    aspect_ratio_transform = ckpt_args.get("aspect_ratio_transform") or ckpt_task.get("aspect_ratio_transform") or "log"
    pos_target_transform = ckpt_args.get("pos_target_transform") or ckpt_task.get("pos_target_transform") or "coordinate"
    pos_target_normalization = ckpt_args.get("pos_target_normalization") or ckpt_task.get("pos_target_normalization") or "fixed"
    canvas_sizes_all = None
    if args.mask_attr == "pos" and (
        pos_target_transform != "coordinate" or pos_target_normalization != "fixed"
    ):
        coord_scale = float(ckpt_args.get("coord_scale") or ckpt_task.get("coord_scale") or 1000.0)
        canvas_sizes_all = load_canvas_sizes(args.base_dir, args.split, x_all.shape[0], coord_scale=coord_scale)

    eligible = np.argwhere((np.asarray(mask_all) == 1) & (np.asarray(font_all) != 0))
    if eligible.size == 0:
        raise ValueError("No eligible text target slots found")
    rng = np.random.default_rng(int(args.seed))
    count = min(int(args.random_targets), int(len(eligible)))
    chosen = eligible[rng.choice(len(eligible), size=count, replace=False)]

    attn_store = []
    register_attention_hooks(attr_stage.attr_transformer.net, attn_store)
    attr_names = list(attr_stage.tokenizer.attr_names)
    attr_index = {name: idx for idx, name in enumerate(attr_names)}
    target_attr_idx = attr_index[args.mask_attr]
    attr_candidates = [name for name in attr_names if name != args.mask_attr]

    astart, aend = fields[args.mask_attr]["offset"]
    size_start, size_end = fields["size"]["offset"]

    def run_prediction(poster_idx, slot_idx, extra_mask_attr=None, capture_attention=False):
        x_np = np.array(x_all[poster_idx : poster_idx + 1])
        x = torch.from_numpy(x_np).float().to(device)
        valid_mask = torch.from_numpy(np.array(mask_all[poster_idx : poster_idx + 1])).to(device)
        font = torch.from_numpy(np.array(font_all[poster_idx : poster_idx + 1])).long().to(device)
        typ = torch.from_numpy(np.array(type_all[poster_idx : poster_idx + 1])).long().to(device)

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

        sampled = torch.zeros((1, x_all.shape[1]), dtype=torch.bool, device=device)
        sampled[0, int(slot_idx)] = True
        slot_attr_mask = torch.zeros((1, x_all.shape[1], len(tokenizer_order)), dtype=torch.bool, device=device)
        masked_attr_id = torch.zeros((1, x_all.shape[1]), dtype=torch.long, device=device)
        for attr_name in context_mask_attrs:
            tok_idx = tokenizer_order.index(attr_name)
            slot_attr_mask[:, :, tok_idx] = sampled
            masked_attr_id[sampled] = tok_idx + 1
        if extra_mask_attr is not None:
            if extra_mask_attr not in tokenizer_order:
                raise ValueError(f"Cannot mask {extra_mask_attr!r}; tokenizer_order={tokenizer_order}")
            slot_attr_mask[0, int(slot_idx), tokenizer_order.index(extra_mask_attr)] = True

        input_mask = valid_mask.clone()
        input_mask[sampled] = 0
        elem_mask_attr_mask = slot_attr_mask
        aspect = compute_aspect_ratio(size, aspect_ratio_transform) if use_aspect_ratio else None

        attn_store.clear()
        with torch.no_grad():
            tokens = attr_stage.tokenizer(
                img,
                text,
                pos,
                size,
                angle,
                opacity,
                font,
                text_render=text_render,
                aspect=aspect,
                slot_attr_mask=slot_attr_mask,
            )
            bs_slots = tokens.size(0) * tokens.size(1)
            tokens_flat = tokens.view(bs_slots, tokens.size(2), tokens.size(3))
            tokens_out = attr_stage.attr_transformer(tokens_flat)
            logits = torch.einsum("bnd,d->bn", tokens_out, attr_stage.pooler.query) * attr_stage.pooler.scale
            pool_attn = torch.softmax(logits, dim=-1)
            pooled = (tokens_out * pool_attn.unsqueeze(-1)).sum(dim=1)
            elem_emb = attr_stage.elem_proj(pooled).view(1, x_all.shape[1], attr_stage.D_elem)
            ctx = elem_stage(
                elem_emb,
                role_idx=typ,
                mask=input_mask,
                masked_attr_id=masked_attr_id,
                masked_attr_mask=elem_mask_attr_mask,
            )
            pred = decoder(ctx)
            if args.mask_attr == "size":
                pred = apply_size_output_activation(pred, size_output_config)

        pred_vec = pred[0, int(slot_idx)].detach().cpu().numpy().astype(float)
        gt_vec = x_np[0, int(slot_idx), astart:aend].astype(float)
        display_pred = pred_vec.copy()
        if args.mask_attr == "pos" and (
            pos_target_transform != "coordinate" or pos_target_normalization != "fixed"
        ):
            size_vec = x_np[0, int(slot_idx), size_start:size_end].astype(float)
            canvas_vec = canvas_sizes_all[poster_idx] if canvas_sizes_all is not None else None
            display_pred = convert_pos_prediction_for_display(
                pred_vec,
                size_vec,
                None,
                pos_target_transform,
                pos_target_normalization,
                canvas_vec,
            )

        result = {
            "pred": pred_vec,
            "pred_display": display_pred,
            "gt": gt_vec,
            "pool_attn": pool_attn[int(slot_idx)].detach().cpu().numpy().astype(float),
        }
        if capture_attention:
            if not attn_store:
                raise RuntimeError("No attribute attention weights captured")
            n_head = attr_stage.attr_transformer.net.layers[0].self_attn.num_heads
            rollout = compute_rollout(attn_store, n_head=n_head, seq_len=len(attr_names))
            result["rollout"] = rollout[int(slot_idx)]
        return result

    edge_rows = []
    target_rows = []
    json_records = []

    for poster_idx_raw, slot_idx_raw in chosen:
        poster_idx = int(poster_idx_raw)
        slot_idx = int(slot_idx_raw)
        base = run_prediction(poster_idx, slot_idx, capture_attention=True)
        base_pred = base["pred_display"]
        rollout_row = base["rollout"][target_attr_idx].copy()
        pool_scores = base["pool_attn"].copy()

        per_attr_rows = []
        for attr_name in attr_candidates:
            attr_idx = attr_index[attr_name]
            ablated = run_prediction(poster_idx, slot_idx, extra_mask_attr=attr_name, capture_attention=False)
            delta = np.abs(ablated["pred_display"] - base_pred)
            effect = float(delta.mean())
            row = {
                "poster_idx": poster_idx,
                "poster_id": poster_ids[poster_idx] if poster_idx < len(poster_ids) else "",
                "slot_idx": slot_idx,
                "mask_attr": args.mask_attr,
                "source_attr": attr_name,
                "attr_index": attr_idx,
                "attention_rollout": float(rollout_row[attr_idx]),
                "pool_attention": float(pool_scores[attr_idx]),
                "ablation_effect": effect,
                "ablation_abs_delta_0": float(delta[0]) if len(delta) > 0 else np.nan,
                "ablation_abs_delta_1": float(delta[1]) if len(delta) > 1 else np.nan,
                "gt_0": float(base["gt"][0]) if len(base["gt"]) > 0 else np.nan,
                "gt_1": float(base["gt"][1]) if len(base["gt"]) > 1 else np.nan,
                "base_pred_0": float(base_pred[0]) if len(base_pred) > 0 else np.nan,
                "base_pred_1": float(base_pred[1]) if len(base_pred) > 1 else np.nan,
            }
            edge_rows.append(row)
            per_attr_rows.append(row)

        attn_values = [row["attention_rollout"] for row in per_attr_rows]
        pool_values = [row["pool_attention"] for row in per_attr_rows]
        effect_values = [row["ablation_effect"] for row in per_attr_rows]
        top_attn = max(per_attr_rows, key=lambda row: row["attention_rollout"])
        top_pool = max(per_attr_rows, key=lambda row: row["pool_attention"])
        top_ablation = max(per_attr_rows, key=lambda row: row["ablation_effect"])
        target_summary = {
            "poster_idx": poster_idx,
            "poster_id": poster_ids[poster_idx] if poster_idx < len(poster_ids) else "",
            "slot_idx": slot_idx,
            "mask_attr": args.mask_attr,
            "top_attention_attr": top_attn["source_attr"],
            "top_pool_attr": top_pool["source_attr"],
            "top_ablation_attr": top_ablation["source_attr"],
            "top_attention_score": top_attn["attention_rollout"],
            "top_pool_score": top_pool["pool_attention"],
            "top_ablation_effect": top_ablation["ablation_effect"],
            "attention_ablation_pearson": pearson(attn_values, effect_values),
            "attention_ablation_spearman": spearman(attn_values, effect_values),
            "pool_ablation_pearson": pearson(pool_values, effect_values),
            "pool_ablation_spearman": spearman(pool_values, effect_values),
            "top_attention_equals_top_ablation": int(top_attn["source_attr"] == top_ablation["source_attr"]),
            "top_pool_equals_top_ablation": int(top_pool["source_attr"] == top_ablation["source_attr"]),
        }
        target_rows.append(target_summary)
        top_by_ablation = sorted(per_attr_rows, key=lambda row: -row["ablation_effect"])[: args.top_k]
        top_by_attention = sorted(per_attr_rows, key=lambda row: -row["attention_rollout"])[: args.top_k]
        json_records.append(
            {
                "poster_idx": poster_idx,
                "poster_id": target_summary["poster_id"],
                "slot": slot_idx,
                "mask_attr": args.mask_attr,
                "attr_names": attr_names,
                "gt": base["gt"].tolist(),
                "pred": base_pred.tolist(),
                "top_ablation": [
                    [row["source_attr"], row["ablation_effect"]] for row in top_by_ablation
                ],
                "top_attention": [
                    [row["source_attr"], row["attention_rollout"]] for row in top_by_attention
                ],
                "target_summary": target_summary,
            }
        )

    edges = pd.DataFrame(edge_rows)
    targets = pd.DataFrame(target_rows)
    prefix_name = f"attribute_influence_{args.mask_attr}_{args.split}_random{count}_seed{args.seed}"
    edges_path = out_dir / f"{prefix_name}_edges.csv"
    targets_path = out_dir / f"{prefix_name}_targets.csv"
    summary_path = out_dir / f"{prefix_name}_summary.csv"
    json_path = out_dir / f"{prefix_name}.jsonl"

    edges.to_csv(edges_path, index=False)
    targets.to_csv(targets_path, index=False)
    with json_path.open("w", encoding="utf-8") as handle:
        for record in json_records:
            handle.write(json.dumps(record) + "\n")

    summary_rows = [
        ("n_targets", float(len(targets))),
        ("n_attribute_edges", float(len(edges))),
        ("mean_ablation_effect", float(edges["ablation_effect"].mean())),
        ("median_ablation_effect", float(edges["ablation_effect"].median())),
        ("mean_attention_ablation_pearson", float(targets["attention_ablation_pearson"].mean())),
        ("mean_attention_ablation_spearman", float(targets["attention_ablation_spearman"].mean())),
        ("top_attention_equals_top_ablation_rate", float(targets["top_attention_equals_top_ablation"].mean())),
        ("top_pool_equals_top_ablation_rate", float(targets["top_pool_equals_top_ablation"].mean())),
    ]
    for attr_name, group in edges.groupby("source_attr"):
        summary_rows.append((f"{attr_name}_mean_attention", float(group["attention_rollout"].mean())))
        summary_rows.append((f"{attr_name}_mean_pool_attention", float(group["pool_attention"].mean())))
        summary_rows.append((f"{attr_name}_mean_ablation_effect", float(group["ablation_effect"].mean())))
    pd.DataFrame(summary_rows, columns=["metric", "value"]).to_csv(summary_path, index=False)

    print(f"Wrote edges to {edges_path}")
    print(f"Wrote targets to {targets_path}")
    print(f"Wrote summary to {summary_path}")
    print(f"Wrote jsonl to {json_path}")


if __name__ == "__main__":
    main()

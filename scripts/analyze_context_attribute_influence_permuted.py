#!/usr/bin/env python3
"""Robustness check for cross-element attribute ablation.

This is a variant of ``analyze_context_attribute_influence_maskedattr.py``.
Instead of replacing a source attribute with the model's learned mask token
(an input the model never sees for a *visible* context element during
training), it replaces the source attribute with the real value copied from
a different, randomly chosen valid element elsewhere in the split.

This answers the open robustness question noted in
``evaluations/context_attribute_influence_random50_summary.md``: are the
functional-influence rankings an artifact of feeding the model an
out-of-distribution mask token, or do they survive when the intervention
uses an in-distribution substitute value instead?

Attention-side numbers are unaffected by the replacement strategy (they come
from the unperturbed base forward pass), so this script only recomputes the
ablation effect and writes it alongside the same edge/target keys as the
mask-token script for direct comparison.
"""

import argparse
import json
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
from scripts.analyze_attribute_influence_maskedattr import (  # noqa: E402
    compute_aspect_ratio,
    compute_rollout,
    convert_pos_prediction_for_display,
    load_canvas_sizes,
    load_poster_ids,
    make_models,
    parse_context_mask_attrs,
    pearson,
    spearman,
)


def register_attention_capture(transformer_encoder, store, state):
    """Capture per-layer attention only while ``state['enabled']`` is true."""
    for layer in transformer_encoder.layers:
        mha = layer.self_attn
        original_forward = mha.forward

        def make_forward(orig):
            def wrapped_forward(query, key, value, *args, **kwargs):
                if not state["enabled"]:
                    return orig(query, key, value, *args, **kwargs)
                kwargs["need_weights"] = True
                kwargs["average_attn_weights"] = False
                out = orig(query, key, value, *args, **kwargs)
                if isinstance(out, tuple) and len(out) >= 2:
                    store.append(out[1].detach().cpu())
                return out

            return wrapped_forward

        mha.forward = make_forward(original_forward)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-ckpt", required=True)
    parser.add_argument("--split", default="test_textae_tighttext")
    parser.add_argument("--base-dir", default="data/crello")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mask-attr", choices=["size", "pos"], required=True)
    parser.add_argument("--random-targets", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument(
        "--replacement-seed",
        type=int,
        default=20260917,
        help="RNG seed for drawing the in-distribution replacement element "
        "used for each source-attribute intervention.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--context-mask-attrs", default="auto")
    parser.add_argument("--ablation-batch-size", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args()


def finite_mean(series):
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else np.nan


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.model_ckpt, map_location="cpu")
    ckpt_args = ckpt.get("args") or {}
    ckpt_task = ckpt.get("task") or {}
    tokenizer_order = ckpt.get(
        "tokenizer_order",
        ["image", "text", "pos", "size", "angle", "opacity", "font"],
    )
    if args.mask_attr not in tokenizer_order:
        raise ValueError(f"{args.mask_attr!r} is not in tokenizer_order={tokenizer_order}")

    partial_size = (
        args.mask_attr == "size"
        and (ckpt_args.get("mask_size_dim") or ckpt_task.get("size_mask_dim") or "both") != "both"
    )
    partial_pos = (
        args.mask_attr == "pos"
        and (ckpt_args.get("mask_pos_dim") or ckpt_task.get("pos_mask_dim") or "both") != "both"
    )
    if partial_size or partial_pos:
        raise ValueError(
            "This cross-element analysis currently expects both dimensions of the target "
            "attribute to be masked; the checkpoint uses a partial mask."
        )

    prefix = Path(args.base_dir) / f"poster_input_{args.split}"
    x_all = np.load(f"{prefix}_X.npy", mmap_mode="r")
    mask_all = np.load(f"{prefix}_mask.npy", mmap_mode="r")
    font_all = np.load(f"{prefix}_font_idx.npy", mmap_mode="r")
    type_all = np.load(f"{prefix}_type_idx.npy", mmap_mode="r")
    with open(f"{prefix}_schema.json", encoding="utf-8") as handle:
        schema = json.load(handle)
    fields = {field["name"]: field for field in schema["fields"]}
    poster_ids = load_poster_ids(f"{prefix}_index.csv")

    attr_stage, elem_stage, _loaded_args, _loaded_task = make_models(
        ckpt,
        schema,
        fields,
        tokenizer_order,
        font_all,
        type_all,
        x_all.shape[1],
    )
    attr_stage.load_state_dict(ckpt["attr_stage"])
    elem_stage.load_state_dict(ckpt["elem_stage"])
    decoder = make_decoder(256, fields[args.mask_attr]["dim"])
    load_decoder_state(decoder, ckpt["decoders"][args.mask_attr])
    size_output_config = size_output_config_from_checkpoint(ckpt)

    attr_stage.to(device).eval()
    elem_stage.to(device).eval()
    decoder.to(device).eval()

    context_mask_attrs = parse_context_mask_attrs(
        args.context_mask_attrs,
        ckpt_args,
        args.mask_attr,
        tokenizer_order,
    )
    use_aspect_ratio = bool(ckpt_args.get("use_aspect_ratio") or "aspect" in tokenizer_order)
    aspect_ratio_transform = (
        ckpt_args.get("aspect_ratio_transform")
        or ckpt_task.get("aspect_ratio_transform")
        or "log"
    )
    pos_target_transform = (
        ckpt_args.get("pos_target_transform")
        or ckpt_task.get("pos_target_transform")
        or "coordinate"
    )
    pos_target_normalization = (
        ckpt_args.get("pos_target_normalization")
        or ckpt_task.get("pos_target_normalization")
        or "fixed"
    )
    canvas_sizes_all = None
    if args.mask_attr == "pos" and (
        pos_target_transform != "coordinate" or pos_target_normalization != "fixed"
    ):
        coord_scale = float(
            ckpt_args.get("coord_scale") or ckpt_task.get("coord_scale") or 1000.0
        )
        canvas_sizes_all = load_canvas_sizes(
            args.base_dir,
            args.split,
            x_all.shape[0],
            coord_scale=coord_scale,
        )

    eligible = np.argwhere((np.asarray(mask_all) == 1) & (np.asarray(font_all) != 0))
    if eligible.size == 0:
        raise ValueError("No eligible text target slots found")
    rng = np.random.default_rng(int(args.seed))
    sample_count = min(int(args.random_targets), int(len(eligible)))
    chosen = eligible[rng.choice(len(eligible), size=sample_count, replace=False)]
    chosen = sorted((int(poster_idx), int(slot_idx)) for poster_idx, slot_idx in chosen)

    # Global pool of valid elements (any type) used to draw in-distribution
    # replacement values for source-attribute interventions.
    eligible_global = np.argwhere(np.asarray(mask_all) == 1)
    repl_rng = np.random.default_rng(int(args.replacement_seed))

    def draw_replacement(exclude_poster_idx, exclude_slot_idx):
        while True:
            draw_idx = repl_rng.integers(0, len(eligible_global))
            repl_poster_idx, repl_slot_idx = eligible_global[draw_idx]
            repl_poster_idx = int(repl_poster_idx)
            repl_slot_idx = int(repl_slot_idx)
            if repl_poster_idx == exclude_poster_idx and repl_slot_idx == exclude_slot_idx:
                continue
            return repl_poster_idx, repl_slot_idx

    attr_names = list(attr_stage.tokenizer.attr_names)
    attr_index = {name: idx for idx, name in enumerate(attr_names)}
    slots = int(x_all.shape[1])
    target_start, target_end = fields[args.mask_attr]["offset"]
    size_start, size_end = fields["size"]["offset"]

    attr_attn_store = []
    elem_attn_store = []
    capture_state = {"enabled": False}
    register_attention_capture(attr_stage.attr_transformer.net, attr_attn_store, capture_state)
    register_attention_capture(elem_stage.transformer, elem_attn_store, capture_state)

    def inputs_for_poster(poster_idx, batch_size):
        x_np = np.array(x_all[poster_idx : poster_idx + 1])
        mask_np = np.array(mask_all[poster_idx : poster_idx + 1])
        font_np = np.array(font_all[poster_idx : poster_idx + 1])
        type_np = np.array(type_all[poster_idx : poster_idx + 1])
        x = torch.from_numpy(np.repeat(x_np, batch_size, axis=0)).float().to(device)
        valid_mask = torch.from_numpy(np.repeat(mask_np, batch_size, axis=0)).to(device) == 1
        font = torch.from_numpy(np.repeat(font_np, batch_size, axis=0)).long().to(device)
        typ = torch.from_numpy(np.repeat(type_np, batch_size, axis=0)).long().to(device)
        return x_np, mask_np, font_np, type_np, x, valid_mask, font, typ

    def apply_replacements(x, font, interventions):
        """Overwrite each row's source-attribute slice with a replacement
        value copied from a different valid element elsewhere in the split.
        Unlike the mask-token script, this edits the real input tensor
        instead of flagging a tokenizer-level mask, so the tokenizer sees an
        in-distribution substitute value rather than a learned mask token.
        """
        for row_idx, intervention in enumerate(interventions):
            if intervention is None:
                continue
            source_slot, source_attr, repl_poster_idx, repl_slot_idx = intervention
            if source_attr == "font":
                font[row_idx, source_slot] = int(font_all[repl_poster_idx, repl_slot_idx])
                continue
            start, end = fields[source_attr]["offset"]
            replacement = np.array(
                x_all[repl_poster_idx, repl_slot_idx, start:end], dtype=np.float32
            )
            x[row_idx, source_slot, start:end] = torch.from_numpy(replacement).to(device)

    def forward_batch(poster_idx, target_slot, interventions, capture=False):
        """Run base or source-attribute interventions for one poster.

        ``interventions`` is a list containing ``None`` for the base case or
        ``(source_slot, source_attr, repl_poster_idx, repl_slot_idx)``
        tuples. The replacement overwrites only the source element's own
        attribute slice; the target attribute mask is unaffected and still
        confined to the prediction target.
        """
        batch_size = len(interventions)
        (
            x_np,
            mask_np,
            font_np,
            type_np,
            x,
            valid_mask,
            font,
            typ,
        ) = inputs_for_poster(poster_idx, batch_size)

        apply_replacements(x, font, interventions)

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

        sampled = torch.zeros((batch_size, slots), dtype=torch.bool, device=device)
        sampled[:, target_slot] = True
        target_attr_mask = torch.zeros(
            (batch_size, slots, len(tokenizer_order)), dtype=torch.bool, device=device
        )
        masked_attr_id = torch.zeros((batch_size, slots), dtype=torch.long, device=device)
        for attr_name in context_mask_attrs:
            tok_idx = tokenizer_order.index(attr_name)
            target_attr_mask[:, :, tok_idx] = sampled
            masked_attr_id[sampled] = tok_idx + 1

        tokenizer_attr_mask = target_attr_mask

        input_mask = valid_mask.clone()
        input_mask[sampled] = False
        aspect = compute_aspect_ratio(size, aspect_ratio_transform) if use_aspect_ratio else None

        attr_attn_store.clear()
        elem_attn_store.clear()
        capture_state["enabled"] = bool(capture)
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
                slot_attr_mask=tokenizer_attr_mask,
            )
            flat_tokens = tokens.view(
                batch_size * slots,
                tokens.size(2),
                tokens.size(3),
            )
            tokens_out = attr_stage.attr_transformer(flat_tokens)
            pool_logits = (
                torch.einsum("bnd,d->bn", tokens_out, attr_stage.pooler.query)
                * attr_stage.pooler.scale
            )
            pool_attn = torch.softmax(pool_logits, dim=-1)
            pooled = (tokens_out * pool_attn.unsqueeze(-1)).sum(dim=1)
            elem_emb = attr_stage.elem_proj(pooled).view(batch_size, slots, attr_stage.D_elem)
            ctx = elem_stage(
                elem_emb,
                role_idx=typ,
                mask=input_mask,
                masked_attr_id=masked_attr_id,
                masked_attr_mask=target_attr_mask,
            )
            pred = decoder(ctx)
            if args.mask_attr == "size":
                pred = apply_size_output_activation(pred, size_output_config)
        capture_state["enabled"] = False

        pred_np = pred[:, target_slot].detach().cpu().numpy().astype(float)
        display_pred = pred_np.copy()
        if args.mask_attr == "pos" and (
            pos_target_transform != "coordinate" or pos_target_normalization != "fixed"
        ):
            size_vec = x_np[0, target_slot, size_start:size_end].astype(float)
            canvas_vec = (
                canvas_sizes_all[poster_idx]
                if canvas_sizes_all is not None
                else None
            )
            display_pred = np.stack(
                [
                    convert_pos_prediction_for_display(
                        row,
                        size_vec,
                        None,
                        pos_target_transform,
                        pos_target_normalization,
                        canvas_vec,
                    )
                    for row in pred_np
                ],
                axis=0,
            )

        result = {
            "pred": pred_np,
            "pred_display": display_pred,
            "gt": x_np[0, target_slot, target_start:target_end].astype(float),
            "mask_np": mask_np,
            "font_np": font_np,
            "type_np": type_np,
        }
        if capture:
            if not attr_attn_store or not elem_attn_store:
                raise RuntimeError("Attention hooks did not capture both transformer stages")
            attr_heads = attr_stage.attr_transformer.net.layers[0].self_attn.num_heads
            elem_heads = elem_stage.transformer.layers[0].self_attn.num_heads
            attr_rollout = compute_rollout(
                attr_attn_store,
                n_head=attr_heads,
                seq_len=len(attr_names),
            )
            elem_rollout = compute_rollout(
                elem_attn_store,
                n_head=elem_heads,
                seq_len=slots,
            )
            pool_np = pool_attn.detach().cpu().numpy().reshape(batch_size, slots, len(attr_names))
            attr_rollout = attr_rollout.reshape(
                batch_size,
                slots,
                len(attr_names),
                len(attr_names),
            )
            propagated_attr = np.einsum("bsq,bsqk->bsk", pool_np, attr_rollout)
            result.update(
                {
                    "pool_attention": pool_np[0],
                    "propagated_attribute_attention": propagated_attr[0],
                    "element_rollout": elem_rollout[0],
                }
            )
        return result

    edge_rows = []
    target_rows = []
    jsonl_records = []

    for target_rank, (poster_idx, target_slot) in enumerate(chosen, start=1):
        base = forward_batch(poster_idx, target_slot, [None], capture=True)
        base_pred = base["pred_display"][0]
        gt = base["gt"]
        base_abs_error = np.abs(base_pred - gt)
        valid_sources = [
            int(slot_idx)
            for slot_idx in np.flatnonzero(base["mask_np"][0] == 1)
            if int(slot_idx) != target_slot
        ]
        interventions = []
        for source_slot in valid_sources:
            for source_attr in attr_names:
                repl_poster_idx, repl_slot_idx = draw_replacement(poster_idx, source_slot)
                interventions.append(
                    (source_slot, source_attr, repl_poster_idx, repl_slot_idx)
                )
        if not interventions:
            continue

        ablated_predictions = []
        batch_limit = max(1, int(args.ablation_batch_size))
        for start in range(0, len(interventions), batch_limit):
            chunk = interventions[start : start + batch_limit]
            chunk_result = forward_batch(
                poster_idx,
                target_slot,
                chunk,
                capture=False,
            )
            ablated_predictions.extend(chunk_result["pred_display"])

        poster_id = poster_ids[poster_idx] if poster_idx < len(poster_ids) else ""
        element_row = base["element_rollout"][target_slot]
        rows_for_target = []
        for intervention, ablated_pred in zip(interventions, ablated_predictions):
            source_slot, source_attr, repl_poster_idx, repl_slot_idx = intervention
            source_attr_idx = attr_index[source_attr]
            delta = np.asarray(ablated_pred, dtype=float) - base_pred
            abs_delta = np.abs(delta)
            ablated_abs_error = np.abs(np.asarray(ablated_pred, dtype=float) - gt)
            element_attention = float(element_row[source_slot])
            pool_attention = float(base["pool_attention"][source_slot, source_attr_idx])
            propagated_attention = float(
                base["propagated_attribute_attention"][source_slot, source_attr_idx]
            )
            factorized_pool = element_attention * pool_attention
            factorized_propagated = element_attention * propagated_attention
            row = {
                "target_rank": target_rank,
                "poster_idx": poster_idx,
                "poster_id": poster_id,
                "target_slot": target_slot,
                "source_slot": source_slot,
                "source_attr": source_attr,
                "source_attr_index": source_attr_idx,
                "mask_attr": args.mask_attr,
                "replacement_mode": "global_permute",
                "replacement_poster_idx": repl_poster_idx,
                "replacement_slot_idx": repl_slot_idx,
                "source_is_text": bool(base["font_np"][0, source_slot] != 0),
                "source_font": int(base["font_np"][0, source_slot]),
                "source_type": int(base["type_np"][0, source_slot]),
                "target_font": int(base["font_np"][0, target_slot]),
                "target_type": int(base["type_np"][0, target_slot]),
                "n_valid_elements": int((base["mask_np"][0] == 1).sum()),
                "n_text_elements": int(
                    ((base["mask_np"][0] == 1) & (base["font_np"][0] != 0)).sum()
                ),
                "element_attention_rollout": element_attention,
                "source_attr_pool_attention": pool_attention,
                "source_attr_propagated_attention": propagated_attention,
                "factorized_pool_attention_proxy": factorized_pool,
                "factorized_attention_proxy": factorized_propagated,
                "ablation_effect": float(abs_delta.mean()),
                "ablation_effect_l2": float(np.linalg.norm(delta)),
                "ablation_delta_0": float(delta[0]) if len(delta) > 0 else np.nan,
                "ablation_delta_1": float(delta[1]) if len(delta) > 1 else np.nan,
                "ablation_abs_delta_0": float(abs_delta[0]) if len(abs_delta) > 0 else np.nan,
                "ablation_abs_delta_1": float(abs_delta[1]) if len(abs_delta) > 1 else np.nan,
                "gt_0": float(gt[0]) if len(gt) > 0 else np.nan,
                "gt_1": float(gt[1]) if len(gt) > 1 else np.nan,
                "base_pred_0": float(base_pred[0]) if len(base_pred) > 0 else np.nan,
                "base_pred_1": float(base_pred[1]) if len(base_pred) > 1 else np.nan,
                "ablated_pred_0": float(ablated_pred[0]) if len(ablated_pred) > 0 else np.nan,
                "ablated_pred_1": float(ablated_pred[1]) if len(ablated_pred) > 1 else np.nan,
                "base_abs_error": float(base_abs_error.mean()),
                "ablated_abs_error": float(ablated_abs_error.mean()),
                "error_change": float(ablated_abs_error.mean() - base_abs_error.mean()),
            }
            edge_rows.append(row)
            rows_for_target.append(row)

        proxy_values = [row["factorized_attention_proxy"] for row in rows_for_target]
        effect_values = [row["ablation_effect"] for row in rows_for_target]
        top_attention = max(rows_for_target, key=lambda row: row["factorized_attention_proxy"])
        top_ablation = max(rows_for_target, key=lambda row: row["ablation_effect"])
        attention_order = sorted(
            rows_for_target,
            key=lambda row: -row["factorized_attention_proxy"],
        )
        ablation_edge = (top_ablation["source_slot"], top_ablation["source_attr"])
        top_k_attention_edges = {
            (row["source_slot"], row["source_attr"])
            for row in attention_order[: int(args.top_k)]
        }
        target_summary = {
            "target_rank": target_rank,
            "poster_idx": poster_idx,
            "poster_id": poster_id,
            "target_slot": target_slot,
            "mask_attr": args.mask_attr,
            "n_candidate_edges": len(rows_for_target),
            "top_attention_source_slot": top_attention["source_slot"],
            "top_attention_source_attr": top_attention["source_attr"],
            "top_attention_proxy": top_attention["factorized_attention_proxy"],
            "top_ablation_source_slot": top_ablation["source_slot"],
            "top_ablation_source_attr": top_ablation["source_attr"],
            "top_ablation_effect": top_ablation["ablation_effect"],
            "attention_ablation_pearson": pearson(proxy_values, effect_values),
            "attention_ablation_spearman": spearman(proxy_values, effect_values),
            "top_attention_equals_top_ablation": int(
                top_attention["source_slot"] == top_ablation["source_slot"]
                and top_attention["source_attr"] == top_ablation["source_attr"]
            ),
            "top_ablation_in_attention_top_k": int(ablation_edge in top_k_attention_edges),
        }
        target_rows.append(target_summary)

        top_by_ablation = sorted(
            rows_for_target,
            key=lambda row: -row["ablation_effect"],
        )[: int(args.top_k)]
        jsonl_records.append(
            {
                "poster_idx": poster_idx,
                "poster_id": poster_id,
                "slot": target_slot,
                "mask_attr": args.mask_attr,
                "gt": gt.tolist(),
                "pred": base_pred.tolist(),
                "top_ablation": [
                    {
                        "source_slot": row["source_slot"],
                        "source_attr": row["source_attr"],
                        "effect": row["ablation_effect"],
                        "attention_proxy": row["factorized_attention_proxy"],
                    }
                    for row in top_by_ablation
                ],
                "top_attention_proxy": [
                    {
                        "source_slot": row["source_slot"],
                        "source_attr": row["source_attr"],
                        "attention_proxy": row["factorized_attention_proxy"],
                        "effect": row["ablation_effect"],
                    }
                    for row in attention_order[: int(args.top_k)]
                ],
                "target_summary": target_summary,
            }
        )
        print(
            f"[{target_rank}/{sample_count}] poster={poster_idx} slot={target_slot} "
            f"sources={len(valid_sources)} edges={len(rows_for_target)}"
        )

    edges = pd.DataFrame(edge_rows)
    targets = pd.DataFrame(target_rows)
    prefix_name = (
        f"context_attribute_influence_permuted_{args.mask_attr}_{args.split}_"
        f"random{sample_count}_seed{args.seed}_replseed{args.replacement_seed}"
    )
    edges_path = out_dir / f"{prefix_name}_edges.csv"
    targets_path = out_dir / f"{prefix_name}_targets.csv"
    summary_path = out_dir / f"{prefix_name}_summary.csv"
    jsonl_path = out_dir / f"{prefix_name}.jsonl"

    edges.to_csv(edges_path, index=False)
    targets.to_csv(targets_path, index=False)
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for record in jsonl_records:
            handle.write(json.dumps(record) + "\n")

    summary_rows = [
        ("n_requested_targets", float(sample_count)),
        ("n_analyzed_targets", float(len(targets))),
        ("n_context_attribute_edges", float(len(edges))),
        ("mean_ablation_effect", float(edges["ablation_effect"].mean())),
        ("median_ablation_effect", float(edges["ablation_effect"].median())),
        (
            "mean_attention_ablation_pearson",
            finite_mean(targets["attention_ablation_pearson"]),
        ),
        (
            "mean_attention_ablation_spearman",
            finite_mean(targets["attention_ablation_spearman"]),
        ),
        (
            "top_attention_equals_top_ablation_rate",
            float(targets["top_attention_equals_top_ablation"].mean()),
        ),
        (
            f"top_ablation_in_attention_top_{int(args.top_k)}_rate",
            float(targets["top_ablation_in_attention_top_k"].mean()),
        ),
    ]
    for attr_name, group in edges.groupby("source_attr", sort=False):
        summary_rows.extend(
            [
                (
                    f"{attr_name}_mean_factorized_attention_proxy",
                    float(group["factorized_attention_proxy"].mean()),
                ),
                (
                    f"{attr_name}_mean_ablation_effect",
                    float(group["ablation_effect"].mean()),
                ),
                (
                    f"{attr_name}_median_ablation_effect",
                    float(group["ablation_effect"].median()),
                ),
            ]
        )
    for source_kind, group in edges.groupby("source_is_text"):
        label = "text_source" if bool(source_kind) else "nontext_source"
        summary_rows.append(
            (f"{label}_mean_ablation_effect", float(group["ablation_effect"].mean()))
        )
    pd.DataFrame(summary_rows, columns=["metric", "value"]).to_csv(
        summary_path,
        index=False,
    )

    print(f"Wrote edges to {edges_path}")
    print(f"Wrote targets to {targets_path}")
    print(f"Wrote summary to {summary_path}")
    print(f"Wrote jsonl to {jsonl_path}")


if __name__ == "__main__":
    main()

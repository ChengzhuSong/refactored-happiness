#!/usr/bin/env python3
"""Per-element influence on all text predictions in a poster.

Every valid element is assigned a group: text, background (non-text element
covering >90% of the canvas), picture (non-background image) or shape
(non-background vector shape). For each text target and each other element
(the source), the source is
  swap   - replaced by a random element of the same group from another poster
           (all features, font and type copied; averaged over --donors draws)
  remove - removed from the poster
and the change in the target's predicted size or position is recorded.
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
    convert_pos_prediction_for_display,
    load_canvas_sizes,
    load_poster_ids,
    make_models,
    parse_context_mask_attrs,
)

BG_COVERAGE = 0.9
GROUPS = ["text", "background", "picture", "shape"]


def element_groups(x_all, mask_all, font_all, type_all, canvas_all, fields):
    size_s, size_e = fields["size"]["offset"]
    size_wh = np.asarray(x_all[:, :, size_s:size_e])
    canvas = np.maximum(canvas_all[:, None, :], 1e-9)
    coverage = (
        np.clip(size_wh[..., 0], 0, None) * np.clip(size_wh[..., 1], 0, None)
    ) / (canvas[..., 0] * canvas[..., 1])
    valid = mask_all == 1
    is_text = valid & (font_all != 0)
    is_bg = valid & ~is_text & (coverage > BG_COVERAGE)
    is_picture = valid & ~is_text & ~is_bg & np.isin(type_all, [2, 4])
    group = np.full(mask_all.shape, -1, dtype=np.int64)
    group[valid & ~is_text & ~is_bg & ~is_picture] = GROUPS.index("shape")
    group[is_picture] = GROUPS.index("picture")
    group[is_bg] = GROUPS.index("background")
    group[is_text] = GROUPS.index("text")
    return group, coverage


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-ckpt", required=True)
    p.add_argument("--mask-attr", choices=["size", "pos"], required=True)
    p.add_argument("--split", default="test_textae_tighttext")
    p.add_argument("--base-dir", default="data/crello")
    p.add_argument("--n-posters", type=int, default=200, help="0 = all posters with text")
    p.add_argument("--donors", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261014)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", default="evaluations/element_group_influence")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    base_dir = Path(args.base_dir)
    prefix = base_dir / f"poster_input_{args.split}"
    x_all = np.load(f"{prefix}_X.npy", mmap_mode="r")
    mask_all = np.asarray(np.load(f"{prefix}_mask.npy"))
    font_all = np.asarray(np.load(f"{prefix}_font_idx.npy"))
    type_all = np.asarray(np.load(f"{prefix}_type_idx.npy"))
    with open(f"{prefix}_schema.json", encoding="utf-8") as handle:
        schema = json.load(handle)
    fields = {f["name"]: f for f in schema["fields"]}
    poster_ids = load_poster_ids(f"{prefix}_index.csv")
    canvas_all = load_canvas_sizes(str(base_dir), args.split, x_all.shape[0], coord_scale=1000.0)

    ckpt = torch.load(args.model_ckpt, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args") or {}
    ckpt_task = ckpt.get("task") or {}
    tokenizer_order = ckpt.get(
        "tokenizer_order", ["image", "text", "pos", "size", "angle", "opacity", "font"]
    )
    attr_stage, elem_stage, _, _ = make_models(
        ckpt, schema, fields, tokenizer_order, font_all, type_all, x_all.shape[1]
    )
    attr_stage.load_state_dict(ckpt["attr_stage"])
    elem_stage.load_state_dict(ckpt["elem_stage"])
    decoder = make_decoder(256, fields[args.mask_attr]["dim"])
    load_decoder_state(decoder, ckpt["decoders"][args.mask_attr])
    size_cfg = size_output_config_from_checkpoint(ckpt)
    for module in (attr_stage, elem_stage, decoder):
        module.to(device).eval()
    context_mask_attrs = parse_context_mask_attrs("auto", ckpt_args, args.mask_attr, tokenizer_order)
    use_aspect = bool(ckpt_args.get("use_aspect_ratio") or "aspect" in tokenizer_order)
    aspect_tf = ckpt_args.get("aspect_ratio_transform") or ckpt_task.get("aspect_ratio_transform") or "log"
    pos_tf = ckpt_args.get("pos_target_transform") or ckpt_task.get("pos_target_transform") or "coordinate"
    pos_norm = (
        ckpt_args.get("pos_target_normalization")
        or ckpt_task.get("pos_target_normalization")
        or "fixed"
    )
    size_s, size_e = fields["size"]["offset"]
    tgt_s, tgt_e = fields[args.mask_attr]["offset"]
    slots = x_all.shape[1]

    group, coverage = element_groups(x_all, mask_all, font_all, type_all, canvas_all, fields)
    pools = {g: np.argwhere(group == g) for g in range(len(GROUPS))}
    has_text = np.flatnonzero((group == 0).any(axis=1))
    rng = np.random.default_rng(args.seed)
    if args.n_posters and args.n_posters < len(has_text):
        chosen = sorted(rng.choice(has_text, size=args.n_posters, replace=False).tolist())
    else:
        chosen = has_text.tolist()
    print(f"posters: {len(chosen)} on {device}")

    def predict(poster_idx, target_slot, variants):
        """variants: list of (remove_slot or None, {slot: (donor_poster, donor_slot)})."""
        b = len(variants)
        x_np = np.repeat(np.array(x_all[poster_idx : poster_idx + 1]), b, 0)
        font_np = np.repeat(font_all[poster_idx : poster_idx + 1], b, 0)
        type_np = np.repeat(type_all[poster_idx : poster_idx + 1], b, 0)
        vm_np = np.repeat(mask_all[poster_idx : poster_idx + 1], b, 0) == 1
        for row, (remove_slot, swaps) in enumerate(variants):
            if remove_slot is not None:
                vm_np[row, remove_slot] = False
            for slot, (dp, ds) in swaps.items():
                x_np[row, slot] = x_all[dp, ds]
                font_np[row, slot] = font_all[dp, ds]
                type_np[row, slot] = type_all[dp, ds]
        x = torch.from_numpy(x_np).float().to(device)
        font = torch.from_numpy(font_np).long().to(device)
        typ = torch.from_numpy(type_np).long().to(device)
        vm = torch.from_numpy(vm_np).to(device)

        def field(name):
            start, end = fields[name]["offset"]
            return x[:, :, start:end]

        sampled = torch.zeros((b, slots), dtype=torch.bool, device=device)
        sampled[:, target_slot] = True
        attr_mask = torch.zeros((b, slots, len(tokenizer_order)), dtype=torch.bool, device=device)
        masked_id = torch.zeros((b, slots), dtype=torch.long, device=device)
        for attr in context_mask_attrs:
            k = tokenizer_order.index(attr)
            attr_mask[:, :, k] = sampled
            masked_id[sampled] = k + 1
        input_mask = vm.clone()
        input_mask[sampled] = False
        size_t = field("size")
        with torch.no_grad():
            elem = attr_stage(
                field("image"),
                field("text"),
                field("pos"),
                size_t,
                field("angle"),
                field("opacity"),
                font,
                text_render=field("text_render") if "text_render" in fields else None,
                aspect=compute_aspect_ratio(size_t, aspect_tf) if use_aspect else None,
                slot_attr_mask=attr_mask,
            )
            ctx = elem_stage(
                elem, role_idx=typ, mask=input_mask, masked_attr_id=masked_id, masked_attr_mask=attr_mask
            )
            pred = decoder(ctx)
            if args.mask_attr == "size":
                pred = apply_size_output_activation(pred, size_cfg)
        out = pred[:, target_slot].cpu().numpy().astype(float)
        if args.mask_attr == "pos" and (pos_tf != "coordinate" or pos_norm != "fixed"):
            size_vec = np.asarray(x_all[poster_idx, target_slot, size_s:size_e], dtype=float)
            out = np.stack(
                [
                    convert_pos_prediction_for_display(
                        o, size_vec, None, pos_tf, pos_norm, canvas_all[poster_idx]
                    )
                    for o in out
                ]
            )
        return out

    def draw_donor(g, poster_idx):
        pool = pools[g]
        while True:
            dp, ds = (int(v) for v in pool[rng.integers(len(pool))])
            if dp != poster_idx:
                return dp, ds

    rows = []
    for count, poster_idx in enumerate(chosen, start=1):
        valid_slots = np.flatnonzero(group[poster_idx] >= 0)
        targets = [int(s) for s in valid_slots if group[poster_idx, s] == 0]
        for target in targets:
            sources = [int(s) for s in valid_slots if s != target]
            variants = [(None, {})]
            meta = []
            for source in sources:
                g = int(group[poster_idx, source])
                for _ in range(args.donors):
                    variants.append((None, {source: draw_donor(g, poster_idx)}))
                variants.append((source, {}))
                meta.append(source)
            preds = []
            for start in range(0, len(variants), args.batch_size):
                preds.append(predict(poster_idx, target, variants[start : start + args.batch_size]))
            preds = np.concatenate(preds)
            base = preds[0]
            gt = np.asarray(x_all[poster_idx, target, tgt_s:tgt_e], dtype=float)
            base_error = float(np.abs(base - gt).mean())
            canvas = np.maximum(canvas_all[poster_idx], 1e-9)
            base_error_canvas = float((np.abs(base - gt) / canvas).mean())
            step = args.donors + 1
            for i, source in enumerate(meta):
                block = preds[1 + i * step : 1 + (i + 1) * step]
                rows.append(
                    {
                        "poster_idx": poster_idx,
                        "poster_id": poster_ids[poster_idx],
                        "target_slot": target,
                        "source_slot": source,
                        "source_group": GROUPS[int(group[poster_idx, source])],
                        "source_type": int(type_all[poster_idx, source]),
                        "source_coverage": float(coverage[poster_idx, source]),
                        "base_abs_error": base_error,
                        "swap_effect": float(np.abs(block[: args.donors] - base).mean()),
                        "remove_effect": float(np.abs(block[-1] - base).mean()),
                        "base_abs_error_canvas": base_error_canvas,
                        "swap_effect_canvas": float((np.abs(block[: args.donors] - base) / canvas).mean()),
                        "remove_effect_canvas": float((np.abs(block[-1] - base) / canvas).mean()),
                        "swap_d0": float(np.abs(block[: args.donors, 0] - base[0]).mean()),
                        "swap_d1": float(np.abs(block[: args.donors, 1] - base[1]).mean()),
                    }
                )
        if count % 20 == 0 or count == len(chosen):
            print(f"[{count}/{len(chosen)}] edges so far: {len(rows)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"element_group_influence_{args.mask_attr}_{args.split}_n{len(chosen)}_seed{args.seed}.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

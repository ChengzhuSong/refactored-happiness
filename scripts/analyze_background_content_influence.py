#!/usr/bin/env python3
"""Does the model use a photo background's content, or only its presence?

For text targets on posters with a photo background (type-2 image covering
>90% of the canvas), measure how much the target prediction moves when:
  bg_swap   - the background's CLIP image embedding is replaced by another
              poster's photo-background embedding (size/position unchanged)
  bg_remove - the background element is removed from the poster
  fg_swap   - a foreground image's embedding is replaced by another
              foreground image's embedding
  fg_remove - that foreground image is removed

Writes a per-target CSV and a JSONL with every prediction plus the donor
elements used, for scripts/visualize_background_content_test.py.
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-ckpt", required=True)
    p.add_argument("--mask-attr", choices=["size", "pos"], required=True)
    p.add_argument("--split", default="test_textae_tighttext")
    p.add_argument("--base-dir", default="data/crello")
    p.add_argument("--n-posters", type=int, default=100)
    p.add_argument("--targets-per-poster", type=int, default=3)
    p.add_argument("--donors", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261014)
    p.add_argument("--out-dir", default="evaluations/background_content_test")
    return p.parse_args()


def main():
    args = parse_args()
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
        module.eval()
    context_mask_attrs = parse_context_mask_attrs("auto", ckpt_args, args.mask_attr, tokenizer_order)
    use_aspect = bool(ckpt_args.get("use_aspect_ratio") or "aspect" in tokenizer_order)
    aspect_tf = ckpt_args.get("aspect_ratio_transform") or ckpt_task.get("aspect_ratio_transform") or "log"
    pos_tf = ckpt_args.get("pos_target_transform") or ckpt_task.get("pos_target_transform") or "coordinate"
    pos_norm = (
        ckpt_args.get("pos_target_normalization")
        or ckpt_task.get("pos_target_normalization")
        or "fixed"
    )

    img_s, img_e = fields["image"]["offset"]
    pos_s, pos_e = fields["pos"]["offset"]
    size_s, size_e = fields["size"]["offset"]
    tgt_s, tgt_e = fields[args.mask_attr]["offset"]
    slots = x_all.shape[1]

    size_wh = np.asarray(x_all[:, :, size_s:size_e])
    canvas = np.maximum(canvas_all[:, None, :], 1e-9)
    coverage = (
        np.clip(size_wh[..., 0], 0, None) * np.clip(size_wh[..., 1], 0, None)
    ) / (canvas[..., 0] * canvas[..., 1])
    valid = mask_all == 1
    is_text = valid & (font_all != 0)
    is_photo_bg = valid & (type_all == 2) & (coverage > BG_COVERAGE)
    is_fg_image = valid & np.isin(type_all, [2, 4]) & (coverage <= BG_COVERAGE) & ~is_text

    bg_pool = np.argwhere(is_photo_bg)
    fg_pool = np.argwhere(is_fg_image)
    eligible = [i for i in range(x_all.shape[0]) if is_photo_bg[i].any() and is_text[i].any()]
    rng = np.random.default_rng(args.seed)
    chosen = sorted(
        rng.choice(eligible, size=min(args.n_posters, len(eligible)), replace=False).tolist()
    )
    print(
        f"posters with photo bg + text: {len(eligible)}; sampled {len(chosen)}; "
        f"bg pool {len(bg_pool)}, fg pool {len(fg_pool)}"
    )

    def predict(poster_idx, target_slot, variants):
        """variants: list of (remove_slot or None, {slot: new_image_embedding})."""
        b = len(variants)
        x = torch.from_numpy(np.repeat(np.array(x_all[poster_idx : poster_idx + 1]), b, 0)).float()
        vm = torch.from_numpy(np.repeat(mask_all[poster_idx : poster_idx + 1], b, 0)) == 1
        font = torch.from_numpy(np.repeat(font_all[poster_idx : poster_idx + 1], b, 0)).long()
        typ = torch.from_numpy(np.repeat(type_all[poster_idx : poster_idx + 1], b, 0)).long()
        for row, (remove_slot, swaps) in enumerate(variants):
            if remove_slot is not None:
                vm[row, remove_slot] = False
            for slot, emb in swaps.items():
                x[row, slot, img_s:img_e] = torch.from_numpy(np.array(emb, dtype=np.float32))

        def field(name):
            start, end = fields[name]["offset"]
            return x[:, :, start:end]

        sampled = torch.zeros((b, slots), dtype=torch.bool)
        sampled[:, target_slot] = True
        attr_mask = torch.zeros((b, slots, len(tokenizer_order)), dtype=torch.bool)
        masked_id = torch.zeros((b, slots), dtype=torch.long)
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
        out = pred[:, target_slot].numpy().astype(float)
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

    def draw_donors(pool, poster_idx, k):
        picks = []
        while len(picks) < k:
            donor_poster, donor_slot = (int(v) for v in pool[rng.integers(len(pool))])
            if donor_poster != poster_idx:
                picks.append((donor_poster, donor_slot))
        return picks

    def embedding(poster_idx, slot):
        return np.asarray(x_all[poster_idx, slot, img_s:img_e])

    rows = []
    records = []
    k = args.donors
    for poster_idx in chosen:
        bg_slot = int(np.flatnonzero(is_photo_bg[poster_idx])[0])
        fg_slots = np.flatnonzero(is_fg_image[poster_idx])
        fg_slot = int(fg_slots[rng.integers(len(fg_slots))]) if len(fg_slots) else None
        texts = np.flatnonzero(is_text[poster_idx])
        targets = rng.choice(texts, size=min(args.targets_per_poster, len(texts)), replace=False)
        bg_donors = draw_donors(bg_pool, poster_idx, k)
        fg_donors = draw_donors(fg_pool, poster_idx, k) if fg_slot is not None else []
        for target in targets:
            target = int(target)
            variants = [(None, {})]
            variants += [(None, {bg_slot: embedding(*d)}) for d in bg_donors]
            variants += [(bg_slot, {})]
            if fg_slot is not None:
                variants += [(None, {fg_slot: embedding(*d)}) for d in fg_donors]
                variants += [(fg_slot, {})]
            preds = predict(poster_idx, target, variants)
            base = preds[0]

            def effect(p):
                return float(np.abs(p - base).mean())

            gt = np.asarray(x_all[poster_idx, target, tgt_s:tgt_e], dtype=float)
            row = {
                "poster_idx": poster_idx,
                "poster_id": poster_ids[poster_idx],
                "target_slot": target,
                "bg_slot": bg_slot,
                "fg_slot": fg_slot,
                "bg_coverage": float(coverage[poster_idx, bg_slot]),
                "n_valid": int(valid[poster_idx].sum()),
                "n_text": int(is_text[poster_idx].sum()),
                "base_abs_error": float(np.abs(base - gt).mean()),
                "bg_swap": float(np.mean([effect(p) for p in preds[1 : 1 + k]])),
                "bg_remove": effect(preds[1 + k]),
            }
            record = {
                "poster_idx": poster_idx,
                "poster_id": poster_ids[poster_idx],
                "target_slot": target,
                "mask_attr": args.mask_attr,
                "canvas": canvas_all[poster_idx].tolist(),
                "target_pos": np.asarray(x_all[poster_idx, target, pos_s:pos_e], dtype=float).tolist(),
                "target_size": np.asarray(x_all[poster_idx, target, size_s:size_e], dtype=float).tolist(),
                "gt": gt.tolist(),
                "base": base.tolist(),
                "bg_slot": bg_slot,
                "bg_donors": bg_donors,
                "bg_swap_preds": preds[1 : 1 + k].tolist(),
                "bg_remove_pred": preds[1 + k].tolist(),
                "fg_slot": fg_slot,
                "fg_donors": fg_donors,
            }
            if fg_slot is not None:
                row["fg_swap"] = float(np.mean([effect(p) for p in preds[2 + k : 2 + 2 * k]]))
                row["fg_remove"] = effect(preds[2 + 2 * k])
                record["fg_swap_preds"] = preds[2 + k : 2 + 2 * k].tolist()
                record["fg_remove_pred"] = preds[2 + 2 * k].tolist()
            rows.append(row)
            records.append(record)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"background_content_{args.mask_attr}_{args.split}_n{len(chosen)}_seed{args.seed}"
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{stem}.csv", index=False)
    with (out_dir / f"{stem}.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

    both = df.dropna(subset=["fg_swap"])
    print(f"\n== {args.mask_attr}: {len(df)} text targets on {df.poster_idx.nunique()} posters ==")
    print(f"base abs error (mean): {df.base_abs_error.mean():.4f}")
    print(f"mean   bg_swap {df.bg_swap.mean():.4f}  bg_remove {df.bg_remove.mean():.4f}")
    print(f"median bg_swap {df.bg_swap.median():.4f}  bg_remove {df.bg_remove.median():.4f}")
    print(f"posters that also have a fg image: {both.poster_idx.nunique()} ({len(both)} targets)")
    if len(both):
        print(
            f"  mean bg_swap {both.bg_swap.mean():.4f} bg_remove {both.bg_remove.mean():.4f} | "
            f"fg_swap {both.fg_swap.mean():.4f} fg_remove {both.fg_remove.mean():.4f}"
        )
    print(f"Wrote {out_dir / stem}.csv and .jsonl")


if __name__ == "__main__":
    main()

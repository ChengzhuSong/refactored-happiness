#!/usr/bin/env python3
"""How much can the placement order of texts matter at most? (2026-11-12)

Setting of the planned order experiment: all non-text elements are given; text positions are hidden and the texts are
placed one at a time. For every text in a test poster with >= 2 texts, the position model predicts its position with
  a) all other texts present at their TRUE positions (the normal test setting),
  b) all other texts removed (nothing known about them: what the first text of any order sees),
  c) all other texts present at their positions predicted in (b) (one round of "place all, then look again").
Any order lies between (b) and (a): earlier-placed texts are only known through predictions, never exactly. So
error(b) - error(a) bounds the gain any order can give; (c) shows how much predicted positions of other texts help.
Caveat: the model was trained with all elements present, so (b) is an unusual input and may overstate the gap.
Errors as in analyze_element_group_influence.py: mean |pred - true| of the top-left position, divided by canvas size.
Usage: python scripts/ceiling_text_context.py [--n-posters 0] [--device cpu]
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

from models.heads import load_decoder_state, make_decoder  # noqa: E402
from scripts.analyze_attribute_influence_maskedattr import (  # noqa: E402
    compute_aspect_ratio,
    convert_pos_prediction_for_display,
    load_canvas_sizes,
    load_poster_ids,
    make_models,
    parse_context_mask_attrs,
)
from scripts.analyze_element_group_influence import element_groups  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-ckpt", default="checkpoints/textae_tightbbox_pos_center_canvasnorm_balanced_smoothl1_rawfont/best_epoch.pth")
    p.add_argument("--split", default="test_textae_tighttext")
    p.add_argument("--base-dir", default="data/crello")
    p.add_argument("--n-posters", type=int, default=0, help="0 = all posters with >= 2 texts")
    p.add_argument("--seed", type=int, default=20261112)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", default="evaluations/order_ceiling")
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
    tokenizer_order = ckpt.get("tokenizer_order", ["image", "text", "pos", "size", "angle", "opacity", "font"])
    attr_stage, elem_stage, _, _ = make_models(ckpt, schema, fields, tokenizer_order, font_all, type_all, x_all.shape[1])
    attr_stage.load_state_dict(ckpt["attr_stage"])
    elem_stage.load_state_dict(ckpt["elem_stage"])
    decoder = make_decoder(256, fields["pos"]["dim"])
    load_decoder_state(decoder, ckpt["decoders"]["pos"])
    for module in (attr_stage, elem_stage, decoder):
        module.to(device).eval()
    context_mask_attrs = parse_context_mask_attrs("auto", ckpt_args, "pos", tokenizer_order)
    use_aspect = bool(ckpt_args.get("use_aspect_ratio") or "aspect" in tokenizer_order)
    aspect_tf = ckpt_args.get("aspect_ratio_transform") or ckpt_task.get("aspect_ratio_transform") or "log"
    pos_tf = ckpt_args.get("pos_target_transform") or ckpt_task.get("pos_target_transform") or "coordinate"
    pos_norm = ckpt_args.get("pos_target_normalization") or ckpt_task.get("pos_target_normalization") or "fixed"
    size_s, size_e = fields["size"]["offset"]
    pos_s, pos_e = fields["pos"]["offset"]
    slots = x_all.shape[1]

    group, _ = element_groups(x_all, mask_all, font_all, type_all, canvas_all, fields)
    n_text = (group == 0).sum(1)
    chosen = np.flatnonzero(n_text >= 2)
    if args.n_posters and args.n_posters < len(chosen):
        chosen = np.sort(np.random.default_rng(args.seed).choice(chosen, size=args.n_posters, replace=False))
    print(f"posters with >= 2 texts: {len(chosen)} on {device}", flush=True)

    def predict(poster_idx, rows):
        """rows: list of (target_slot, removed_slots, {slot: position written into the input})"""
        b = len(rows)
        x_np = np.repeat(np.array(x_all[poster_idx : poster_idx + 1]), b, 0)
        vm_np = np.repeat(mask_all[poster_idx : poster_idx + 1], b, 0) == 1
        for r, (_, removed, overrides) in enumerate(rows):
            vm_np[r, list(removed)] = False
            for slot, pos in overrides.items():
                x_np[r, slot, pos_s:pos_e] = pos
        x = torch.from_numpy(x_np).float().to(device)
        font = torch.from_numpy(np.repeat(font_all[poster_idx : poster_idx + 1], b, 0)).long().to(device)
        typ = torch.from_numpy(np.repeat(type_all[poster_idx : poster_idx + 1], b, 0)).long().to(device)
        vm = torch.from_numpy(vm_np).to(device)

        def field(name):
            start, end = fields[name]["offset"]
            return x[:, :, start:end]

        sampled = torch.zeros((b, slots), dtype=torch.bool, device=device)
        for r, (target, _, _) in enumerate(rows):
            sampled[r, target] = True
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
                field("image"), field("text"), field("pos"), size_t, field("angle"), field("opacity"), font,
                text_render=field("text_render") if "text_render" in fields else None,
                aspect=compute_aspect_ratio(size_t, aspect_tf) if use_aspect else None,
                slot_attr_mask=attr_mask,
            )
            ctx = elem_stage(elem, role_idx=typ, mask=input_mask, masked_attr_id=masked_id, masked_attr_mask=attr_mask)
            pred = decoder(ctx).cpu().numpy().astype(float)
        out = []
        for r, (target, _, _) in enumerate(rows):
            o = pred[r, target]
            if pos_tf != "coordinate" or pos_norm != "fixed":  # back to the input's top-left coordinates
                size_vec = np.asarray(x_all[poster_idx, target, size_s:size_e], dtype=float)
                o = convert_pos_prediction_for_display(o, size_vec, None, pos_tf, pos_norm, canvas_all[poster_idx])
            out.append(np.asarray(o, dtype=float))
        return np.stack(out)

    rows_out = []
    for count, p in enumerate(chosen, start=1):
        texts = [int(s) for s in np.flatnonzero(group[p] == 0)]
        canvas = np.maximum(canvas_all[p], 1e-9)
        gt = {t: np.asarray(x_all[p, t, pos_s:pos_e], dtype=float) for t in texts}
        pa = predict(p, [(t, (), {}) for t in texts])
        pb = predict(p, [(t, tuple(o for o in texts if o != t), {}) for t in texts])
        pred_b = dict(zip(texts, pb))
        pc = predict(p, [(t, (), {o: pred_b[o] for o in texts if o != t}) for t in texts])
        for i, t in enumerate(texts):
            err = {k: float((np.abs(v[i] - gt[t]) / canvas).mean()) for k, v in (("a", pa), ("b", pb), ("c", pc))}
            rows_out.append({"poster_idx": int(p), "poster_id": poster_ids[p], "n_texts": len(texts), "slot": t,
                             "err_true_others": err["a"], "err_no_texts": err["b"], "err_predicted_others": err["c"]})
        if count % 200 == 0 or count == len(chosen):
            print(f"[{count}/{len(chosen)}]", flush=True)

    df = pd.DataFrame(rows_out)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"ceiling_{args.split}.csv", index=False)
    a, b, c = df.err_true_others.mean(), df.err_no_texts.mean(), df.err_predicted_others.mean()
    per_poster = df.groupby("poster_idx")[["err_true_others", "err_no_texts", "err_predicted_others"]].mean()
    summary = {
        "texts": len(df), "posters": int(df.poster_idx.nunique()),
        "mean_error": {"a_true_others": a, "b_no_texts": b, "c_predicted_others": c},
        "max_gain_any_order_b_minus_a": b - a, "max_gain_relative_to_b": (b - a) / b,
        "gain_with_predicted_others_b_minus_c": b - c,
        "share_texts_better_with_true_others": float((df.err_true_others < df.err_no_texts).mean()),
        "share_posters_gap_over_10pct": float(((per_poster.err_no_texts - per_poster.err_true_others)
                                               > 0.1 * per_poster.err_no_texts).mean()),
        "by_n_texts": {str(k): {"texts": int(len(g)), "a": float(g.err_true_others.mean()), "b": float(g.err_no_texts.mean()),
                                "c": float(g.err_predicted_others.mean())}
                       for k, g in df.groupby(df.n_texts.clip(upper=7))},
    }
    json.dump(summary, open(out_dir / f"ceiling_{args.split}.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

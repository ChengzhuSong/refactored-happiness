#!/usr/bin/env python3
"""All analyses for one target element on one test poster, for slide figures.

Outputs JSON with: element boxes and labels; predictions of the 2-stage and 1-stage size and position
models; element-stage attention rollout (2-stage size model); element swap ablation (each other
element replaced by a random same-group element from another poster); attribute swap ablation (one
attribute of one other element replaced by that attribute of a random valid element elsewhere).
Effects are averaged over --donors random replacements.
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

from models.heads import apply_size_output_activation, load_decoder_state, make_decoder, size_output_config_from_checkpoint  # noqa: E402
from scripts.analyze_attribute_influence_maskedattr import (  # noqa: E402
    compute_rollout, convert_pos_prediction_for_display, load_canvas_sizes, load_poster_ids, make_models, parse_context_mask_attrs,
)
from scripts.analyze_context_attribute_influence_maskedattr import register_attention_capture  # noqa: E402
from scripts.analyze_element_group_influence import GROUPS, element_groups  # noqa: E402

CKPT = {
    ("size", "2-stage"): "textae_tightbbox_size_both_balanced_smoothl1_rawfont",
    ("size", "1-stage"): "onestage_tightbbox_size_both_balanced_smoothl1_rawfont",
    ("pos", "2-stage"): "textae_tightbbox_pos_center_canvasnorm_balanced_smoothl1_rawfont",
    ("pos", "1-stage"): "onestage_tightbbox_pos_center_canvasnorm_balanced_smoothl1_rawfont",
}
ATTRS = ["image", "text_render", "text", "pos", "size", "angle", "opacity", "font"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--poster-id", required=True)
    p.add_argument("--target-slot", type=int, required=True)
    p.add_argument("--split", default="test_textae_tighttext")
    p.add_argument("--elements-file", default="data/crello/crello_test_elements_per_image_textae_tighttext.parquet")
    p.add_argument("--attr", choices=["size", "pos"], default="size", help="Model analysed for attention and ablation")
    p.add_argument("--donors", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    P = ROOT / "data/crello" / f"poster_input_{args.split}"
    X = np.load(f"{P}_X.npy", mmap_mode="r"); M = np.load(f"{P}_mask.npy"); F = np.load(f"{P}_font_idx.npy"); T = np.load(f"{P}_type_idx.npy")
    schema = json.load(open(f"{P}_schema.json")); fields = {f["name"]: f for f in schema["fields"]}
    ids = [str(x) for x in load_poster_ids(f"{P}_index.csv")]
    pi, tgt = ids.index(args.poster_id), args.target_slot
    CAN = load_canvas_sizes(str(ROOT / "data/crello"), args.split, X.shape[0], coord_scale=1000.0)
    GRP, _ = element_groups(X, M, F, T, CAN, fields)
    S = X.shape[1]; n = int(M[pi].sum()); rng = np.random.default_rng(args.seed)
    valid_all = np.argwhere(M == 1)
    pools = {g: np.argwhere(GRP == g) for g in range(len(GROUPS))}

    def model(attr, arch):
        c = torch.load(ROOT / "checkpoints" / CKPT[(attr, arch)] / "best_epoch.pth", map_location="cpu", weights_only=False)
        order = c["tokenizer_order"]; a, e, _, _ = make_models(c, schema, fields, order, F, T, S)
        a.load_state_dict(c["attr_stage"]); e.load_state_dict(c["elem_stage"])
        dec = make_decoder(256, fields[attr]["dim"]); load_decoder_state(dec, c["decoders"][attr])
        for m in (a, e, dec): m.to(dev).eval()
        return dict(a=a, e=e, dec=dec, order=order, args=c.get("args") or {}, task=c.get("task") or {},
                    cfg=size_output_config_from_checkpoint(c), cma=parse_context_mask_attrs("auto", c.get("args") or {}, attr, order))

    def predict(md, attr, variants, capture=None):
        """variants: list of dicts {slot: ('elem', (dp, ds))} or {slot: ('attr', name, (dp, ds))}."""
        B = len(variants); order = md["order"]
        x = torch.from_numpy(np.repeat(np.array(X[pi:pi+1]), B, 0)).float()
        fo = torch.from_numpy(np.repeat(F[pi:pi+1], B, 0)).long(); ty = torch.from_numpy(np.repeat(T[pi:pi+1], B, 0)).long()
        for r, v in enumerate(variants):
            for s, spec in v.items():
                if spec[0] == "elem":
                    dp, ds = spec[1]; x[r, s] = torch.from_numpy(np.array(X[dp, ds])).float(); fo[r, s] = int(F[dp, ds]); ty[r, s] = int(T[dp, ds])
                else:
                    name, (dp, ds) = spec[1], spec[2]
                    if name == "font": fo[r, s] = int(F[dp, ds])
                    else:
                        o0, o1 = fields[name]["offset"]; x[r, s, o0:o1] = torch.from_numpy(np.array(X[dp, ds, o0:o1])).float()
        x, fo, ty = x.to(dev), fo.to(dev), ty.to(dev)
        vm = torch.from_numpy(np.repeat(M[pi:pi+1], B, 0)).to(dev) == 1
        samp = torch.zeros((B, S), dtype=torch.bool, device=dev); samp[:, tgt] = True
        am = torch.zeros((B, S, len(order)), dtype=torch.bool, device=dev); mid = torch.zeros((B, S), dtype=torch.long, device=dev)
        for nm in md["cma"]: k = order.index(nm); am[:, :, k] = samp; mid[samp] = k + 1
        im = vm.clone(); im[samp] = False
        sl = lambda nm: x[:, :, fields[nm]["offset"][0]:fields[nm]["offset"][1]]
        if capture is not None: capture["store"].clear(); capture["state"]["enabled"] = True
        with torch.no_grad():
            el = md["a"](sl("image"), sl("text"), sl("pos"), sl("size"), sl("angle"), sl("opacity"), fo, text_render=sl("text_render"), slot_attr_mask=am)
            ctx = md["e"](el, role_idx=ty, mask=im, masked_attr_id=mid, masked_attr_mask=am)
            p = md["dec"](ctx)
            if attr == "size": p = apply_size_output_activation(p, md["cfg"])
        if capture is not None: capture["state"]["enabled"] = False
        out = p[:, tgt].cpu().numpy().astype(float)
        if attr == "pos":
            tf = md["args"].get("pos_target_transform") or md["task"].get("pos_target_transform") or "coordinate"
            nz = md["args"].get("pos_target_normalization") or md["task"].get("pos_target_normalization") or "fixed"
            if tf != "coordinate" or nz != "fixed":
                sz = np.asarray(X[pi, tgt, fields["size"]["offset"][0]:fields["size"]["offset"][1]], float)
                out = np.stack([convert_pos_prediction_for_display(o, sz, None, tf, nz, CAN[pi]) for o in out])
        return out

    def donor(pool, exclude_poster):
        while True:
            dp, ds = pool[rng.integers(len(pool))]
            if int(dp) != exclude_poster: return int(dp), int(ds)

    res = {"poster_id": args.poster_id, "poster_idx": pi, "target": tgt, "canvas": (CAN[pi] * 1000).round(1).tolist()}
    el = pd.read_parquet(ROOT / args.elements_file, columns=["poster_id", "element_index", "image_pos", "type", "element_text", "preview"])
    g = el[el.poster_id.astype(str) == args.poster_id].sort_values(["element_index", "image_pos"]).head(S)
    res["preview"] = str(g.preview.iloc[0])
    ps_, pe_ = fields["pos"]["offset"]; ss_, se_ = fields["size"]["offset"]
    res["elements"] = [{"slot": s, "group": GROUPS[int(GRP[pi, s])], "text": (t or "")[:40],
                        "box": [*np.round(np.asarray(X[pi, s, ps_:pe_], float) * 1000, 1).tolist(), *np.round(np.asarray(X[pi, s, ss_:se_], float) * 1000, 1).tolist()]}
                       for s, t in zip(range(n), g.element_text.tolist())]
    res["truth"] = {"pos": (np.asarray(X[pi, tgt, ps_:pe_], float) * 1000).round(1).tolist(), "size": (np.asarray(X[pi, tgt, ss_:se_], float) * 1000).round(1).tolist()}

    res["pred"] = {}
    for attr in ("size", "pos"):
        for arch in ("2-stage", "1-stage"):
            res["pred"][f"{attr}/{arch}"] = (predict(model(attr, arch), attr, [{}])[0] * 1000).round(1).tolist()

    A = args.attr
    md = model(A, "2-stage"); store, state = [], {"enabled": False}
    register_attention_capture(md["e"].transformer, store, state)
    base = predict(md, A, [{}], capture={"store": store, "state": state})[0]
    roll = compute_rollout(store, n_head=md["e"].transformer.layers[0].self_attn.num_heads, seq_len=S)[0][tgt]
    others = [s for s in range(n) if s != tgt]
    tot = sum(roll[s] for s in others)
    res["rollout"] = {s: float(roll[s] / tot) for s in others}

    res["element_swap"] = {}
    for s in others:
        v = [{s: ("elem", donor(pools[int(GRP[pi, s])], pi))} for _ in range(args.donors)]
        res["element_swap"][s] = float(np.abs(predict(md, A, v) - base).mean() * 1000)
    res["attribute_swap"] = {}
    for s in others:
        for a_ in ATTRS:
            v = [{s: ("attr", a_, donor(valid_all, pi))} for _ in range(args.donors)]
            res["attribute_swap"][f"{s}/{a_}"] = float(np.abs(predict(md, A, v) - base).mean() * 1000)
    res["analysis_attr"] = A
    res["base_size_pred"] = (base * 1000).round(1).tolist()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("truth", "pred", "base_size_pred")}, indent=1))
    top = sorted(res["element_swap"].items(), key=lambda kv: -kv[1])[:5]
    print("element swap top:", [(s, round(v, 1), res["elements"][s]["text"] or res["elements"][s]["group"]) for s, v in top])
    print("rollout top:", [(s, round(v, 3)) for s, v in sorted(res["rollout"].items(), key=lambda kv: -kv[1])[:5]])
    print("attribute swap top:", [(k, round(v, 1)) for k, v in sorted(res["attribute_swap"].items(), key=lambda kv: -kv[1])[:8]])


if __name__ == "__main__":
    main()

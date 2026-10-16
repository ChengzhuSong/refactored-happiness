#!/usr/bin/env python3
"""Side-by-side viewer: two models predicting the same hidden text attribute.

Samples random text elements from the train and test splits, hides their
position (or size), predicts it with both checkpoints, and draws the ground
truth and each model's prediction on the poster preview.
"""
import argparse
import html
import json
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
from models.one_stage_transformer import architecture_from_checkpoint  # noqa: E402
from scripts.analyze_attribute_influence_maskedattr import (  # noqa: E402
    compute_aspect_ratio,
    convert_pos_prediction_for_display,
    load_canvas_sizes,
    load_poster_ids,
    make_models,
    parse_context_mask_attrs,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-a", required=True, help="First model (e.g. two-stage)")
    p.add_argument("--ckpt-b", required=True, help="Second model (e.g. one-stage)")
    p.add_argument("--name-a", default="2-stage")
    p.add_argument("--name-b", default="1-stage")
    p.add_argument("--mask-attr", choices=["pos", "size"], default="pos")
    p.add_argument("--splits", nargs="+", default=["train_textae_tighttext", "test_textae_tighttext"])
    p.add_argument("--n-per-split", type=int, default=50)
    p.add_argument("--seed", type=int, default=20261015)
    p.add_argument("--base-dir", default="data/crello")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="evaluations/onestage_baseline/compare_pos/index.html")
    return p.parse_args()


class Predictor:
    def __init__(self, ckpt_path, mask_attr, split_data, device):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.arch = architecture_from_checkpoint(ckpt)[0]
        args = ckpt.get("args") or {}
        task = ckpt.get("task") or {}
        d = split_data
        self.order = ckpt.get("tokenizer_order", ["image", "text", "pos", "size", "angle", "opacity", "font"])
        self.attr_stage, self.elem_stage, _, _ = make_models(
            ckpt, d["schema"], d["fields"], self.order, d["font"], d["type"], d["X"].shape[1]
        )
        self.attr_stage.load_state_dict(ckpt["attr_stage"])
        self.elem_stage.load_state_dict(ckpt["elem_stage"])
        self.decoder = make_decoder(256, d["fields"][mask_attr]["dim"])
        load_decoder_state(self.decoder, ckpt["decoders"][mask_attr])
        for m in (self.attr_stage, self.elem_stage, self.decoder):
            m.to(device).eval()
        self.size_cfg = size_output_config_from_checkpoint(ckpt)
        self.context_attrs = parse_context_mask_attrs("auto", args, mask_attr, self.order)
        self.use_aspect = bool(args.get("use_aspect_ratio") or "aspect" in self.order)
        self.aspect_tf = args.get("aspect_ratio_transform") or task.get("aspect_ratio_transform") or "log"
        self.pos_tf = args.get("pos_target_transform") or task.get("pos_target_transform") or "coordinate"
        self.pos_norm = args.get("pos_target_normalization") or task.get("pos_target_normalization") or "fixed"
        self.mask_attr = mask_attr
        self.device = device

    def predict(self, d, poster_idx, slot):
        dev, f = self.device, d["fields"]
        x = torch.from_numpy(np.array(d["X"][poster_idx : poster_idx + 1])).float().to(dev)
        vm = torch.from_numpy(d["mask"][poster_idx : poster_idx + 1]).to(dev) == 1
        font = torch.from_numpy(d["font"][poster_idx : poster_idx + 1]).long().to(dev)
        typ = torch.from_numpy(d["type"][poster_idx : poster_idx + 1]).long().to(dev)
        S = x.shape[1]

        def field(name):
            a, b = f[name]["offset"]
            return x[:, :, a:b]

        sampled = torch.zeros((1, S), dtype=torch.bool, device=dev)
        sampled[0, slot] = True
        attr_mask = torch.zeros((1, S, len(self.order)), dtype=torch.bool, device=dev)
        masked_id = torch.zeros((1, S), dtype=torch.long, device=dev)
        for a in self.context_attrs:
            k = self.order.index(a)
            attr_mask[:, :, k] = sampled
            masked_id[sampled] = k + 1
        input_mask = vm.clone()
        input_mask[sampled] = False
        size_t = field("size")
        with torch.no_grad():
            elem = self.attr_stage(
                field("image"), field("text"), field("pos"), size_t, field("angle"), field("opacity"), font,
                text_render=field("text_render") if "text_render" in f else None,
                aspect=compute_aspect_ratio(size_t, self.aspect_tf) if self.use_aspect else None,
                slot_attr_mask=attr_mask,
            )
            ctx = self.elem_stage(elem, role_idx=typ, mask=input_mask, masked_attr_id=masked_id, masked_attr_mask=attr_mask)
            pred = self.decoder(ctx)
            if self.mask_attr == "size":
                pred = apply_size_output_activation(pred, self.size_cfg)
        out = pred[0, slot].cpu().numpy().astype(float)
        if self.mask_attr == "pos" and (self.pos_tf != "coordinate" or self.pos_norm != "fixed"):
            s0, s1 = f["size"]["offset"]
            out = convert_pos_prediction_for_display(
                out, np.asarray(d["X"][poster_idx, slot, s0:s1], dtype=float), None,
                self.pos_tf, self.pos_norm, d["canvas"][poster_idx],
            )
        return out


def load_split(base_dir, split):
    prefix = Path(base_dir) / f"poster_input_{split}"
    schema = json.loads(Path(f"{prefix}_schema.json").read_text())
    X = np.load(f"{prefix}_X.npy", mmap_mode="r")
    d = {
        "split": split,
        "schema": schema,
        "fields": {fl["name"]: fl for fl in schema["fields"]},
        "X": X,
        "mask": np.asarray(np.load(f"{prefix}_mask.npy")),
        "font": np.asarray(np.load(f"{prefix}_font_idx.npy")),
        "type": np.asarray(np.load(f"{prefix}_type_idx.npy")),
        "poster_ids": load_poster_ids(f"{prefix}_index.csv"),
        "canvas": load_canvas_sizes(base_dir, split, X.shape[0], coord_scale=1000.0),
    }
    source = split.split("_")[0]
    elements = pd.read_parquet(
        Path(base_dir) / f"crello_{source}_elements_per_image_textae_tighttext.parquet",
        columns=["poster_id", "element_index", "image_pos", "preview", "element_text"],
    )
    elements["poster_id"] = elements["poster_id"].astype(str)
    for c in ("element_index", "image_pos"):
        elements[c] = pd.to_numeric(elements[c], errors="coerce")
    elements = elements.sort_values(["poster_id", "element_index", "image_pos"])
    d["previews"] = elements.drop_duplicates("poster_id").set_index("poster_id").preview.to_dict()
    d["texts"] = {pid: g.element_text.tolist() for pid, g in elements.groupby("poster_id", sort=False)}
    return d


def main():
    args = parse_args()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    tgt = args.mask_attr
    records, summary = [], []
    for split in args.splits:
        d = load_split(str(ROOT / args.base_dir), split)
        model_a = Predictor(ROOT / args.ckpt_a, tgt, d, args.device)
        model_b = Predictor(ROOT / args.ckpt_b, tgt, d, args.device)
        eligible = np.argwhere((d["mask"] == 1) & (d["font"] != 0))
        picks = eligible[rng.choice(len(eligible), size=min(args.n_per_split, len(eligible)), replace=False)]
        p0, p1 = d["fields"]["pos"]["offset"]
        s0, s1 = d["fields"]["size"]["offset"]
        t0, t1 = d["fields"][tgt]["offset"]
        errs_a, errs_b = [], []
        for poster_idx, slot in sorted((int(a), int(b)) for a, b in picks):
            gt = np.asarray(d["X"][poster_idx, slot, t0:t1], dtype=float)
            pa = model_a.predict(d, poster_idx, slot)
            pb = model_b.predict(d, poster_idx, slot)
            ea, eb = float(np.abs(pa - gt).mean()), float(np.abs(pb - gt).mean())
            errs_a.append(ea)
            errs_b.append(eb)
            pid = d["poster_ids"][poster_idx]
            texts = d["texts"].get(pid, [])
            text = str(texts[slot]) if slot < len(texts) and texts[slot] is not None else ""
            records.append({
                "split": split.split("_")[0], "i": poster_idx, "slot": slot, "pid": pid,
                "canvas": [float(v) for v in d["canvas"][poster_idx]],
                "pos": np.asarray(d["X"][poster_idx, slot, p0:p1], dtype=float).round(5).tolist(),
                "size": np.asarray(d["X"][poster_idx, slot, s0:s1], dtype=float).round(5).tolist(),
                "a": np.round(pa, 5).tolist(), "b": np.round(pb, 5).tolist(),
                "ea": round(ea, 5), "eb": round(eb, 5),
                "text": text[:80],
                "img": os.path.relpath(ROOT / args.base_dir / d["previews"].get(pid, ""), out.parent),
            })
        ea, eb = np.array(errs_a), np.array(errs_b)
        summary.append({
            "split": split.split("_")[0], "n": len(ea), "a": float(ea.mean()), "b": float(eb.mean()),
            "a_med": float(np.median(ea)), "b_med": float(np.median(eb)), "b_better": float((eb < ea).mean()),
        })
        print(f"{split}: n={len(ea)}  {args.name_a} mean {ea.mean():.4f}  {args.name_b} mean {eb.mean():.4f}  "
              f"{args.name_b} better on {(eb < ea).mean():.0%}")
    page = (PAGE.replace("__DATA__", json.dumps(records)).replace("__SUMMARY__", json.dumps(summary))
            .replace("__NAME_A__", html.escape(args.name_a)).replace("__NAME_B__", html.escape(args.name_b))
            .replace("__ATTR__", "position" if tgt == "pos" else "size").replace("__MODE__", tgt))
    out.write_text(page, encoding="utf-8")
    print(f"Wrote {out}")


PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>__NAME_A__ vs __NAME_B__: __ATTR__</title>
<style>
.viz-root { color-scheme: light; --page:#f9f9f7; --surface-1:#fcfcfb; --text-primary:#0b0b0b; --text-secondary:#52514e;
  --muted:#898781; --grid:#e1e0d9; --border:rgba(11,11,11,.10); --s1:#2a78d6; --s2:#eb6834; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .viz-root { color-scheme: dark;
  --page:#0d0d0d; --surface-1:#1a1a19; --text-primary:#fff; --text-secondary:#c3c2b7; --grid:#2c2c2a;
  --border:rgba(255,255,255,.10); --s1:#3987e5; --s2:#d95926; } }
:root[data-theme="dark"] .viz-root { color-scheme: dark; --page:#0d0d0d; --surface-1:#1a1a19; --text-primary:#fff;
  --text-secondary:#c3c2b7; --grid:#2c2c2a; --border:rgba(255,255,255,.10); --s1:#3987e5; --s2:#d95926; }
body { margin:0; }
.viz-root { background:var(--page); color:var(--text-primary); min-height:100vh; padding:18px 22px;
  font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
h1 { font-size:19px; margin:0 0 4px; } p { color:var(--text-secondary); margin:3px 0; max-width:1000px; }
table { border-collapse:collapse; margin:10px 0; background:var(--surface-1); font-size:13px; }
th, td { border-bottom:1px solid var(--grid); padding:4px 10px; text-align:right; font-variant-numeric:tabular-nums; }
th:first-child, td:first-child { text-align:left; } th { color:var(--text-secondary); }
.legend { display:flex; gap:20px; flex-wrap:wrap; margin:8px 0; color:var(--text-secondary); }
.legend svg { width:34px; height:14px; vertical-align:middle; margin-right:6px; }
.controls { display:flex; gap:16px; align-items:center; margin:10px 0 14px; color:var(--text-secondary); flex-wrap:wrap; }
select { font:inherit; }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(440px,1fr)); gap:12px; }
.card { background:var(--surface-1); border:1px solid var(--border); border-radius:8px; padding:8px 10px; }
.card header { font-size:12.5px; margin-bottom:6px; } .muted { color:var(--muted); }
.txt { color:var(--text-secondary); font-style:italic; }
.panels { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
.panel figcaption { font-size:12px; color:var(--text-secondary); margin-bottom:3px; display:flex; justify-content:space-between; }
.panel figcaption b { font-variant-numeric:tabular-nums; }
figure { margin:0; }
.poster { position:relative; width:100%; max-height:380px; background:var(--grid); border-radius:4px; overflow:hidden; }
.poster img, .poster svg { position:absolute; inset:0; width:100%; height:100%; }
.poster rect { fill:none; vector-effect:non-scaling-stroke; }
.halo { stroke:rgba(0,0,0,.55); stroke-width:4.5; }
.gt { stroke:#fff; stroke-width:2; stroke-dasharray:5 3; }
.pa { stroke:var(--s1); stroke-width:2.5; } .pb { stroke:var(--s2); stroke-width:2.5; }
.win { color:var(--text-primary); font-weight:600; }
</style></head><body><div class="viz-root">
<h1>__NAME_A__ vs __NAME_B__ model: predicting a hidden text __ATTR__</h1>
<p>Random text elements from the training and test sets. For each, the text's __ATTR__ is hidden and both models predict it from the rest of the poster.
Each card shows the same poster twice: the left panel shows the __NAME_A__ model's prediction, the right panel the __NAME_B__ model's. The white dashed box is where the text really is.
Error = mean absolute difference over the two coordinates (canvas units / 1000, about 1 px per 0.001).</p>
<table id="summary"><thead><tr><th>Split</th><th>Examples</th><th>__NAME_A__ mean error</th><th>__NAME_B__ mean error</th><th>__NAME_A__ median</th><th>__NAME_B__ median</th><th>__NAME_B__ closer</th></tr></thead><tbody></tbody></table>
<div class="legend">
 <span><svg viewBox="0 0 34 14"><rect x="2" y="2" width="30" height="10" fill="none" stroke="rgba(0,0,0,.55)" stroke-width="4"/><rect x="2" y="2" width="30" height="10" fill="none" stroke="#fff" stroke-width="2" stroke-dasharray="5 3"/></svg>ground truth</span>
 <span><svg viewBox="0 0 34 14"><rect x="2" y="2" width="30" height="10" fill="none" stroke="var(--s1)" stroke-width="2.5"/></svg>__NAME_A__ prediction</span>
 <span><svg viewBox="0 0 34 14"><rect x="2" y="2" width="30" height="10" fill="none" stroke="var(--s2)" stroke-width="2.5"/></svg>__NAME_B__ prediction</span>
</div>
<div class="controls">
 <label>Show <select id="split"><option value="all">train and test</option><option value="train">train only</option><option value="test">test only</option></select></label>
 <label>Sort by <select id="sort"><option value="order">poster index</option><option value="diff">biggest difference between models</option><option value="b_worse">__NAME_B__ much worse first</option><option value="a_worse">__NAME_A__ much worse first</option><option value="hard">hardest for both</option></select></label>
</div>
<div id="sections"></div>
</div>
<script>
const R = __DATA__, SUMMARY = __SUMMARY__, MODE = "__MODE__";
const f4 = v => v.toFixed(4);
document.querySelector('#summary tbody').innerHTML = SUMMARY.map(s =>
  `<tr><td>${s.split}</td><td>${s.n}</td><td>${f4(s.a)}</td><td>${f4(s.b)}</td><td>${f4(s.a_med)}</td><td>${f4(s.b_med)}</td><td>${Math.round(s.b_better*100)}%</td></tr>`).join('');
function box(r, pred) {
  // pos: keep the true size, move to predicted top-left; size: keep true top-left, take predicted size
  return MODE === 'pos' ? [pred[0], pred[1], r.size[0], r.size[1]] : [r.pos[0], r.pos[1], pred[0], pred[1]];
}
function rects(b, cls) {
  const [x, y, w, h] = b.map(v => v * 1000);
  const a = `x="${x}" y="${y}" width="${Math.max(w, 1)}" height="${Math.max(h, 1)}"`;
  return `<rect class="halo" ${a}/><rect class="${cls}" ${a}/>`;
}
function panel(r, which) {
  const [cw, ch] = r.canvas, pred = which === 'a' ? r.a : r.b, err = which === 'a' ? r.ea : r.eb;
  const other = which === 'a' ? r.eb : r.ea, name = which === 'a' ? '__NAME_A__' : '__NAME_B__';
  const gt = [r.pos[0], r.pos[1], r.size[0], r.size[1]];
  return `<figure class="panel"><figcaption><span>${name}</span><b class="${err < other ? 'win' : ''}">error ${f4(err)}</b></figcaption>
    <div class="poster" style="aspect-ratio:${cw}/${ch}"><img loading="lazy" src="${r.img}" alt="">
    <svg viewBox="0 0 ${cw*1000} ${ch*1000}" preserveAspectRatio="none">${rects(gt, 'gt')}${rects(box(r, pred), which === 'a' ? 'pa' : 'pb')}</svg></div></figure>`;
}
function card(r) {
  return `<article class="card"><header><b>${r.split} #${r.i}</b> <span class="muted">slot ${r.slot}</span>
    ${r.text ? `· <span class="txt">“${r.text.replace(/</g,'&lt;')}”</span>` : ''}</header>
    <div class="panels">${panel(r, 'a')}${panel(r, 'b')}</div></article>`;
}
function render() {
  const sp = document.getElementById('split').value, key = document.getElementById('sort').value;
  const keyf = {order: r => r.i, diff: r => -Math.abs(r.ea - r.eb), b_worse: r => r.ea - r.eb, a_worse: r => r.eb - r.ea, hard: r => -(r.ea + r.eb)}[key];
  const html = ['train', 'test'].filter(s => sp === 'all' || sp === s).map(s => {
    const rows = R.filter(r => r.split === s).sort((x, y) => keyf(x) - keyf(y));
    return rows.length ? `<h2 style="font-size:16px;margin:18px 0 8px">${s} set (${rows.length})</h2><div class="grid">${rows.map(card).join('')}</div>` : '';
  }).join('');
  document.getElementById('sections').innerHTML = html;
}
document.getElementById('split').onchange = render;
document.getElementById('sort').onchange = render;
render();
</script></body></html>"""


if __name__ == "__main__":
    main()

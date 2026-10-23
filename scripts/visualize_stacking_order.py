#!/usr/bin/env python3
"""Viewer for the stacking-order models: true stack vs. predicted stacks per poster.

Each card shows the poster and three columns of element thumbnails, top layer
first: the true stack, the content+geometry model and the content-only model.
Predicted tiles are shaded by how many places they are off. Hovering a tile
highlights that element everywhere and outlines it on the poster. Below that,
the poster is redrawn from its element images in the true and predicted orders. The page also
reports pairwise accuracy over the whole test split, split by whether the two
elements overlap and by element type.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train_stacking_order as tso  # noqa: E402
from scripts.analyze_attribute_influence_maskedattr import load_canvas_sizes, load_poster_ids  # noqa: E402

TYPE_NAMES = {0: "shape", 1: "text", 2: "image", 3: "solid colour", 4: "masked image"}
GROUP = {0: "shape", 1: "text", 2: "image", 3: "image", 4: "image"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test_textae_tighttext")
    p.add_argument("--base-dir", default="data/crello")
    p.add_argument("--elements-file", default="data/crello/crello_test_elements_per_image_textae_tighttext.parquet")
    p.add_argument("--ckpt-full", default="checkpoints/stacking_order_full/best_epoch.pth")
    p.add_argument("--ckpt-content", default="checkpoints/stacking_order_content_only/best_epoch.pth")
    p.add_argument("--n-posters", type=int, default=40)
    p.add_argument("--min-elements", type=int, default=3)
    p.add_argument("--max-elements", type=int, default=14)
    p.add_argument("--seed", type=int, default=20261020)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="evaluations/stacking_order/index.html")
    return p.parse_args()


def model_scores(ckpt_path, data, posters, device):
    ck = torch.load(ROOT / ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["model_config"]
    models = tso.build_models(data["fields"], cfg["num_fonts"], cfg["num_roles"], cfg["max_slots"])
    for m, key in zip(models, ("attr_stage", "elem_stage", "head")):
        m.load_state_dict(ck[key])
        m.to(device).eval()
    hide = bool(ck["args"]["hide_geometry"])
    out = []
    with torch.no_grad():
        for start in range(0, len(posters), 64):
            idx = posters[start:start + 64]
            X = torch.from_numpy(np.array(data["X"][idx])).float().to(device)
            valid = torch.from_numpy(np.array(data["mask"][idx])).to(device) == 1
            font = torch.from_numpy(np.array(data["font"][idx])).long().to(device)
            typ = torch.from_numpy(np.array(data["type"][idx])).long().to(device)
            # without slot embeddings the model is order-equivariant, so no shuffle is needed here
            out.append(tso.score_elements(models, data["fields"], X, valid, font, typ, hide).cpu().numpy())
    return np.concatenate(out), hide


def breakdown(scores, data, posters, canvas):
    """Pairwise accuracy by overlap and by type pair, over every ordered pair (i above j)."""
    p_off, s_off = data["fields"]["pos"]["offset"], data["fields"]["size"]["offset"]
    rows = []
    for k, i in enumerate(posters):
        v = np.flatnonzero(np.asarray(data["mask"][i]) == 1)
        if len(v) < 2:
            continue
        pos = np.asarray(data["X"][i, v, p_off[0]:p_off[1]], dtype=float)
        size = np.asarray(data["X"][i, v, s_off[0]:s_off[1]], dtype=float).clip(0)
        x0, y0, x1, y1 = pos[:, 0], pos[:, 1], pos[:, 0] + size[:, 0], pos[:, 1] + size[:, 1]
        a, b = np.triu_indices(len(v), 1)                       # a below b (slot order = stacking order)
        ix = np.minimum(x1[a], x1[b]) - np.maximum(x0[a], x0[b])
        iy = np.minimum(y1[a], y1[b]) - np.maximum(y0[a], y0[b])
        overlap = (ix > 0) & (iy > 0)
        t = np.asarray(data["type"][i, v])
        pair = [" / ".join(sorted((GROUP[int(t[p])], GROUP[int(t[q])]))) for p, q in zip(a, b)]
        rows.append(pd.DataFrame({"overlap": overlap, "pair": pair,
                                  **{name: sc[k, v][b] > sc[k, v][a] for name, sc in scores.items()}}))
    return pd.concat(rows, ignore_index=True)


def main():
    args = parse_args()
    data = tso.load_split(str(ROOT / args.base_dir), args.split)
    n_valid = (np.asarray(data["mask"]) == 1).sum(axis=1)
    all_posters = np.flatnonzero(n_valid >= 2)
    full, _ = model_scores(args.ckpt_full, data, all_posters, args.device)
    content, _ = model_scores(args.ckpt_content, data, all_posters, args.device)
    canvas = load_canvas_sizes(str(ROOT / args.base_dir), args.split, data["X"].shape[0], coord_scale=1000.0)
    rules = tso.rule_scores(data, all_posters)
    scores = {"rule": rules["type, then area"], "full": full, "content": content}

    br = breakdown(scores, data, all_posters, canvas)
    summary = {"n_pairs": int(len(br)), "overall": {k: float(br[k].mean()) for k in scores}}
    summary["by_overlap"] = [{"label": "overlapping" if o else "not overlapping", "n": int(len(g)),
                              **{k: float(g[k].mean()) for k in scores}} for o, g in br.groupby("overlap")]
    summary["by_pair"] = [{"label": lab, "n": int(len(g)), **{k: float(g[k].mean()) for k in scores}}
                          for lab, g in sorted(br.groupby("pair"), key=lambda x: -len(x[1]))]
    print(json.dumps(summary, indent=1))

    poster_ids = load_poster_ids(ROOT / args.base_dir / f"poster_input_{args.split}_index.csv")
    el = pd.read_parquet(ROOT / args.elements_file,
                         columns=["poster_id", "element_index", "image_pos", "type", "image", "preview", "element_text",
                                  "angle", "opacity"])
    el["poster_id"] = el["poster_id"].astype(str)
    el = el.sort_values(["poster_id", "element_index", "image_pos"])
    groups = {pid: g for pid, g in el.groupby("poster_id", sort=False)}

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rel = lambda p: os.path.relpath(ROOT / args.base_dir / p, out.parent)
    p_off, s_off = data["fields"]["pos"]["offset"], data["fields"]["size"]["offset"]
    row_of = {int(p): k for k, p in enumerate(all_posters)}
    eligible = [int(p) for p in all_posters if args.min_elements <= n_valid[p] <= args.max_elements]
    chosen = sorted(np.random.default_rng(args.seed).choice(eligible, size=min(args.n_posters, len(eligible)), replace=False).tolist())

    def wrong_overlaps(sc, pos, size):
        x0, y0 = pos[:, 0], pos[:, 1]
        x1, y1 = x0 + size[:, 0].clip(0), y0 + size[:, 1].clip(0)
        a, b = np.triu_indices(len(sc), 1)                     # a below b
        ov = (np.minimum(x1[a], x1[b]) > np.maximum(x0[a], x0[b])) & (np.minimum(y1[a], y1[b]) > np.maximum(y0[a], y0[b]))
        return int((ov & (sc[b] < sc[a])).sum()), int(ov.sum())

    def tau(sc):
        n = len(sc)
        a, b = np.triu_indices(n, 1)
        return float(2 * np.mean(sc[b] > sc[a]) - 1)

    records = []
    for i in chosen:
        g = groups[str(poster_ids[i])].head(64)
        v = np.flatnonzero(np.asarray(data["mask"][i]) == 1)
        if len(g) != len(v):
            raise ValueError(f"element count mismatch for poster {i}")
        pos = np.asarray(data["X"][i, v, p_off[0]:p_off[1]], dtype=float)
        size = np.asarray(data["X"][i, v, s_off[0]:s_off[1]], dtype=float)
        k = row_of[i]
        elems = [{"thumb": rel(r.image), "layer": rel(r.image), "type": TYPE_NAMES.get(int(t), "?"), "text": (r.element_text or "")[:60],
                  "box": [*pos[j].round(4).tolist(), *size[j].round(4).tolist()],
                  "angle": round(float(r.angle or 0), 2), "opacity": round(float(1 if pd.isna(r.opacity) else r.opacity), 3)}
                 for j, (r, t) in enumerate(zip(g.itertuples(), np.asarray(data["type"][i, v])))]
        records.append({"i": i, "img": rel(g.preview.iloc[0]), "canvas": canvas[i].round(4).tolist(), "elems": elems,
                        "full": full[k, v].round(4).tolist(), "content": content[k, v].round(4).tolist(),
                        "tau_full": round(tau(full[k, v]), 3), "tau_content": round(tau(content[k, v]), 3),
                        "vis_full": wrong_overlaps(full[k, v], pos, size)[0], "vis_content": wrong_overlaps(content[k, v], pos, size)[0],
                        "n_overlap": wrong_overlaps(full[k, v], pos, size)[1]})

    set_name = args.split.split("_")[0]
    page = (PAGE.replace("__DATA__", json.dumps(records)).replace("__SUMMARY__", json.dumps(summary))
            .replace("__SET__", set_name))
    out.write_text(page, encoding="utf-8")
    print(f"Wrote {out} ({len(records)} posters)")


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Stacking order (__SET__)</title>
<style>
.viz-root { color-scheme: light; --surface-1:#fcfcfb; --page:#f9f9f7; --text-primary:#0b0b0b; --text-secondary:#52514e;
  --muted:#898781; --grid:#e1e0d9; --border:rgba(11,11,11,0.10); --hl:#2a78d6;
  --t-text:#2a78d6; --t-image:#1baf7a; --t-shape:#eda100; --t-solid:#4a3aa7; --t-masked:#e87ba4;
  --e0:transparent; --e1:#fbe1d6; --e2:#f6b89e; --e3:#ec835a; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .viz-root { color-scheme: dark;
  --surface-1:#1a1a19; --page:#0d0d0d; --text-primary:#fff; --text-secondary:#c3c2b7; --grid:#2c2c2a;
  --border:rgba(255,255,255,0.10); --hl:#3987e5; --e1:#4a2a1c; --e2:#7a3a20; --e3:#b4512a; } }
:root[data-theme="dark"] .viz-root { color-scheme: dark; --surface-1:#1a1a19; --page:#0d0d0d; --text-primary:#fff;
  --text-secondary:#c3c2b7; --grid:#2c2c2a; --border:rgba(255,255,255,0.10); --hl:#3987e5; --e1:#4a2a1c; --e2:#7a3a20; --e3:#b4512a; }
body { margin:0; background:#f9f9f7; }
.viz-root { background:var(--page); color:var(--text-primary); font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; padding:18px 22px; min-height:100vh; }
h1 { font-size:20px; margin:0 0 6px; } h2 { font-size:16px; margin:20px 0 8px; } p { color:var(--text-secondary); max-width:1000px; margin:4px 0 10px; }
table { border-collapse:collapse; font-size:13px; margin:4px 16px 10px 0; display:inline-table; vertical-align:top; }
th, td { padding:3px 10px; border-bottom:1px solid var(--grid); text-align:right; font-variant-numeric:tabular-nums; }
th:first-child, td:first-child { text-align:left; } th { color:var(--text-secondary); font-weight:600; }
.controls { display:flex; gap:16px; align-items:center; color:var(--text-secondary); margin:8px 0 12px; flex-wrap:wrap; }
select { font:inherit; }
.legend { display:flex; gap:14px; flex-wrap:wrap; font-size:12.5px; color:var(--text-secondary); margin:6px 0; align-items:center; }
.sw { display:inline-block; width:12px; height:12px; border-radius:2px; vertical-align:middle; margin-right:4px; border:1px solid var(--border); }
.card { background:var(--surface-1); border:1px solid var(--border); border-radius:8px; padding:10px 12px; margin-bottom:12px;
  display:grid; grid-template-columns:minmax(220px,340px) 1fr; gap:14px; }
.card header { grid-column:1/-1; font-size:13px; }
.poster { position:relative; width:100%; background:var(--grid); border-radius:4px; overflow:hidden; align-self:start; }
.poster img, .poster svg { position:absolute; inset:0; width:100%; height:100%; }
.poster rect { fill:rgba(42,120,214,.12); stroke:var(--hl); stroke-width:3; vector-effect:non-scaling-stroke; }
.cols { display:grid; grid-template-columns:repeat(3, minmax(140px,1fr)); gap:10px; align-content:start; }
.col h3 { font-size:12.5px; margin:0 0 4px; color:var(--text-secondary); font-weight:600; }
.col h3 b { color:var(--text-primary); font-variant-numeric:tabular-nums; }
.tile { display:flex; align-items:center; gap:6px; height:34px; padding:2px 4px; border-radius:5px; margin-bottom:3px;
  border:1px solid var(--border); cursor:default; font-size:12px; }
.tile .th { width:44px; height:28px; flex:none; background:#c8c8c8; border-radius:3px; display:flex; align-items:center; justify-content:center; overflow:hidden; }
.tile .th img { max-width:100%; max-height:100%; }
.tile .strip { width:4px; align-self:stretch; border-radius:2px; flex:none; }
.tile .lab { overflow:hidden; white-space:nowrap; text-overflow:ellipsis; color:var(--text-secondary); flex:1; }
.tile .off { font-variant-numeric:tabular-nums; color:var(--text-primary); font-weight:600; flex:none; }
.tile.hot { outline:2.5px solid var(--hl); outline-offset:-1px; }
.renders { grid-column:1/-1; display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:12px; border-top:1px solid var(--grid); padding-top:10px; }
.renders h3 { font-size:12.5px; margin:0 0 4px; color:var(--text-secondary); font-weight:600; }
.renders h3 b { color:var(--text-primary); }
.canvas { position:relative; width:100%; max-width:320px; overflow:hidden; border-radius:4px; background:#fff; border:1px solid var(--border); }
.canvas img { position:absolute; display:block; transform-origin:center center; }
.layer { font-size:11px; color:var(--muted); width:16px; text-align:right; flex:none; font-variant-numeric:tabular-nums; }
</style></head><body><div class="viz-root">
<h1>Stacking-order predictions: __SET__ set</h1>
<p>The models see a poster's elements in random order and rank them from bottom to top layer. Each card lists the elements
<b>top layer first</b>: the true stack, the content&nbsp;+&nbsp;geometry model, and the content-only model (positions and sizes hidden).
Tiles in the model columns are shaded by how many places they are off and marked ↑/↓ with the amount (↑ = predicted higher than it really is).
Hover a tile to highlight that element in every column and outline it on the poster. τ = Kendall's tau for that poster (1 = perfect order).
Under each card the poster is <b>redrawn from its element images</b> at their true positions, stacked in the true order and in each model's predicted order,
so you can see whether a wrong order is visible. "Visible mistakes" = overlapping pairs in the wrong order.
The redraw ignores effects such as blend modes or masks, so even the true-order version can differ slightly from the original.</p>
<h2>Whole __SET__ set: pairwise accuracy ("which of the two is on top")</h2>
<div id="tables"></div>
<div class="legend"><span>Type:</span>
 <span><i class="sw" style="background:var(--t-text)"></i>text</span><span><i class="sw" style="background:var(--t-image)"></i>image</span>
 <span><i class="sw" style="background:var(--t-shape)"></i>shape</span><span><i class="sw" style="background:var(--t-solid)"></i>solid colour</span>
 <span><i class="sw" style="background:var(--t-masked)"></i>masked image</span>
 <span style="margin-left:12px">Off by:</span><span><i class="sw" style="background:var(--e1)"></i>1</span>
 <span><i class="sw" style="background:var(--e2)"></i>2–3</span><span><i class="sw" style="background:var(--e3)"></i>4+</span></div>
<div class="controls"><label>Sort by <select id="sort">
 <option value="i">poster index</option><option value="worst">worst content+geometry τ first</option>
 <option value="best">best content+geometry τ first</option><option value="gap">geometry helps most first</option><option value="vis">most visible mistakes first</option></select></label></div>
<div id="cards"></div>
</div>
<script>
const R = __DATA__, SUM = __SUMMARY__;
const pct = v => (v * 100).toFixed(1) + '%';
const TYPE_VAR = {'text':'--t-text','image':'--t-image','shape':'--t-shape','solid colour':'--t-solid','masked image':'--t-masked'};
function table(title, rows) {
  return `<table><thead><tr><th>${title}</th><th>Pairs</th><th>Rule (type, then size)</th><th>Content only</th><th>Content + geometry</th></tr></thead><tbody>` +
    rows.map(r => `<tr><td>${r.label}</td><td>${r.n.toLocaleString()}</td><td>${pct(r.rule)}</td><td>${pct(r.content)}</td><td>${pct(r.full)}</td></tr>`).join('') + '</tbody></table>';
}
document.getElementById('tables').innerHTML =
  table('Pairs', [{label:'all pairs', n:SUM.n_pairs, ...SUM.overall}, ...SUM.by_overlap]) + table('Element types in the pair', SUM.by_pair);
const esc = s => s.replace(/&/g,'&amp;').replace(/</g,'&lt;');
function ranks(sc) { const o = sc.map((v, j) => j).sort((a, b) => sc[b] - sc[a]); const r = []; o.forEach((j, k) => r[j] = k); return [o, r]; }
function tile(r, ci, j, place, trueRank) {
  const e = r.elems[j], off = trueRank === null ? 0 : trueRank - place;
  const bg = !off ? 'var(--e0)' : Math.abs(off) === 1 ? 'var(--e1)' : Math.abs(off) <= 3 ? 'var(--e2)' : 'var(--e3)';
  const lab = e.type === 'text' && e.text ? `“${esc(e.text)}”` : e.type;
  return `<div class="tile" data-c="${ci}" data-j="${j}" style="background:${bg}"><span class="layer">${place + 1}</span>
    <i class="strip" style="background:var(${TYPE_VAR[e.type] || '--muted'})"></i><span class="th"><img loading="lazy" src="${e.thumb}" alt=""></span>
    <span class="lab" title="${lab}">${lab}</span>${off ? `<span class="off">${off > 0 ? '↑' : '↓'}${Math.abs(off)}</span>` : ''}</div>`;
}
function card(r, ci) {
  const n = r.elems.length, trueOrder = [...Array(n).keys()].reverse();   // slot n-1 is the top layer
  const trueRank = []; trueOrder.forEach((j, k) => trueRank[j] = k);
  const col = (title, order, tau) => `<div class="col"><h3>${title}${tau === null ? '' : ` · τ <b>${tau.toFixed(2)}</b>`}</h3>` +
    order.map((j, k) => tile(r, ci, j, k, tau === null ? null : trueRank[j])).join('') + '</div>';
  const [of_] = ranks(r.full), [oc] = ranks(r.content), [cw, ch] = r.canvas;
  const draw = (title, bottomFirst, mistakes) => `<div><h3>${title}${mistakes === null ? '' : ` · visible mistakes <b>${mistakes}</b> / ${r.n_overlap}`}</h3>
    <div class="canvas" style="aspect-ratio:${cw}/${ch}">` + bottomFirst.map(j => { const e = r.elems[j], [x, y, w, h] = e.box;
      return `<img loading="lazy" src="${e.layer}" alt="" style="left:${x / cw * 100}%;top:${y / ch * 100}%;width:${w / cw * 100}%;height:${h / ch * 100}%;` +
        `opacity:${e.opacity};transform:rotate(${e.angle}deg)">`; }).join('') + '</div></div>';
  const up = o => [...o].reverse();
  return `<article class="card" id="c${ci}"><header><b>__SET__ poster #${r.i}</b> · ${n} elements</header>
    <div class="poster" style="aspect-ratio:${cw}/${ch}"><img loading="lazy" src="${r.img}" alt="">
      <svg viewBox="0 0 ${cw * 1000} ${ch * 1000}" preserveAspectRatio="none"></svg></div>
    <div class="cols">${col('True stack', trueOrder, null)}${col('Content + geometry', of_, r.tau_full)}${col('Content only', oc, r.tau_content)}</div>
    <div class="renders">${draw('Redrawn: true order', [...Array(n).keys()], null)}${draw('Redrawn: content + geometry', up(of_), r.vis_full)}${draw('Redrawn: content only', up(oc), r.vis_content)}</div></article>`;
}
function render() {
  const key = document.getElementById('sort').value;
  const kf = {i: r => r.i, worst: r => r.tau_full, best: r => -r.tau_full, gap: r => r.tau_content - r.tau_full, vis: r => -r.vis_full}[key];
  const order = R.map((r, ci) => ci).sort((a, b) => kf(R[a]) - kf(R[b]));
  document.getElementById('cards').innerHTML = order.map(ci => card(R[ci], ci)).join('');
}
document.getElementById('cards').addEventListener('mouseover', ev => {
  const t = ev.target.closest('.tile'); if (!t) return;
  const ci = +t.dataset.c, j = +t.dataset.j, c = document.getElementById('c' + ci);
  c.querySelectorAll('.tile').forEach(x => x.classList.toggle('hot', +x.dataset.j === j));
  const [x, y, w, h] = R[ci].elems[j].box.map(v => v * 1000);
  c.querySelector('svg').innerHTML = `<rect x="${x}" y="${y}" width="${Math.max(w, 1)}" height="${Math.max(h, 1)}"/>`;
});
document.getElementById('cards').addEventListener('mouseout', ev => {
  const c = ev.target.closest('.card'); if (!c || c.contains(ev.relatedTarget)) return;
  c.querySelectorAll('.tile').forEach(x => x.classList.remove('hot')); c.querySelector('svg').innerHTML = '';
});
document.getElementById('sort').addEventListener('change', render);
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()

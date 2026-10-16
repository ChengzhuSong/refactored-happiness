#!/usr/bin/env python3
"""Scatter of per-poster text influence vs image influence.

x = mean influence of the poster's text elements, y = mean influence of its
image elements (pictures, backgrounds, or both - switchable in the page).
Influence comes from summarize_element_group_influence.py (position model).
Hover a dot to see the poster and its wireframe.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_attribute_influence_maskedattr import load_canvas_sizes  # noqa: E402
from scripts.analyze_element_group_influence import GROUPS, element_groups  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", default="evaluations/element_group_influence/pos_only_canvas/posters_labeled.csv")
    p.add_argument("--split", default="test_textae_tighttext")
    p.add_argument("--base-dir", default="data/crello")
    p.add_argument("--out", default="evaluations/element_group_influence/pos_only_canvas/influence_scatter.html")
    p.add_argument("--unit-note", default="1.0 = moves by the position model's average error (about 9% of the canvas width/height)")
    return p.parse_args()


def main():
    args = parse_args()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT / args.labels, index_col="poster_idx")
    n_bg, n_pic = d.n_background, d.n_picture
    d["infl_image"] = (d.infl_background.fillna(0) * n_bg + d.infl_picture.fillna(0) * n_pic) / (n_bg + n_pic)
    d.loc[(n_bg + n_pic) == 0, "infl_image"] = np.nan

    prefix = ROOT / args.base_dir / f"poster_input_{args.split}"
    x_all = np.load(f"{prefix}_X.npy", mmap_mode="r")
    mask_all = np.asarray(np.load(f"{prefix}_mask.npy"))
    font_all = np.asarray(np.load(f"{prefix}_font_idx.npy"))
    type_all = np.asarray(np.load(f"{prefix}_type_idx.npy"))
    fields = {f["name"]: f for f in json.loads(Path(f"{prefix}_schema.json").read_text())["fields"]}
    canvas_all = load_canvas_sizes(str(ROOT / args.base_dir), args.split, x_all.shape[0], coord_scale=1000.0)
    group, _ = element_groups(x_all, mask_all, font_all, type_all, canvas_all, fields)
    pos_s, pos_e = fields["pos"]["offset"]
    size_s, size_e = fields["size"]["offset"]

    stats = {}
    for key in ("image", "picture", "background"):
        sub = d[d.infl_text.notna() & d[f"infl_{key}"].notna()]
        rho = spearmanr(sub.infl_text, sub[f"infl_{key}"]).statistic
        stats[key] = {"n": int(len(sub)), "above": float((sub[f"infl_{key}"] > sub.infl_text).mean()), "rho": float(rho)}

    kind_map = {"photo/image": "photo", "solid color": "solid", "none": "none"}
    pts = []
    for idx, r in d[d.infl_text.notna()].iterrows():
        slots = np.flatnonzero(group[idx] >= 0)
        canvas = np.maximum(canvas_all[idx], 1e-9)
        xy = np.asarray(x_all[idx, slots, pos_s:pos_e], dtype=float) / canvas
        wh = np.asarray(x_all[idx, slots, size_s:size_e], dtype=float) / canvas
        boxes = [
            [GROUPS[int(g)], *[round(float(v), 4) for v in (*a, *b)]]
            for g, a, b in zip(group[idx, slots], xy, wh)
        ]
        val = lambda c: None if pd.isna(r[c]) else round(float(r[c]), 4)
        pts.append({
            "i": int(idx), "t": val("infl_text"), "image": val("infl_image"),
            "picture": val("infl_picture"), "background": val("infl_background"),
            "label": r.label, "bg": kind_map.get(r.background_kind, "other"),
            "a": round(float(canvas[0] / canvas[1]), 4), "b": boxes,
            "p": os.path.relpath(ROOT / args.base_dir / r.preview, out.parent),
            "c": str(r.category), "f": str(r.format),
        })
    page = PAGE.replace("__UNIT__", args.unit_note).replace("__DATA__", json.dumps(pts)).replace("__STATS__", json.dumps(stats))
    out.write_text(page, encoding="utf-8")
    for k, s in stats.items():
        print(f"{k}: n={s['n']}  share above diagonal={s['above']:.2f}  spearman(text, {k})={s['rho']:.2f}")
    print(f"Wrote {out}")


PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Text vs image influence</title>
<style>
.viz-root { color-scheme: light; --page:#f9f9f7; --surface-1:#fcfcfb; --text-primary:#0b0b0b; --text-secondary:#52514e;
  --muted:#898781; --grid:#e1e0d9; --axis:#c3c2b7; --border:rgba(11,11,11,.10);
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100; --other:#a8a7a1; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .viz-root { color-scheme: dark;
  --page:#0d0d0d; --surface-1:#1a1a19; --text-primary:#fff; --text-secondary:#c3c2b7; --grid:#2c2c2a; --axis:#383835;
  --border:rgba(255,255,255,.10); --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --other:#6b6a65; } }
:root[data-theme="dark"] .viz-root { color-scheme: dark; --page:#0d0d0d; --surface-1:#1a1a19; --text-primary:#fff;
  --text-secondary:#c3c2b7; --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,.10);
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --other:#6b6a65; }
body { margin:0; }
.viz-root { background:var(--page); color:var(--text-primary); min-height:100vh; padding:18px 22px;
  font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
h1 { font-size:19px; margin:0 0 4px; } p { color:var(--text-secondary); margin:3px 0; max-width:980px; }
.controls { display:flex; gap:18px; align-items:center; margin:10px 0; color:var(--text-secondary); flex-wrap:wrap; }
select { font:inherit; }
.legend { display:flex; gap:16px; flex-wrap:wrap; }
.legend span { display:inline-flex; align-items:center; gap:6px; cursor:pointer; }
.legend i { width:10px; height:10px; border-radius:50%; display:inline-block; }
.stat { color:var(--text-secondary); margin:4px 0 8px; }
.wrap { position:relative; background:var(--surface-1); border:1px solid var(--border); border-radius:8px; width:min(100%,900px); }
svg#plot { width:100%; display:block; }
#plot .gridl { stroke:var(--grid); stroke-width:1; }
#plot .axis { stroke:var(--axis); stroke-width:1; }
#plot .tick, #plot .albl { fill:var(--muted); font-size:12px; }
#plot .albl { fill:var(--text-secondary); font-size:13px; }
#plot .diag { stroke:var(--text-secondary); stroke-width:1.5; stroke-dasharray:6 4; }
#plot .diaglbl { fill:var(--text-secondary); font-size:12px; }
#plot circle { stroke:var(--surface-1); stroke-width:1; fill-opacity:.85; }
#plot circle.dim { opacity:.1; }
#tip { position:absolute; pointer-events:none; background:var(--surface-1); border:1px solid var(--border);
  border-radius:8px; padding:8px; box-shadow:0 4px 14px rgba(0,0,0,.18); display:none; font-size:12px; width:300px; }
#tip .pair { display:flex; gap:6px; } #tip .pair > div { flex:1; }
#tip .frame { position:relative; width:100%; background:#fff; border:1px solid var(--grid); }
#tip .frame img, #tip .frame svg { position:absolute; inset:0; width:100%; height:100%; }
#tip .cap { color:var(--muted); margin-top:2px; }
#tip .nums { font-variant-numeric:tabular-nums; margin:3px 0 5px; }
</style></head><body><div class="viz-root">
<h1>Text influence vs image influence, per poster</h1>
<p>Each dot is one test poster. <b>x</b> = how much the predicted text positions move, on average, when one of the poster's <b>text</b> elements is swapped;
<b>y</b> = the same for its <b>image</b> elements. __UNIT__. Both axes are log-scale.
Above the dashed line, images influence the text layout more than other texts do. Posters without the chosen image kind are not shown.</p>
<div class="controls">
 <label>y-axis <select id="ykey"><option value="image">pictures + backgrounds</option><option value="picture">pictures only</option><option value="background">backgrounds only</option></select></label>
 <label>Colour by <select id="colorby"><option value="none">nothing</option><option value="bg">background kind</option><option value="label">driven-type</option></select></label>
 <div class="legend" id="legend"></div>
</div>
<div class="stat" id="stat"></div>
<div class="wrap" id="wrap"><svg id="plot" viewBox="0 0 900 700" role="img" aria-label="Scatter of text influence against image influence"></svg><div id="tip"></div></div>
<script>
const P = __DATA__, STATS = __STATS__;
const SCHEMES = {
  none: {key: p => 'all', cats: [["all","posters","--s1"]]},
  bg: {key: p => p.bg, cats: [["photo","photo background","--s1"],["solid","solid-colour background","--s2"],["none","no background","--s3"],["other","other background","--other"]]},
  label: {key: p => p.label, cats: [["text","text-driven","--s1"],["background","background-driven","--s2"],["picture","picture-driven","--s3"],["shape","shape-driven","--other"]]},
};
const GROUP_COL = {text:"--s1", background:"--s2", picture:"--s3", shape:"--s4"};
const YNAME = {image:"image (pictures + backgrounds)", picture:"picture", background:"background"};
const svg=document.getElementById('plot'), tip=document.getElementById('tip'), wrap=document.getElementById('wrap');
const W=900, H=700, ML=64, MR=20, MT=16, MB=56, NS='http://www.w3.org/2000/svg';
const css = n => getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(n).trim();
const LO=Math.log10(0.05), HI=Math.log10(12);
const sx=v=>ML+(Math.log10(v)-LO)/(HI-LO)*(W-ML-MR), sy=v=>H-MB-(Math.log10(v)-LO)/(HI-LO)*(H-MT-MB);
function el(tag, attrs, parent=svg){ const e=document.createElementNS(NS,tag); for(const k in attrs) e.setAttribute(k,attrs[k]); parent.appendChild(e); return e; }
function axes(ykey){
  [0.05,0.1,0.2,0.5,1,2,5,10].forEach(v=>{
    el('line',{class:'gridl',x1:sx(v),x2:sx(v),y1:MT,y2:H-MB}); el('line',{class:'gridl',x1:ML,x2:W-MR,y1:sy(v),y2:sy(v)});
    el('text',{class:'tick',x:sx(v),y:H-MB+18,'text-anchor':'middle'}).textContent=v;
    el('text',{class:'tick',x:ML-8,y:sy(v)+4,'text-anchor':'end'}).textContent=v; });
  el('line',{class:'axis',x1:ML,x2:W-MR,y1:H-MB,y2:H-MB}); el('line',{class:'axis',x1:ML,x2:ML,y1:MT,y2:H-MB});
  el('line',{class:'diag',x1:sx(0.05),y1:sy(0.05),x2:sx(12),y2:sy(12)});
  el('text',{class:'diaglbl',x:sx(6),y:sy(6)-8,'text-anchor':'end'}).textContent='equal influence';
  el('text',{class:'albl',x:(ML+W-MR)/2,y:H-14,'text-anchor':'middle'}).textContent='mean influence of text elements (log)';
  const t=el('text',{class:'albl',x:18,y:(MT+H-MB)/2,'text-anchor':'middle',transform:`rotate(-90 18 ${(MT+H-MB)/2})`});
  t.textContent=`mean influence of ${YNAME[ykey]} elements (log)`;
}
let ykey='image', scheme='none', focus=null, circles=[];
function draw(){
  svg.innerHTML=''; axes(ykey);
  const s=STATS[ykey];
  document.getElementById('stat').textContent=`${s.n} posters shown · ${(s.above*100).toFixed(0)}% above the line · rank correlation between x and y: ${s.rho.toFixed(2)}`;
  circles = P.filter(p=>p[ykey]!==null).map(p=>{ const c=el('circle',{cx:sx(Math.max(p.t,0.05)),cy:sy(Math.max(p[ykey],0.05)),r:4}); c._p=p; hook(c); return c; });
  paint();
}
function paint(){
  const s=SCHEMES[scheme]; const col=Object.fromEntries(s.cats.map(([k,,v])=>[k,css(v)]));
  circles.forEach(c=>{ const k=s.key(c._p); c.setAttribute('fill',col[k]||css('--other')); c.classList.toggle('dim',focus!==null&&k!==focus); });
  const lg=document.getElementById('legend'); lg.innerHTML='';
  if(scheme==='none') return;
  s.cats.forEach(([k,name,v])=>{ const n=circles.filter(c=>s.key(c._p)===k).length; if(!n) return;
    const e=document.createElement('span'); e.style.opacity=(focus===null||focus===k)?1:.45;
    e.innerHTML=`<i style="background:${css(v)}"></i>${name} (${n})`; e.onclick=()=>{focus=focus===k?null:k; paint();}; lg.appendChild(e); });
}
function wire(p){
  const boxes=p.b.map(([g,x,y,w,h])=>`<rect x="${x*100}" y="${y*100}" width="${w*100}" height="${h*100}" fill="${css(GROUP_COL[g])}" fill-opacity="${g==='background'?0.18:0.55}" stroke="${css(GROUP_COL[g])}" stroke-width="0.6"/>`).join('');
  return `<svg viewBox="0 0 100 100" preserveAspectRatio="none">${boxes}</svg>`;
}
const f2=v=>v===null?'–':v.toFixed(2);
function hook(c){
  c.addEventListener('mouseenter',()=>{ const p=c._p; c.setAttribute('r',8);
    tip.innerHTML=`<b>#${p.i}</b> · ${p.label}-driven<div class="cap">${p.c} · ${p.f}</div>
      <div class="nums">text ${f2(p.t)} · picture ${f2(p.picture)} · background ${f2(p.background)}</div>
      <div class="pair"><div><div class="frame" style="aspect-ratio:${p.a}"><img src="${p.p}"></div><div class="cap">poster</div></div>
      <div><div class="frame" style="aspect-ratio:${p.a}">${wire(p)}</div><div class="cap">wireframe: blue text, orange bg, aqua picture, yellow shape</div></div></div>`;
    tip.style.display='block'; });
  c.addEventListener('mousemove',e=>{ const r=wrap.getBoundingClientRect(); let x=e.clientX-r.left+14, y=e.clientY-r.top+14;
    if(x+310>r.width) x-=330; tip.style.left=x+'px'; tip.style.top=Math.max(0,Math.min(y,r.height-280))+'px'; });
  c.addEventListener('mouseleave',()=>{ c.setAttribute('r',4); tip.style.display='none'; });
}
document.getElementById('ykey').onchange=e=>{ykey=e.target.value; focus=null; draw();};
document.getElementById('colorby').onchange=e=>{scheme=e.target.value; focus=null; paint();};
draw();
</script></div></body></html>"""


if __name__ == "__main__":
    main()

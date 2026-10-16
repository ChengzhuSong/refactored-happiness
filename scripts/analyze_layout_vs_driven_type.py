#!/usr/bin/env python3
"""Is a poster's driven-type explained by its layout, or only by which elements it has?

Uses the labels from summarize_element_group_influence.py. For every poster it
computes
  presence features - which element groups exist, their counts, background kind
  layout features   - arrangement measured from bounding boxes (hierarchy,
                      alignment, centering, balance, density, overlap, symmetry)
and asks:
  1. Can a classifier predict the driven-type from presence alone, and does
     adding layout features help? (5-fold CV, balanced accuracy)
  2. Among posters with the same element composition, which layout features
     differ between driven-types? (per-feature AUC)
  3. A t-SNE map of the layout features, coloured by driven-type, with a
     wireframe of each poster on hover.
Shape-driven posters are excluded (their label is unstable).
"""
import argparse
import html
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_attribute_influence_maskedattr import load_canvas_sizes  # noqa: E402
from scripts.analyze_element_group_influence import GROUPS, element_groups  # noqa: E402

LABELS = ["text", "background", "picture"]
GRID = 48
ALIGN_TOL = 0.01

LAYOUT_DESCRIPTIONS = {
    "canvas_aspect_log": "canvas shape (log width/height)",
    "fg_coverage": "share of canvas covered by non-background elements",
    "text_coverage": "share of canvas covered by text",
    "picture_coverage": "share of canvas covered by pictures",
    "shape_coverage": "share of canvas covered by shapes",
    "largest_fg_area": "area of the largest non-background element",
    "headline_share": "largest text's share of total text area",
    "text_height_ratio": "largest / median text height (log)",
    "text_height_cv": "variation in text heights",
    "align_left": "share of text pairs sharing a left edge",
    "align_center": "share of text pairs sharing a horizontal center",
    "align_right": "share of text pairs sharing a right edge",
    "text_offcenter_x": "how far texts sit from the horizontal center",
    "text_center_y": "vertical position of the text (0 top, 1 bottom)",
    "text_block_w": "width of the area spanned by all texts",
    "text_block_h": "height of the area spanned by all texts",
    "balance_dx": "horizontal off-balance of visual weight",
    "balance_dy": "vertical off-balance of visual weight",
    "text_on_picture": "share of text area on top of a picture",
    "text_on_shape": "share of text area on top of a shape",
    "symmetry_lr": "left-right mirror symmetry of the layout",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", default="evaluations/element_group_influence/pos_only/posters_labeled.csv")
    p.add_argument("--split", default="test_textae_tighttext")
    p.add_argument("--base-dir", default="data/crello")
    p.add_argument("--out-dir", default="evaluations/element_group_influence/pos_only/layout_analysis")
    p.add_argument("--seed", type=int, default=20261015)
    return p.parse_args()


def raster(boxes):
    grid = np.zeros((GRID, GRID), dtype=bool)
    for x, y, w, h in boxes:
        x0, y0 = int(np.floor(max(x, 0) * GRID)), int(np.floor(max(y, 0) * GRID))
        x1, y1 = int(np.ceil(min(x + w, 1) * GRID)), int(np.ceil(min(y + h, 1) * GRID))
        if x1 > x0 and y1 > y0:
            grid[y0:y1, x0:x1] = True
    return grid


def pair_share(values):
    if len(values) < 2:
        return np.nan
    v = np.asarray(values)
    d = np.abs(v[:, None] - v[None, :])[np.triu_indices(len(v), 1)]
    return float((d <= ALIGN_TOL).mean())


def poster_features(boxes, groups):
    """boxes: (n, 4) canvas-normalized x, y, w, h; groups: (n,) group indices."""
    def sel(name):
        return boxes[groups == GROUPS.index(name)]

    text, pic, shape = sel("text"), sel("picture"), sel("shape")
    fg = boxes[groups != GROUPS.index("background")]
    area = lambda b: np.clip(b[:, 2], 0, 1) * np.clip(b[:, 3], 0, 1)
    f = {}
    fg_r, text_r, pic_r, shape_r = raster(fg), raster(text), raster(pic), raster(shape)
    f["fg_coverage"] = fg_r.mean()
    f["text_coverage"] = text_r.mean()
    f["picture_coverage"] = pic_r.mean()
    f["shape_coverage"] = shape_r.mean()
    f["largest_fg_area"] = float(area(fg).max()) if len(fg) else 0.0
    ta = area(text)
    th = np.clip(text[:, 3], 1e-4, None)
    f["headline_share"] = float(ta.max() / ta.sum()) if len(text) and ta.sum() > 0 else np.nan
    f["text_height_ratio"] = float(np.log(th.max() / np.median(th))) if len(text) else np.nan
    f["text_height_cv"] = float(th.std() / th.mean()) if len(text) >= 2 else np.nan
    f["align_left"] = pair_share(text[:, 0])
    f["align_center"] = pair_share(text[:, 0] + text[:, 2] / 2)
    f["align_right"] = pair_share(text[:, 0] + text[:, 2])
    if len(text):
        w = np.clip(ta, 1e-6, None)
        cx = text[:, 0] + text[:, 2] / 2
        cy = text[:, 1] + text[:, 3] / 2
        f["text_offcenter_x"] = float(np.average(np.abs(cx - 0.5), weights=w))
        f["text_center_y"] = float(np.average(cy, weights=w))
        f["text_block_w"] = float(min((text[:, 0] + text[:, 2]).max(), 1) - max(text[:, 0].min(), 0))
        f["text_block_h"] = float(min((text[:, 1] + text[:, 3]).max(), 1) - max(text[:, 1].min(), 0))
    else:
        for k in ("text_offcenter_x", "text_center_y", "text_block_w", "text_block_h"):
            f[k] = np.nan
    if fg_r.any():
        ys, xs = np.nonzero(fg_r)
        f["balance_dx"] = float(abs((xs.mean() + 0.5) / GRID - 0.5))
        f["balance_dy"] = float((ys.mean() + 0.5) / GRID - 0.5)
        mirrored = fg_r[:, ::-1]
        f["symmetry_lr"] = float((fg_r & mirrored).sum() / (fg_r | mirrored).sum())
    else:
        f["balance_dx"] = f["balance_dy"] = f["symmetry_lr"] = np.nan
    text_cells = text_r.sum()
    f["text_on_picture"] = float((text_r & pic_r).sum() / text_cells) if text_cells else np.nan
    f["text_on_shape"] = float((text_r & shape_r).sum() / text_cells) if text_cells else np.nan
    return f


def cv_scores(X, y, seed, importance=False):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    bacc, f1, imps = [], [], []
    for train, test in skf.split(X, y):
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=4,
                                             class_weight="balanced", random_state=seed)
        clf.fit(X.iloc[train], y[train])
        pred = clf.predict(X.iloc[test])
        bacc.append(balanced_accuracy_score(y[test], pred))
        f1.append(f1_score(y[test], pred, average="macro"))
        if importance:
            r = permutation_importance(clf, X.iloc[test], y[test], scoring="balanced_accuracy",
                                       n_repeats=5, random_state=seed)
            imps.append(r.importances_mean)
    out = {"bacc": np.mean(bacc), "bacc_sd": np.std(bacc), "f1": np.mean(f1)}
    if importance:
        out["importance"] = pd.Series(np.mean(imps, axis=0), index=X.columns)
    return out


def feature_auc(df, a, b, cols):
    sub = df[df.label.isin([a, b])]
    y = (sub.label == a).to_numpy()
    rows = []
    for c in cols:
        v = sub[c].to_numpy(dtype=float)
        ok = np.isfinite(v)
        if ok.sum() < 20 or len(set(y[ok])) < 2:
            continue
        rows.append({
            "feature": c,
            "auc": roc_auc_score(y[ok], v[ok]),
            f"median_{a}": float(np.median(v[ok & y])),
            f"median_{b}": float(np.median(v[ok & ~y])),
        })
    out = pd.DataFrame(rows)
    out["strength"] = (out.auc - 0.5).abs()
    return out.sort_values("strength", ascending=False)


def main():
    args = parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(ROOT / args.labels, index_col="poster_idx")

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

    rows, wires = [], {}
    for poster_idx in labels.index:
        slots = np.flatnonzero(group[poster_idx] >= 0)
        canvas = np.maximum(canvas_all[poster_idx], 1e-9)
        xy = np.asarray(x_all[poster_idx, slots, pos_s:pos_e], dtype=float) / canvas
        wh = np.asarray(x_all[poster_idx, slots, size_s:size_e], dtype=float) / canvas
        boxes = np.concatenate([xy, wh], axis=1)
        g = group[poster_idx, slots]
        feats = poster_features(boxes, g)
        feats["canvas_aspect_log"] = float(np.log(canvas[0] / canvas[1]))
        feats["poster_idx"] = poster_idx
        rows.append(feats)
        wires[poster_idx] = (float(canvas[0] / canvas[1]), [
            (GROUPS[int(gi)], *[round(float(v), 4) for v in b]) for gi, b in zip(g, boxes)
        ])
    layout = pd.DataFrame(rows).set_index("poster_idx")
    layout_cols = list(LAYOUT_DESCRIPTIONS)
    # these are zero exactly when a group is absent, so they partly encode presence
    arrangement_cols = [c for c in layout_cols if c not in ("picture_coverage", "shape_coverage")]

    presence = pd.DataFrame(index=labels.index)
    for g in GROUPS:
        presence[f"n_{g}"] = labels[f"n_{g}"]
    for kind in ("photo/image", "solid color", "vector shape", "masked image", "none"):
        presence[f"bg_{kind}"] = (labels.background_kind == kind).astype(int)
    presence_cols = list(presence.columns)

    df = labels[["label", "background_kind", "preview", "category", "format"]].join(presence).join(layout)
    df = df[df.label.isin(LABELS)].copy()
    df.to_csv(out_dir / "poster_layout_features.csv")
    y = df.label.to_numpy()

    # 1. classifiers
    res_p = cv_scores(df[presence_cols], y, args.seed)
    res_l = cv_scores(df[arrangement_cols], y, args.seed)
    res_b = cv_scores(df[presence_cols + layout_cols], y, args.seed, importance=True)
    imp = res_b["importance"].sort_values(ascending=False)
    imp = imp[imp.index.isin(layout_cols)]

    # 2. same composition: photo background + text, no picture
    same = df[(df.background_kind == "photo/image") & (df.n_picture == 0) & (df.n_text >= 1)]
    same_bt = same[same.label.isin(["background", "text"])]
    auc_bt = feature_auc(same_bt, "background", "text", layout_cols)
    res_same_p = cv_scores(same_bt[presence_cols], same_bt.label.to_numpy(), args.seed)
    res_same_b = cv_scores(same_bt[presence_cols + layout_cols], same_bt.label.to_numpy(), args.seed)
    # no background + picture + text
    same2 = df[(df.background_kind == "none") & (df.n_picture >= 1)]
    same_pt = same2[same2.label.isin(["picture", "text"])]
    auc_pt = feature_auc(same_pt, "picture", "text", layout_cols)
    auc_bt.to_csv(out_dir / "auc_background_vs_text_photo_bg.csv", index=False)
    auc_pt.to_csv(out_dir / "auc_picture_vs_text_no_bg.csv", index=False)

    # 3. t-SNE on layout features only
    Z = df[arrangement_cols].copy()
    Z = Z.fillna(Z.median())
    Z = (Z - Z.mean()) / Z.std().replace(0, 1)
    emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=args.seed).fit_transform(Z.to_numpy())
    df["tsne_x"], df["tsne_y"] = emb[:, 0], emb[:, 1]
    df[["label", "background_kind", "tsne_x", "tsne_y"]].to_csv(out_dir / "tsne_layout.csv")

    # ---------- markdown ----------
    counts = df.label.value_counts()
    L = ["# Driven-type vs. layout (position-only labels)", ""]
    L.append(f"{len(df)} posters (shape-driven excluded): " + ", ".join(f"{k} {counts.get(k, 0)}" for k in LABELS) + ".")
    L.append("Classifier: gradient-boosted trees, 5-fold cross-validation, balanced accuracy (chance = 0.33 for three classes, 0.50 for two).\n")
    L.append("## 1. Can the driven-type be predicted?\n")
    L.append("| Features | Balanced accuracy | Macro F1 |")
    L.append("|---|---:|---:|")
    for name, r in (("Presence only (which groups, counts, background kind)", res_p),
                    ("Arrangement only (layout minus picture/shape coverage)", res_l),
                    ("Presence + layout", res_b)):
        L.append(f"| {name} | {r['bacc']:.3f} ± {r['bacc_sd']:.3f} | {r['f1']:.3f} |")
    L.append("\nLayout features that matter most when added to presence (drop in balanced accuracy when shuffled):\n")
    L.append("| Layout feature | Meaning | Importance |")
    L.append("|---|---|---:|")
    for k, v in imp.head(8).items():
        L.append(f"| {k} | {LAYOUT_DESCRIPTIONS[k]} | {v:.3f} |")
    L.append("\n## 2. Same element composition, different driven-type\n")
    L.append(f"### Photo background + text, no picture: background-driven ({(same_bt.label == 'background').sum()}) vs text-driven ({(same_bt.label == 'text').sum()})\n")
    L.append(f"Classifier: presence only {res_same_p['bacc']:.3f}, presence + layout {res_same_b['bacc']:.3f} (chance 0.50).\n")
    L.append("AUC: 0.5 = no difference; above 0.5 = higher in background-driven posters; below 0.5 = higher in text-driven.\n")
    L.append("| Feature | Meaning | AUC | Median, background-driven | Median, text-driven |")
    L.append("|---|---|---:|---:|---:|")
    for _, r in auc_bt.head(8).iterrows():
        L.append(f"| {r.feature} | {LAYOUT_DESCRIPTIONS[r.feature]} | {r.auc:.2f} | {r.median_background:.3f} | {r.median_text:.3f} |")
    L.append(f"\n### No background + picture: picture-driven ({(same_pt.label == 'picture').sum()}) vs text-driven ({(same_pt.label == 'text').sum()})\n")
    L.append("| Feature | Meaning | AUC | Median, picture-driven | Median, text-driven |")
    L.append("|---|---|---:|---:|---:|")
    for _, r in auc_pt.head(8).iterrows():
        L.append(f"| {r.feature} | {LAYOUT_DESCRIPTIONS[r.feature]} | {r.auc:.2f} | {r.median_picture:.3f} | {r.median_text:.3f} |")
    L.append("\n## 3. t-SNE of layout features\n")
    L.append("See tsne.html. Built from arrangement features only (no counts, no background kind, no picture/shape coverage), so it does not directly encode which groups a poster contains. Fully removing presence is impossible: e.g. text_on_picture is undefined without a picture. Distances between clusters and cluster sizes in t-SNE are not meaningful.")
    (out_dir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    write_tsne_page(out_dir, df, wires, args)
    print("\n".join(L))


def write_tsne_page(out_dir, df, wires, args):
    pts = []
    for idx, r in df.iterrows():
        aspect, boxes = wires[idx]
        pts.append({
            "i": int(idx), "x": round(float(r.tsne_x), 3), "y": round(float(r.tsne_y), 3),
            "label": r.label, "bg": r.background_kind, "pic": int(r.n_picture > 0),
            "a": round(aspect, 4), "b": boxes,
            "p": os.path.relpath(ROOT / args.base_dir / r.preview, out_dir),
            "c": str(r.category), "f": str(r.format),
        })
    data = json.dumps(pts)
    page = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Layout t-SNE</title>
<style>
.viz-root { color-scheme: light; --page:#f9f9f7; --surface-1:#fcfcfb; --text-primary:#0b0b0b; --text-secondary:#52514e;
  --muted:#898781; --grid:#e1e0d9; --border:rgba(11,11,11,.10);
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100; --s5:#e87ba4; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .viz-root { color-scheme: dark;
  --page:#0d0d0d; --surface-1:#1a1a19; --text-primary:#fff; --text-secondary:#c3c2b7; --grid:#2c2c2a; --border:rgba(255,255,255,.10);
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --s5:#d55181; } }
:root[data-theme="dark"] .viz-root { color-scheme: dark; --page:#0d0d0d; --surface-1:#1a1a19; --text-primary:#fff;
  --text-secondary:#c3c2b7; --grid:#2c2c2a; --border:rgba(255,255,255,.10);
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --s5:#d55181; }
body { margin:0; }
.viz-root { background:var(--page); color:var(--text-primary); min-height:100vh; padding:18px 22px;
  font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
h1 { font-size:19px; margin:0 0 4px; } p { color:var(--text-secondary); margin:3px 0; max-width:980px; }
.controls { display:flex; gap:18px; align-items:center; margin:10px 0; color:var(--text-secondary); flex-wrap:wrap; }
.legend { display:flex; gap:16px; flex-wrap:wrap; }
.legend span { display:inline-flex; align-items:center; gap:6px; }
.legend i { width:10px; height:10px; border-radius:50%; display:inline-block; }
.wrap { position:relative; background:var(--surface-1); border:1px solid var(--border); border-radius:8px; width:min(100%,980px); }
svg#plot { width:100%; display:block; }
#plot circle { stroke:var(--surface-1); stroke-width:1; }
#plot circle.dim { opacity:.12; }
#tip { position:absolute; pointer-events:none; background:var(--surface-1); border:1px solid var(--border);
  border-radius:8px; padding:8px; box-shadow:0 4px 14px rgba(0,0,0,.18); display:none; font-size:12px; width:300px; }
#tip .pair { display:flex; gap:6px; } #tip .pair > div { flex:1; }
#tip .frame { position:relative; width:100%; background:#fff; border:1px solid var(--grid); }
#tip .frame img { position:absolute; inset:0; width:100%; height:100%; }
#tip .frame svg { position:absolute; inset:0; width:100%; height:100%; }
#tip .cap { color:var(--muted); margin-top:2px; }
</style></head><body><div class="viz-root">
<h1>t-SNE of poster layouts</h1>
<p>Each dot is one test poster, placed by its <b>arrangement features only</b> (hierarchy, alignment, centering, balance, density, overlap, symmetry). Counts, background kind and picture/shape coverage are left out, though arrangement can still hint at which groups exist.
Nearby dots have similar layouts. Distances between clusters and cluster sizes do not mean anything in t-SNE.
Hover a dot to see the poster and its wireframe (blue text, orange background, aqua picture, yellow shape). Click a legend entry to highlight it.</p>
<div class="controls"><label>Colour by <select id="colorby">
<option value="label">driven-type</option><option value="bg">background kind</option><option value="pic">has a picture</option></select></label>
<div class="legend" id="legend"></div></div>
<div class="wrap" id="wrap"><svg id="plot" viewBox="0 0 980 720" role="img" aria-label="t-SNE scatter of poster layouts"></svg><div id="tip"></div></div>
<script>
const P = __DATA__;
const SCHEMES = {
  label: {key: p => p.label, cats: [["text","text-driven","--s1"],["background","background-driven","--s2"],["picture","picture-driven","--s3"]]},
  bg: {key: p => p.bg, cats: [["photo/image","photo background","--s1"],["solid color","solid colour","--s2"],["none","no background","--s3"],["vector shape","shape background","--s4"],["masked image","masked image","--s5"]]},
  pic: {key: p => String(p.pic), cats: [["1","has a picture","--s1"],["0","no picture","--s2"]]},
};
const GROUP_COL = {text:"--s1", background:"--s2", picture:"--s3", shape:"--s4"};
const svg = document.getElementById('plot'), tip = document.getElementById('tip'), wrap = document.getElementById('wrap');
const W=980, H=720, M=16;
const xs=P.map(p=>p.x), ys=P.map(p=>p.y);
const x0=Math.min(...xs), x1=Math.max(...xs), y0=Math.min(...ys), y1=Math.max(...ys);
const sx=v=>M+(v-x0)/(x1-x0)*(W-2*M), sy=v=>M+(v-y0)/(y1-y0)*(H-2*M);
const NS='http://www.w3.org/2000/svg';
const css = n => getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(n).trim();
const circles = P.map(p => { const c=document.createElementNS(NS,'circle'); c.setAttribute('cx',sx(p.x)); c.setAttribute('cy',sy(p.y)); c.setAttribute('r',4.5); svg.appendChild(c); c._p=p; return c; });
let scheme='label', focus=null;
function paint(){
  const s=SCHEMES[scheme]; const col=Object.fromEntries(s.cats.map(([k,,v])=>[k,css(v)]));
  circles.forEach(c=>{ const k=s.key(c._p); c.setAttribute('fill', col[k]||css('--muted')); c.classList.toggle('dim', focus!==null && k!==focus); });
  const lg=document.getElementById('legend'); lg.innerHTML='';
  s.cats.forEach(([k,name,v])=>{ const n=P.filter(p=>s.key(p)===k).length; if(!n) return;
    const e=document.createElement('span'); e.style.cursor='pointer'; e.style.opacity=(focus===null||focus===k)?1:.45;
    e.innerHTML=`<i style="background:${css(v)}"></i>${name} (${n})`; e.onclick=()=>{focus=focus===k?null:k; paint();}; lg.appendChild(e); });
}
document.getElementById('colorby').onchange=e=>{scheme=e.target.value; focus=null; paint();};
function wire(p){
  const boxes=p.b.map(([g,x,y,w,h])=>`<rect x="${x*100}" y="${y*100}" width="${w*100}" height="${h*100}" fill="${css(GROUP_COL[g])}" fill-opacity="${g==='background'?0.18:0.55}" stroke="${css(GROUP_COL[g])}" stroke-width="0.6"/>`).join('');
  return `<svg viewBox="0 0 100 100" preserveAspectRatio="none">${boxes}</svg>`;
}
const LBL={text:'text-driven',background:'background-driven',picture:'picture-driven'};
circles.forEach(c=>{
  c.addEventListener('mouseenter',()=>{ const p=c._p; c.setAttribute('r',8);
    tip.innerHTML=`<b>#${p.i}</b> · ${LBL[p.label]}<div class="cap">${p.c} · ${p.f} · background: ${p.bg}</div>
      <div class="pair"><div><div class="frame" style="aspect-ratio:${p.a}"><img src="${p.p}"></div><div class="cap">poster</div></div>
      <div><div class="frame" style="aspect-ratio:${p.a}">${wire(p)}</div><div class="cap">wireframe</div></div></div>`;
    tip.style.display='block'; });
  c.addEventListener('mousemove',e=>{ const r=wrap.getBoundingClientRect(); let x=e.clientX-r.left+14, y=e.clientY-r.top+14;
    if(x+310>r.width) x-=330; tip.style.left=x+'px'; tip.style.top=Math.max(0,Math.min(y,r.height-260))+'px'; });
  c.addEventListener('mouseleave',()=>{ c.setAttribute('r',4.5); tip.style.display='none'; });
});
paint();
</script></div></body></html>"""
    (out_dir / "tsne.html").write_text(page.replace("__DATA__", data), encoding="utf-8")


if __name__ == "__main__":
    main()

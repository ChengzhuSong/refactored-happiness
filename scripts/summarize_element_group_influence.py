#!/usr/bin/env python3
"""Label posters as text-, background-, picture- or shape-driven and compare them.

Reads the size and position outputs of analyze_element_group_influence.py.
Effects are divided by each model's mean error so the two models can be
averaged. An element's influence is its mean effect over all text targets;
a group's influence is the mean over its elements (so element counts do not
decide the label); the poster label is the group with the highest influence.
Writes per-poster CSV, a markdown summary and an HTML gallery.
"""
import argparse
import html
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["text", "background", "picture", "shape"]
HF_INFO = Path.home() / ".cache/huggingface/datasets/cyberagent___crello"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--in-dir", default="evaluations/element_group_influence")
    p.add_argument("--split", default="test_textae_tighttext")
    p.add_argument("--base-dir", default="data/crello")
    p.add_argument("--elements-file", default="data/crello/crello_test_elements_per_image_textae_tighttext.parquet")
    p.add_argument("--gallery-per-label", type=int, default=12)
    p.add_argument("--models", default="size,pos", help="Comma-separated: size, pos, or both")
    p.add_argument("--out-dir", default=None, help="Defaults to --in-dir")
    p.add_argument("--units", choices=["raw", "canvas"], default="raw",
                   help="raw = coordinate units (pixels/1000); canvas = share of canvas width/height")
    return p.parse_args()


def label_names():
    infos = sorted(HF_INFO.rglob("dataset_info.json")) if HF_INFO.exists() else []
    if not infos:
        return {}
    features = json.loads(infos[0].read_text())["features"]

    def names(x):
        if isinstance(x, dict):
            if "names" in x:
                return x["names"]
            if "feature" in x:
                return names(x["feature"])
        if isinstance(x, list) and x:
            return names(x[0])
        return None

    return {k: names(features.get(k)) for k in ("category", "format", "industries")}


def decode(code, names):
    try:
        i = int(code)
    except (TypeError, ValueError):
        return str(code)
    return names[i] if names and 0 <= i < len(names) else str(i)


def poster_labels(df, effect_col, err_col):
    df = df.copy()
    for attr in df.mask_attr.unique():
        sel = df.mask_attr == attr
        scale = df.loc[sel].drop_duplicates(["poster_idx", "target_slot"])[err_col].mean()
        df.loc[sel, "norm"] = df.loc[sel, effect_col] / scale
    elem = (
        df.groupby(["poster_idx", "source_slot", "source_group", "mask_attr"]).norm.mean()
        .unstack("mask_attr").mean(axis=1).rename("influence").reset_index()
    )
    grp = elem.groupby(["poster_idx", "source_group"]).influence.mean().unstack("source_group")
    grp = grp.reindex(columns=GROUPS)
    label = grp.idxmax(axis=1).rename("label")
    share = grp.div(grp.sum(axis=1), axis=0).add_prefix("share_")
    return elem, grp.add_prefix("infl_"), label, share


def main():
    args = parse_args()
    in_dir = ROOT / args.in_dir
    out_dir = ROOT / args.out_dir if args.out_dir else in_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    attrs = [a.strip() for a in args.models.split(",") if a.strip()]
    model_desc = {
        ("pos",): "the position model only",
        ("size",): "the size model only",
    }.get(tuple(attrs), "divided by each model's mean error, averaged over the size and position models")
    frames = []
    for attr in attrs:
        matches = list(in_dir.glob(f"element_group_influence_{attr}_{args.split}_n*_seed*.csv"))
        if not matches:
            raise FileNotFoundError(f"No {attr} results in {in_dir}")
        path = max(matches, key=lambda m: int(m.stem.rsplit("_n", 1)[1].split("_")[0]))
        print(f"{attr}: {path.name}")
        frame = pd.read_csv(path)
        frame["mask_attr"] = attr
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)

    sfx = "_canvas" if args.units == "canvas" else ""
    err_col = f"base_abs_error{sfx}"
    elem, infl, label, share = poster_labels(df, f"swap_effect{sfx}", err_col)
    _, infl_rm, label_rm, _ = poster_labels(df, f"remove_effect{sfx}", err_col)
    posters = pd.concat([infl, share, label, label_rm.rename("label_remove")], axis=1)

    names = label_names()
    meta = pd.read_parquet(
        ROOT / args.elements_file,
        columns=["poster_id", "element_index", "image_pos", "category", "format", "industries",
                 "canvas_width", "canvas_height", "preview", "type"],
    )
    meta["poster_id"] = meta["poster_id"].astype(str)
    first = meta.drop_duplicates("poster_id").set_index("poster_id")
    ids = df.drop_duplicates("poster_idx").set_index("poster_idx").poster_id.astype(str)
    posters["poster_id"] = ids
    info = first.loc[posters.poster_id]
    posters["category"] = [decode(c, names.get("category")) for c in info.category]
    posters["format"] = [decode(c, names.get("format")) for c in info.format]
    posters["canvas_aspect"] = (
        pd.to_numeric(info.canvas_width, errors="coerce").values
        / pd.to_numeric(info.canvas_height, errors="coerce").values
    )
    posters["preview"] = info.preview.values
    group = load_groups(args)
    idx = posters.index.to_numpy()
    for gi, g in enumerate(GROUPS):
        posters[f"n_{g}"] = (group[idx] == gi).sum(axis=1)
    posters["n_elements"] = posters[[f"n_{g}" for g in GROUPS]].sum(axis=1)
    bg_rows = df[df.source_group == "background"].drop_duplicates(["poster_idx", "source_slot"])
    bg_kind = bg_rows.groupby("poster_idx").source_type.first().map(
        {0: "vector shape", 2: "photo/image", 3: "solid color", 4: "masked image"}
    )
    posters["background_kind"] = bg_kind.reindex(posters.index).fillna("none")
    err = df.drop_duplicates(["poster_idx", "target_slot", "mask_attr"]).groupby(["poster_idx", "mask_attr"])[err_col].mean().unstack()
    for attr in attrs:
        scale = df[df.mask_attr == attr].drop_duplicates(["poster_idx", "target_slot"])[err_col].mean()
        posters[f"rel_error_{attr}"] = err[attr] / scale
    posters.index.name = "poster_idx"
    out_csv = out_dir / "posters_labeled.csv"
    posters.to_csv(out_csv)

    # ---------- markdown summary ----------
    n = len(posters)
    lines = [f"# Element-group influence: {n} test posters", ""]
    lines.append("Influence = how much text predictions move when one element is swapped for a random element of the same group "
                 f"from another poster ({model_desc}; movement measured {'as a share of canvas width/height' if args.units == 'canvas' else 'in coordinate units'}). "
                 "Group influence = mean over that group's elements; label = group with the highest influence.\n")
    lines.append("## Label counts\n")
    lines.append("| Label | Posters | Share | Same label with removal instead of swap |")
    lines.append("|---|---:|---:|---:|")
    for g in GROUPS:
        sel = posters.label == g
        agree = (posters.loc[sel, "label_remove"] == g).mean() if sel.any() else np.nan
        lines.append(f"| {g}-driven | {sel.sum()} | {sel.mean():.0%} | {agree:.0%} |")
    lines.append(f"\nOverall swap-vs-removal label agreement: {(posters.label == posters.label_remove).mean():.0%}\n")
    lines.append("## Mean influence per element, by group (all posters where the group is present)\n")
    lines.append("| Group | Swap | Remove | Posters with group |")
    lines.append("|---|---:|---:|---:|")
    for g in GROUPS:
        lines.append(f"| {g} | {infl[f'infl_{g}'].mean():.3f} | {infl_rm[f'infl_{g}'].mean():.3f} | {infl[f'infl_{g}'].notna().sum()} |")
    lines.append("\n## What each poster type looks like\n")
    lines.append("| | " + " | ".join(f"{g}-driven" for g in GROUPS) + " |")
    lines.append("|---|" + "---:|" * len(GROUPS))

    def row(name, fn):
        vals = []
        for g in GROUPS:
            sub = posters[posters.label == g]
            vals.append(fn(sub) if len(sub) else "–")
        lines.append(f"| {name} | " + " | ".join(vals) + " |")

    row("Posters", lambda s: str(len(s)))
    row("Elements (mean)", lambda s: f"{s.n_elements.mean():.1f}")
    for g in GROUPS:
        row(f"{g} elements (mean)", lambda s, g=g: f"{s[f'n_{g}'].mean():.1f}")
    for kind in ("photo/image", "solid color", "vector shape", "none"):
        row(f"Background: {kind}", lambda s, k=kind: f"{(s.background_kind == k).mean():.0%}")
    row("Canvas width/height (median)", lambda s: f"{s.canvas_aspect.median():.2f}")
    if "size" in attrs:
        row("Relative error, size model", lambda s: f"{s.rel_error_size.mean():.2f}")
    if "pos" in attrs:
        row("Relative error, position model", lambda s: f"{s.rel_error_pos.mean():.2f}")
    row("Top categories", lambda s: ", ".join(f"{k} ({v})" for k, v in s.category.value_counts().head(3).items()))
    row("Top formats", lambda s: ", ".join(f"{k} ({v})" for k, v in s.format.value_counts().head(3).items()))
    lines.append("\nRelative error = the model's error on that poster's texts divided by its mean error over all sampled posters (1.0 = average).\n")
    lines.append("## Label share by category (categories with at least 8 posters)\n")
    ct = pd.crosstab(posters.category, posters.label).reindex(columns=GROUPS, fill_value=0)
    ct = ct[ct.sum(axis=1) >= 8]
    lines.append("| Category | Posters | " + " | ".join(GROUPS) + " |")
    lines.append("|---|---:|" + "---:|" * len(GROUPS))
    for cat, r in ct.sort_values(by="text", ascending=False).iterrows():
        tot = r.sum()
        lines.append(f"| {cat} | {tot} | " + " | ".join(f"{r[g] / tot:.0%}" for g in GROUPS) + " |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_gallery(args, out_dir, posters, elem, lines)
    print(f"Wrote {out_csv}, {out_dir / 'summary.md'}, {out_dir / 'index.html'}")


def load_groups(args):
    import sys

    sys.path.insert(0, str(ROOT))
    from scripts.analyze_attribute_influence_maskedattr import load_canvas_sizes
    from scripts.analyze_element_group_influence import element_groups

    prefix = ROOT / args.base_dir / f"poster_input_{args.split}"
    x_all = np.load(f"{prefix}_X.npy", mmap_mode="r")
    fields = {f["name"]: f for f in json.loads(Path(f"{prefix}_schema.json").read_text())["fields"]}
    canvas_all = load_canvas_sizes(str(ROOT / args.base_dir), args.split, x_all.shape[0], coord_scale=1000.0)
    group, _ = element_groups(
        x_all,
        np.asarray(np.load(f"{prefix}_mask.npy")),
        np.asarray(np.load(f"{prefix}_font_idx.npy")),
        np.asarray(np.load(f"{prefix}_type_idx.npy")),
        canvas_all,
        fields,
    )
    return group


def md_tables_to_html(lines):
    out, table = [], []

    def flush():
        if not table:
            return
        rows = [r.strip().strip("|").split("|") for r in table if not set(r.replace("|", "").strip()) <= set("-: ")]
        head, body = rows[0], rows[1:]
        out.append(
            "<table><thead><tr>" + "".join(f"<th>{html.escape(c.strip())}</th>" for c in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{html.escape(c.strip())}</td>" for c in r) + "</tr>" for r in body)
            + "</tbody></table>"
        )
        table.clear()

    for line in lines:
        if line.startswith("|"):
            table.append(line)
            continue
        flush()
        text = line.strip()
        if text.startswith("## "):
            out.append(f"<h2>{html.escape(text[3:])}</h2>")
        elif text.startswith("# "):
            continue
        elif text:
            out.append(f"<p>{html.escape(text)}</p>")
    flush()
    return "\n".join(out)


def write_gallery(args, in_dir, posters, elem, summary_lines):
    import sys

    sys.path.insert(0, str(ROOT))
    from scripts.analyze_attribute_influence_maskedattr import load_canvas_sizes
    from scripts.analyze_element_group_influence import element_groups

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
    influence = elem.set_index(["poster_idx", "source_slot"]).influence

    def card(poster_idx, r):
        cw, ch = canvas_all[poster_idx]
        s = 1000.0
        slots = np.flatnonzero(group[poster_idx] >= 0)
        ranked = sorted(
            [(influence.get((poster_idx, int(sl)), np.nan), int(sl)) for sl in slots],
            key=lambda t: -t[0] if np.isfinite(t[0]) else np.inf,
        )
        rank_of = {sl: i + 1 for i, (v, sl) in enumerate(ranked) if np.isfinite(v)}
        parts = []
        for sl in sorted(slots, key=lambda q: 0 if group[poster_idx, q] == 1 else 1):
            g = GROUPS[group[poster_idx, sl]]
            x, y = np.asarray(x_all[poster_idx, sl, pos_s:pos_e], dtype=float) * s
            w, h = np.asarray(x_all[poster_idx, sl, size_s:size_e], dtype=float) * s
            if g == "background":
                inset = 0.012 * max(cw, ch) * s
                x, y, w, h = max(x, 0) + inset, max(y, 0) + inset, min(w, cw * s) - 2 * inset, min(h, ch * s) - 2 * inset
            rank = rank_of.get(int(sl))
            val = influence.get((poster_idx, int(sl)), np.nan)
            top = rank == 1
            tip = f"{g} element" + (f" · influence {val:.3f} · rank {rank}" if rank else " · not measured (only text on poster)")
            parts.append(
                f'<g class="el {g}{" top" if top else ""}"><title>{html.escape(tip)}</title>'
                f'<rect class="halo" x="{x:.1f}" y="{y:.1f}" width="{max(w, 1):.1f}" height="{max(h, 1):.1f}"/>'
                f'<rect class="mark" x="{x:.1f}" y="{y:.1f}" width="{max(w, 1):.1f}" height="{max(h, 1):.1f}"/>'
                + (f'<text x="{x:.1f}" y="{y:.1f}" dx="4" dy="30">{rank}</text>' if rank and rank <= 3 else "")
                + "</g>"
            )
        preview = os.path.relpath(ROOT / args.base_dir / r.preview, in_dir)
        infl_txt = " · ".join(
            f"{g} {r[f'infl_{g}']:.2f}" for g in GROUPS if pd.notna(r[f"infl_{g}"])
        )
        rm = "" if r.label_remove == r.label else f' <span class="warn">(removal says {html.escape(str(r.label_remove))})</span>'
        return (
            f'<article class="card"><header><b>#{poster_idx}</b> {html.escape(str(r.category))} · {html.escape(str(r.format))}{rm}</header>'
            f'<div class="poster" style="aspect-ratio:{cw:.4f}/{ch:.4f}"><img loading="lazy" src="{html.escape(preview)}" alt="">'
            f'<svg viewBox="0 0 {cw * s:.1f} {ch * s:.1f}" preserveAspectRatio="none">{"".join(parts)}</svg></div>'
            f'<p class="infl">{infl_txt}</p></article>'
        )

    sections = []
    for g in GROUPS:
        sub = posters[posters.label == g].sort_values(f"share_{g}", ascending=False)
        if sub.empty:
            continue
        cards = "".join(card(int(i), r) for i, r in sub.head(args.gallery_per_label).iterrows())
        sections.append(
            f'<section><h2>{g}-driven posters <span class="muted">({len(sub)} total, most clear-cut first)</span></h2>'
            f'<div class="grid">{cards}</div></section>'
        )

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Element-group influence</title>
<style>
.viz-root {{ color-scheme: light; --page:#f9f9f7; --surface-1:#fcfcfb; --text-primary:#0b0b0b; --text-secondary:#52514e;
  --muted:#898781; --grid:#e1e0d9; --border:rgba(11,11,11,.10);
  --g-text:#2a78d6; --g-background:#eb6834; --g-picture:#1baf7a; --g-shape:#eda100; }}
@media (prefers-color-scheme: dark) {{ :root:where(:not([data-theme="light"])) .viz-root {{ color-scheme: dark;
  --page:#0d0d0d; --surface-1:#1a1a19; --text-primary:#fff; --text-secondary:#c3c2b7; --muted:#898781; --grid:#2c2c2a;
  --border:rgba(255,255,255,.10); --g-text:#3987e5; --g-background:#d95926; --g-picture:#199e70; --g-shape:#c98500; }} }}
:root[data-theme="dark"] .viz-root {{ color-scheme: dark; --page:#0d0d0d; --surface-1:#1a1a19; --text-primary:#fff;
  --text-secondary:#c3c2b7; --muted:#898781; --grid:#2c2c2a; --border:rgba(255,255,255,.10);
  --g-text:#3987e5; --g-background:#d95926; --g-picture:#199e70; --g-shape:#c98500; }}
body {{ margin:0; }}
.viz-root {{ background:var(--page); color:var(--text-primary); padding:20px 24px; font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }}
h1 {{ font-size:20px; margin:0 0 6px; }} h2 {{ font-size:16px; margin:22px 0 8px; }}
p {{ color:var(--text-secondary); max-width:1000px; margin:4px 0; }}
.muted {{ color:var(--muted); font-weight:400; }} .warn {{ color:var(--text-secondary); font-style:italic; }}
table {{ border-collapse:collapse; font-size:12.5px; background:var(--surface-1); margin:4px 0 8px; }}
th, td {{ border-bottom:1px solid var(--grid); padding:3px 8px; text-align:left; font-variant-numeric:tabular-nums; }}
th {{ color:var(--text-secondary); }}
.legend {{ display:flex; gap:20px; flex-wrap:wrap; margin:10px 0; color:var(--text-secondary); }}
.legend svg {{ width:34px; height:14px; vertical-align:middle; margin-right:6px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(250px,1fr)); gap:12px; }}
.card {{ background:var(--surface-1); border:1px solid var(--border); border-radius:8px; padding:8px; }}
.card header {{ font-size:12px; margin-bottom:5px; }}
.poster {{ position:relative; width:100%; max-height:420px; background:var(--grid); border-radius:4px; overflow:hidden; }}
.poster img, .poster svg {{ position:absolute; inset:0; width:100%; height:100%; }}
.poster rect {{ fill:none; vector-effect:non-scaling-stroke; }}
.poster .halo {{ stroke:rgba(0,0,0,.45); stroke-width:3.5; }}
.poster .mark {{ stroke-width:1.5; }}
.poster .top .halo {{ stroke-width:6; }} .poster .top .mark {{ stroke-width:3.5; }}
.poster .text .mark {{ stroke:var(--g-text); }}
.poster .background .mark {{ stroke:var(--g-background); stroke-dasharray:10 5; }}
.poster .picture .mark {{ stroke:var(--g-picture); stroke-dasharray:3 3; }}
.poster .shape .mark {{ stroke:var(--g-shape); stroke-dasharray:8 3 2 3; }}
.poster g:hover .mark {{ stroke-width:4; }}
.poster text {{ font-size:34px; font-weight:700; fill:#fff; stroke:#000; stroke-width:5px; paint-order:stroke; }}
.infl {{ font-size:12px; margin-top:5px; }}
</style></head><body><div class="viz-root">
<h1>Which elements drive the text layout?</h1>
{md_tables_to_html(summary_lines)}
<h2>Gallery</h2>
<p>Boxes show every element, coloured and dashed by group. The thick box is the most influential element; numbers 1–3 are the influence ranks.
Hover a box for its value. A note in the header means the label changes if removal is used instead of swapping.
Numbers under each poster are the group influences.</p>
<div class="legend">
 <span><svg viewBox="0 0 34 14"><rect x="2" y="2" width="30" height="10" fill="none" stroke="var(--g-text)" stroke-width="2"/></svg>text</span>
 <span><svg viewBox="0 0 34 14"><rect x="2" y="2" width="30" height="10" fill="none" stroke="var(--g-background)" stroke-width="2" stroke-dasharray="10 5"/></svg>background</span>
 <span><svg viewBox="0 0 34 14"><rect x="2" y="2" width="30" height="10" fill="none" stroke="var(--g-picture)" stroke-width="2" stroke-dasharray="3 3"/></svg>picture</span>
 <span><svg viewBox="0 0 34 14"><rect x="2" y="2" width="30" height="10" fill="none" stroke="var(--g-shape)" stroke-width="2" stroke-dasharray="8 3 2 3"/></svg>shape</span>
</div>
{"".join(sections)}
</div></body></html>"""
    (in_dir / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()

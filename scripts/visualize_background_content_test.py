#!/usr/bin/env python3
"""Build an HTML viewer for scripts/analyze_background_content_influence.py.

For every sampled poster it overlays, on the poster preview, the ground-truth
text box, the prediction with the original background, the predictions with
each swapped-in background photo, and the prediction with the background
removed - for both the position and the size model. It also shows the
original and swapped-in background images.
"""
import argparse
import html
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--in-dir", default="evaluations/background_content_test")
    p.add_argument("--split", default="test_textae_tighttext")
    p.add_argument("--base-dir", default="data/crello")
    p.add_argument("--elements-file", default="data/crello/crello_test_elements_per_image_textae_tighttext.parquet")
    return p.parse_args()


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def fmt(value, digits=4):
    return "–" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.{digits}f}"


def main():
    args = parse_args()
    in_dir = ROOT / args.in_dir
    files = {}
    for attr in ("pos", "size"):
        matches = sorted(in_dir.glob(f"background_content_{attr}_{args.split}_*.jsonl"))
        if not matches:
            raise FileNotFoundError(f"No {attr} results in {in_dir}")
        files[attr] = matches[-1]
    records = {attr: load_jsonl(path) for attr, path in files.items()}
    tables = {attr: pd.read_csv(path.with_suffix(".csv")) for attr, path in files.items()}

    elements = pd.read_parquet(
        ROOT / args.elements_file, columns=["poster_id", "element_index", "image_pos", "preview", "image"]
    )
    elements["poster_id"] = elements["poster_id"].astype(str)
    for col in ("element_index", "image_pos"):
        elements[col] = pd.to_numeric(elements[col], errors="coerce")
    by_poster = {
        pid: g.sort_values(["element_index", "image_pos"]).reset_index(drop=True)
        for pid, g in elements.groupby("poster_id")
    }
    index_ids = pd.read_csv(ROOT / args.base_dir / f"poster_input_{args.split}_index.csv")["poster_id"]
    poster_id_of = [str(v).strip("()',\" ") for v in index_ids]

    def rel(path_in_base):
        target = ROOT / args.base_dir / path_in_base
        return os.path.relpath(target, in_dir)

    def element_image(poster_idx, slot):
        group = by_poster.get(poster_id_of[poster_idx])
        if group is None or slot >= len(group):
            return None
        return rel(group.loc[slot, "image"])

    def preview_image(poster_idx):
        group = by_poster.get(poster_id_of[poster_idx])
        return rel(group.loc[0, "preview"]) if group is not None else None

    posters = {}
    for attr, recs in records.items():
        for rec in recs:
            entry = posters.setdefault(rec["poster_idx"], {"poster_id": rec["poster_id"], "targets": {}})
            entry["canvas"] = rec["canvas"]
            entry["bg_slot"] = rec["bg_slot"]
            entry["bg_donors"] = rec["bg_donors"]
            entry["fg_slot"] = rec["fg_slot"]
            entry["targets"].setdefault(rec["target_slot"], {})[attr] = rec

    eff = {attr: tables[attr].set_index(["poster_idx", "target_slot"]) for attr in tables}

    def poster_score(poster_idx, attr):
        t = tables[attr]
        return float(t.loc[t.poster_idx == poster_idx, "bg_swap"].mean())

    def boxes_svg(entry, attr):
        cw, ch = entry["canvas"]
        scale = 1000.0
        parts = []
        target_slots = sorted(entry["targets"])
        for number, slot in enumerate(target_slots, start=1):
            rec = entry["targets"][slot].get(attr)
            if rec is None:
                continue
            gx, gy = rec["target_pos"]
            gw, gh = rec["target_size"]

            def rect(pred):
                if attr == "pos":
                    x, y, w, h = pred[0], pred[1], gw, gh
                else:
                    x, y, w, h = gx, gy, pred[0], pred[1]
                return x * scale, y * scale, max(w, 1e-4) * scale, max(h, 1e-4) * scale

            def draw(pred, cls, label):
                x, y, w, h = rect(pred)
                title = html.escape(f"Text {number} · {label}")
                return (
                    f'<g class="{cls}"><title>{title}</title>'
                    f'<rect class="halo" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"/>'
                    f'<rect class="mark" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"/></g>'
                )

            moved = lambda p: float(np.abs(np.asarray(p) - np.asarray(rec["base"])).mean())
            for i, pred in enumerate(rec["bg_swap_preds"], start=1):
                parts.append(draw(pred, "swap", f"swapped background {i} (moved {moved(pred):.4f})"))
            parts.append(draw(rec["bg_remove_pred"], "remove", f"background removed (moved {moved(rec['bg_remove_pred']):.4f})"))
            parts.append(draw(rec["base"], "base", "prediction with original background"))
            parts.append(draw([gx, gy] if attr == "pos" else [gw, gh], "gt", "ground truth"))
            parts.append(
                f'<text class="tnum" x="{gx * scale:.1f}" y="{gy * scale:.1f}" dy="-4">{number}</text>'
            )
        return (
            f'<svg viewBox="0 0 {cw * scale:.1f} {ch * scale:.1f}" preserveAspectRatio="none">'
            + "".join(parts)
            + "</svg>"
        )

    cards = []
    for poster_idx in sorted(posters):
        entry = posters[poster_idx]
        cw, ch = entry["canvas"]
        preview = preview_image(poster_idx)
        img = f'<img src="{html.escape(preview)}" alt="poster preview" loading="lazy">' if preview else ""
        panels = "".join(
            f'<figure class="panel"><figcaption>{label}</figcaption>'
            f'<div class="poster" style="aspect-ratio:{cw:.4f}/{ch:.4f}">{img}{boxes_svg(entry, attr)}</div></figure>'
            for attr, label in (("pos", "Position model"), ("size", "Size model"))
        )
        bg_src = element_image(poster_idx, entry["bg_slot"])
        thumbs = [f'<figure class="thumb own"><img src="{html.escape(bg_src)}" loading="lazy" alt="original background"><figcaption>original</figcaption></figure>'] if bg_src else []
        for i, (donor_poster, donor_slot) in enumerate(entry["bg_donors"], start=1):
            src = element_image(donor_poster, donor_slot)
            if src:
                thumbs.append(
                    f'<figure class="thumb"><img src="{html.escape(src)}" loading="lazy" alt="swapped background {i}">'
                    f"<figcaption>swap {i}</figcaption></figure>"
                )
        rows = []
        for number, slot in enumerate(sorted(entry["targets"]), start=1):
            cells = [f"<td>{number}</td>"]
            for attr in ("pos", "size"):
                key = (poster_idx, slot)
                if key in eff[attr].index:
                    r = eff[attr].loc[key]
                    cells += [f'<td class="n">{fmt(r.bg_swap)}</td>', f'<td class="n">{fmt(r.bg_remove)}</td>']
                else:
                    cells += ["<td></td>", "<td></td>"]
            rows.append("<tr>" + "".join(cells) + "</tr>")
        table = (
            '<table class="effects"><thead><tr><th rowspan="2">Text</th>'
            '<th colspan="2">Position model</th><th colspan="2">Size model</th></tr>'
            "<tr><th>swap photo</th><th>remove bg</th><th>swap photo</th><th>remove bg</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )
        has_fg = "1" if entry["fg_slot"] is not None else "0"
        cards.append(
            f'<article class="card" id="p{poster_idx}" data-idx="{poster_idx}" '
            f'data-pos="{poster_score(poster_idx, "pos"):.6f}" data-size="{poster_score(poster_idx, "size"):.6f}" data-fg="{has_fg}">'
            f'<header><b>Poster #{poster_idx}</b> <span class="muted">{html.escape(entry["poster_id"])}</span>'
            f'<span class="muted"> · mean move when photo swapped: position {poster_score(poster_idx, "pos"):.4f}, size {poster_score(poster_idx, "size"):.4f}</span></header>'
            f'<div class="panels">{panels}</div>'
            f'<div class="thumbs">{"".join(thumbs)}</div>{table}</article>'
        )

    summary = {}
    for attr in ("pos", "size"):
        t = tables[attr]
        summary[attr] = {
            "error": float(t.base_abs_error.mean()),
            "swap": float(t.bg_swap.mean()),
            "remove": float(t.bg_remove.mean()),
            "swap_med": float(t.bg_swap.median()),
            "remove_med": float(t.bg_remove.median()),
            "n": len(t),
        }

    def bar_chart(attr, title):
        s = summary[attr]
        items = [
            ("Swap photo only", s["swap"], s["swap_med"], "c2"),
            ("Remove background", s["remove"], s["remove_med"], "c3"),
            ("Model's normal error", s["error"], None, "ref"),
        ]
        vmax = max(v for _, v, _, _ in items) * 1.15
        width, label_w, bar_h, gap = 420, 150, 18, 12
        plot_w = width - label_w - 60
        out = [f'<svg class="bars" viewBox="0 0 {width} {len(items) * (bar_h + gap) + 6}" role="img" aria-label="{html.escape(title)}">']
        for i, (label, value, median, cls) in enumerate(items):
            y = 4 + i * (bar_h + gap)
            w = max(value / vmax * plot_w, 2)
            tip = f"{label}: mean {value:.4f}" + (f", median {median:.4f}" if median is not None else "") + f" (n={s['n']} text targets)"
            out.append(
                f'<g class="bar {cls}"><title>{html.escape(tip)}</title>'
                f'<rect class="hit" x="0" y="{y - 4}" width="{width}" height="{bar_h + 8}"/>'
                f'<text class="lab" x="{label_w - 8}" y="{y + bar_h * 0.7}" text-anchor="end">{label}</text>'
                f'<path class="fill" d="M{label_w},{y} h{w - 4} a4,4 0 0 1 4,4 v{bar_h - 8} a4,4 0 0 1 -4,4 h{-(w - 4)} z"/>'
                f'<text class="val" x="{label_w + w + 6}" y="{y + bar_h * 0.7}">{value:.4f}</text></g>'
            )
        out.append(f'<line class="axis" x1="{label_w}" x2="{label_w}" y1="0" y2="{len(items) * (bar_h + gap)}"/></svg>')
        return f'<figure class="chart"><figcaption>{title}</figcaption>{"".join(out)}</figure>'

    summary_table = (
        '<table class="effects summary"><thead><tr><th></th><th>Swap photo (mean / median)</th>'
        "<th>Remove background (mean / median)</th><th>Normal error</th></tr></thead><tbody>"
        + "".join(
            f"<tr><td>{name}</td><td class='n'>{summary[a]['swap']:.4f} / {summary[a]['swap_med']:.4f}</td>"
            f"<td class='n'>{summary[a]['remove']:.4f} / {summary[a]['remove_med']:.4f}</td><td class='n'>{summary[a]['error']:.4f}</td></tr>"
            for a, name in (("pos", "Position model"), ("size", "Size model"))
        )
        + "</tbody></table>"
    )

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Background content test</title>
<style>
.viz-root {{
  color-scheme: light;
  --page: #f9f9f7; --surface-1: #fcfcfb; --text-primary: #0b0b0b; --text-secondary: #52514e;
  --muted: #898781; --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10);
  --series-1: #2a78d6; --series-2: #eb6834; --series-3: #1baf7a;
}}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])) .viz-root {{
    color-scheme: dark;
    --page: #0d0d0d; --surface-1: #1a1a19; --text-primary: #ffffff; --text-secondary: #c3c2b7;
    --muted: #898781; --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
    --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70;
  }}
}}
:root[data-theme="dark"] .viz-root {{
  color-scheme: dark;
  --page: #0d0d0d; --surface-1: #1a1a19; --text-primary: #ffffff; --text-secondary: #c3c2b7;
  --muted: #898781; --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
  --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70;
}}
body {{ margin: 0; }}
.viz-root {{ background: var(--page); color: var(--text-primary); min-height: 100vh;
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; padding: 20px 24px; }}
h1 {{ font-size: 20px; margin: 0 0 6px; }}
p {{ margin: 4px 0; color: var(--text-secondary); max-width: 980px; }}
.muted {{ color: var(--muted); font-weight: 400; }}
.top {{ display: flex; flex-wrap: wrap; gap: 16px; margin: 14px 0; }}
.chart, .box {{ background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; margin: 0; }}
.chart figcaption {{ font-weight: 600; margin-bottom: 4px; }}
.bars {{ width: 420px; display: block; }}
.bars .lab {{ fill: var(--text-secondary); font-size: 12px; }}
.bars .val {{ fill: var(--text-primary); font-size: 12px; font-variant-numeric: tabular-nums; }}
.bars .hit {{ fill: transparent; }}
.bars .bar:hover .hit {{ fill: var(--grid); }}
.bars .c2 .fill {{ fill: var(--series-2); }}
.bars .c3 .fill {{ fill: var(--series-3); }}
.bars .ref .fill {{ fill: var(--axis); }}
.bars .axis {{ stroke: var(--axis); }}
.legend {{ display: flex; flex-wrap: wrap; gap: 18px; align-items: center; margin: 8px 0 12px; color: var(--text-secondary); }}
.legend svg {{ width: 34px; height: 16px; vertical-align: middle; margin-right: 6px; }}
.controls {{ display: flex; gap: 16px; align-items: center; margin: 10px 0 14px; color: var(--text-secondary); }}
select, label {{ font: inherit; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(560px, 1fr)); gap: 14px; }}
.card {{ background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }}
.card header {{ margin-bottom: 8px; font-size: 13px; }}
.panels {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
.panel {{ margin: 0; }}
.panel figcaption {{ font-size: 12px; color: var(--text-secondary); margin-bottom: 3px; font-weight: 600; }}
.poster {{ position: relative; width: 100%; max-height: 420px; background: var(--grid); border-radius: 4px; overflow: hidden; }}
.poster img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: fill; }}
.poster svg {{ position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; }}
.poster rect {{ fill: none; vector-effect: non-scaling-stroke; }}
.poster .halo {{ stroke: rgba(0,0,0,0.55); stroke-width: 4; }}
.poster .mark {{ stroke-width: 2; }}
.poster .swap .halo {{ stroke-width: 3; stroke: rgba(0,0,0,0.35); }}
.poster .swap .mark {{ stroke: var(--series-2); stroke-width: 1.25; }}
.poster .remove .mark {{ stroke: var(--series-3); }}
.poster .base .mark {{ stroke: var(--series-1); }}
.poster .gt .mark {{ stroke: #ffffff; stroke-dasharray: 5 3; }}
.poster g:hover .mark {{ stroke-width: 3.5; }}
.poster .tnum {{ font-size: 28px; font-weight: 700; fill: #fff; stroke: #000; stroke-width: 4px; paint-order: stroke; vector-effect: non-scaling-stroke; }}
.hide-swap .poster .swap, .hide-remove .poster .remove, .hide-base .poster .base, .hide-gt .poster .gt {{ display: none; }}
.thumbs {{ display: flex; gap: 6px; margin: 8px 0 6px; flex-wrap: wrap; }}
.thumb {{ margin: 0; width: 72px; }}
.thumb img {{ width: 72px; height: 72px; object-fit: cover; border-radius: 4px; border: 2px solid var(--series-2); display: block; }}
.thumb.own img {{ border-color: var(--series-1); }}
.thumb figcaption {{ font-size: 11px; color: var(--muted); text-align: center; }}
table.effects {{ border-collapse: collapse; font-size: 12px; width: 100%; }}
table.effects th, table.effects td {{ padding: 2px 6px; border-bottom: 1px solid var(--grid); text-align: left; }}
table.effects th {{ color: var(--text-secondary); font-weight: 600; }}
table.effects td.n {{ text-align: right; font-variant-numeric: tabular-nums; }}
table.summary {{ max-width: 640px; }}
</style></head>
<body><div class="viz-root">
<h1>Does the model use what is <i>in</i> a background photo?</h1>
<p>{summary["pos"]["n"]} text targets on {len(posters)} test posters that have a photo background (an image covering &gt;90% of the canvas).
For each text, the model's prediction is compared after (a) swapping only the background's image content for another poster's
background photo (5 different photos, same size and position), and (b) removing the background completely. Numbers are how far
the text's predicted position or size moved (canvas units / 1000, averaged over x/y or width/height).</p>
<div class="top">
{bar_chart("pos", "Position model: how far text moves")}
{bar_chart("size", "Size model: how much text size changes")}
<div class="box">{summary_table}<p style="font-size:12px">"Normal error" = the model's average error on these same texts, for scale.</p></div>
</div>
<div class="legend">
  <span><svg viewBox="0 0 34 16"><rect x="2" y="3" width="30" height="10" fill="none" stroke="rgba(0,0,0,.55)" stroke-width="4"/><rect x="2" y="3" width="30" height="10" fill="none" stroke="#fff" stroke-width="2" stroke-dasharray="5 3"/></svg>Ground truth</span>
  <span><svg viewBox="0 0 34 16"><rect x="2" y="3" width="30" height="10" fill="none" stroke="var(--series-1)" stroke-width="2"/></svg>Prediction, original background</span>
  <span><svg viewBox="0 0 34 16"><rect x="2" y="3" width="30" height="10" fill="none" stroke="var(--series-2)" stroke-width="1.5"/></svg>Prediction, background photo swapped (5 boxes)</span>
  <span><svg viewBox="0 0 34 16"><rect x="2" y="3" width="30" height="10" fill="none" stroke="var(--series-3)" stroke-width="2"/></svg>Prediction, background removed</span>
</div>
<p>Position model: boxes keep the true size and move to the predicted position. Size model: boxes keep the true top-left corner and take the predicted size.
Numbers mark the tested text elements. Hover a box for its label and how far it moved.</p>
<div class="controls">
  <label>Sort posters by <select id="sort">
    <option value="pos">biggest position move when photo swapped</option>
    <option value="size">biggest size change when photo swapped</option>
    <option value="idx">poster index</option>
  </select></label>
  <label><input type="checkbox" data-hide="gt" checked> ground truth</label>
  <label><input type="checkbox" data-hide="base" checked> original</label>
  <label><input type="checkbox" data-hide="swap" checked> swapped</label>
  <label><input type="checkbox" data-hide="remove" checked> removed</label>
</div>
<div class="grid" id="grid">
{"".join(cards)}
</div>
</div>
<script>
const grid = document.getElementById('grid');
function sortCards() {{
  const key = document.getElementById('sort').value;
  const cards = [...grid.children];
  cards.sort((a, b) => key === 'idx' ? a.dataset.idx - b.dataset.idx : b.dataset[key] - a.dataset[key]);
  cards.forEach(c => grid.appendChild(c));
}}
document.getElementById('sort').addEventListener('change', sortCards);
document.querySelectorAll('[data-hide]').forEach(cb => cb.addEventListener('change', () => {{
  document.querySelector('.viz-root').classList.toggle('hide-' + cb.dataset.hide, !cb.checked);
}}));
sortCards();
</script>
</body></html>
"""
    out_path = in_dir / "index.html"
    out_path.write_text(page, encoding="utf-8")
    print(f"Wrote {out_path} ({len(posters)} posters)")


if __name__ == "__main__":
    main()

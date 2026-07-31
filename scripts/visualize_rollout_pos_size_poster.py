#!/usr/bin/env python3
"""Create rollout overlays where the predicted box uses predicted pos + size."""
import argparse
from collections import Counter
import html
import os
from pathlib import Path

from visualize_rollout_poster import (
    data_uri,
    element_bbox,
    element_kind,
    fnum,
    fmt_vec,
    inum,
    load_elements,
    load_elements_many,
    load_rollout_record,
    load_rollout_records,
    pct,
    safe_filename_part,
    text_snippet,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rollout", required=True)
    p.add_argument("--elements-csv", required=True)
    p.add_argument("--base-dir", default="data/crello")
    p.add_argument("--out", default=None)
    p.add_argument("--out-dir", default="evaluations/attention_pos_size")
    p.add_argument("--poster-id", default=None)
    p.add_argument("--record-index", type=int, default=0)
    p.add_argument("--all", action="store_true", help="Write one HTML per rollout record")
    return p.parse_args()


def attr_vec(record, group, name):
    values = record.get(group, {})
    if isinstance(values, dict) and isinstance(values.get(name), list):
        return values[name]
    return None


def predicted_geometry(record, target_box):
    pred_pos = attr_vec(record, "pred_attrs", "pos")
    pred_size = attr_vec(record, "pred_attrs", "size")
    if pred_size is None and record.get("mask_attr") == "size":
        pred_size = record.get("pred_display") if isinstance(record.get("pred_display"), list) else record.get("pred")
    if pred_pos is None and record.get("mask_attr") == "pos":
        pred_pos = record.get("pred")

    used_gt_pos = False
    used_gt_size = False
    if isinstance(pred_pos, list) and len(pred_pos) >= 2:
        left = float(pred_pos[0]) * 1000.0
        top = float(pred_pos[1]) * 1000.0
    else:
        left = target_box["left"]
        top = target_box["top"]
        used_gt_pos = True

    if isinstance(pred_size, list) and len(pred_size) >= 2:
        width = max(0.0, float(pred_size[0]) * 1000.0)
        height = max(0.0, float(pred_size[1]) * 1000.0)
    else:
        width = target_box["width"]
        height = target_box["height"]
        used_gt_size = True

    return {
        "left": left,
        "top": top,
        "width": width,
        "height": height,
        "used_gt_pos": used_gt_pos,
        "used_gt_size": used_gt_size,
    }


def bbox_text(box):
    return f"{box['left']:.1f}, {box['top']:.1f}, {box['width']:.1f}, {box['height']:.1f}"


def render_html(record, rows, base_dir):
    poster_id = str(record.get("poster_id", ""))
    masked_slot = int(record.get("slot"))
    top = record.get("top", [])
    score_by_slot = {int(slot): float(score) for slot, score in top}
    rank_by_slot = {int(slot): rank + 1 for rank, (slot, _score) in enumerate(top)}
    max_score = max(score_by_slot.values(), default=1.0)

    canvas_w = fnum(rows[0].get("canvas_width"), 1000.0)
    canvas_h = fnum(rows[0].get("canvas_height"), 1000.0)
    preview_rel = rows[0].get("preview") or ""
    preview_uri = data_uri(os.path.join(base_dir, preview_rel))
    target = rows[masked_slot] if 0 <= masked_slot < len(rows) else {}
    target_box = element_bbox(target)
    pred_box = predicted_geometry(record, target_box)

    rects = []
    for slot, row in enumerate(rows):
        box = element_bbox(row)
        is_masked = slot == masked_slot
        is_source = slot in score_by_slot
        kind = element_kind(row)
        label = f"{slot}"
        classes = ["box"]
        if kind == "text":
            classes.append("text-box")
        if is_source:
            classes.append("source-box")
            label = f"{slot} #{rank_by_slot[slot]}"
        if is_masked:
            classes.append("masked-box")
            label = f"{slot} target"
        alpha = 0.08
        if is_source and max_score > 0:
            alpha = min(0.36, 0.10 + 0.34 * score_by_slot[slot] / max_score)
        rects.append(
            f"""
            <div class="{' '.join(classes)}"
                 style="left:{pct(box['left'], canvas_w)}; top:{pct(box['top'], canvas_h)};
                        width:{pct(box['width'], canvas_w)}; height:{pct(box['height'], canvas_h)};
                        background:rgba(31, 119, 180, {alpha if is_source else 0.03});">
              <span>{html.escape(label)}</span>
            </div>
            """
        )

    predicted_box = f"""
        <div class="box predicted-box"
             style="left:{pct(pred_box['left'], canvas_w)}; top:{pct(pred_box['top'], canvas_h)};
                    width:{pct(pred_box['width'], canvas_w)}; height:{pct(pred_box['height'], canvas_h)};">
          <span>pred pos+size</span>
        </div>
    """

    source_rows = []
    for rank, (slot_raw, score_raw) in enumerate(top, start=1):
        slot = int(slot_raw)
        score = float(score_raw)
        if 0 <= slot < len(rows):
            row = rows[slot]
            box = element_bbox(row)
            snippet = text_snippet(row)
            kind = element_kind(row)
            source_rows.append(
                f"""
                <tr>
                  <td>{rank}</td>
                  <td>{slot}</td>
                  <td>{score:.4f}</td>
                  <td>{html.escape(kind)}</td>
                  <td>{html.escape(snippet) if snippet else '<span class="muted">-</span>'}</td>
                  <td>{bbox_text(box)}</td>
                </tr>
                """
            )

    target_text = text_snippet(target, max_len=180)
    gt_pos = attr_vec(record, "gt_attrs", "pos")
    gt_size = attr_vec(record, "gt_attrs", "size")
    pred_pos = attr_vec(record, "pred_attrs", "pos")
    pred_size = attr_vec(record, "pred_attrs", "size")
    err_pos = attr_vec(record, "abs_err_attrs", "pos")
    err_size = attr_vec(record, "abs_err_attrs", "size")
    fallback_note = ""
    if pred_box["used_gt_pos"] or pred_box["used_gt_size"]:
        fallback_note = (
            '<br><span class="muted">Prediction was incomplete; '
            'missing components fell back to GT geometry.</span>'
        )
    context = ", ".join(str(v) for v in record.get("context_mask_attrs", [])) or "-"
    title = f"Rollout Pos+Size Overlay - {poster_id}"
    image_markup = (
        f'<img class="poster-img" src="{preview_uri}" alt="poster preview">'
        if preview_uri
        else '<div class="missing-img">preview image not found</div>'
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{html.escape(title)}</title>
  <style>
    body {{ margin: 0; font-family: Inter, Arial, sans-serif; color: #202124; background: #f6f7f9; }}
    .page {{ max-width: 1280px; margin: 0 auto; padding: 24px; }}
    h1 {{ font-size: 20px; margin: 0 0 12px; letter-spacing: 0; }}
    .summary {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin-bottom: 18px; font-size: 13px; }}
    .metric {{ background: white; border: 1px solid #dde1e7; border-radius: 6px; padding: 10px 12px; min-width: 0; }}
    .metric b {{ display: block; font-size: 11px; color: #667085; margin-bottom: 4px; font-weight: 600; }}
    .layout {{ display: grid; grid-template-columns: minmax(420px, 1.25fr) minmax(360px, 0.75fr); gap: 18px; align-items: start; }}
    .panel {{ background: white; border: 1px solid #dde1e7; border-radius: 6px; padding: 14px; }}
    .poster-wrap {{ position: relative; width: 100%; aspect-ratio: {canvas_w:.6f} / {canvas_h:.6f}; overflow: hidden; background: #e9edf2; border: 1px solid #c8ced8; }}
    .poster-img, .missing-img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: fill; }}
    .missing-img {{ display: grid; place-items: center; color: #667085; font-size: 13px; }}
    .box {{ position: absolute; border: 1.5px solid rgba(25, 28, 33, 0.45); box-sizing: border-box; overflow: visible; }}
    .box span {{ position: absolute; left: 3px; top: 3px; padding: 1px 4px; border-radius: 4px; font-size: 11px; line-height: 1.25; background: rgba(255,255,255,.86); color: #111827; white-space: nowrap; }}
    .text-box {{ border-color: rgba(15, 118, 110, 0.65); }}
    .source-box {{ border: 3px solid #1f77b4; }}
    .masked-box {{ border: 4px solid #d62728; background: rgba(214, 39, 40, 0.14) !important; z-index: 10; }}
    .predicted-box {{ border: 4px dashed #f97316; background: rgba(249, 115, 22, 0.08) !important; z-index: 12; }}
    .predicted-box span {{ background: rgba(255, 247, 237, 0.92); color: #9a3412; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px; font-size: 12px; color: #4b5563; }}
    .swatch {{ display: inline-block; width: 14px; height: 10px; margin-right: 5px; border: 2px solid #999; vertical-align: -1px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; vertical-align: top; border-bottom: 1px solid #edf0f3; padding: 8px 6px; }}
    th {{ color: #667085; font-size: 11px; text-transform: uppercase; letter-spacing: 0; font-weight: 700; }}
    .target {{ margin-bottom: 14px; font-size: 13px; line-height: 1.45; }}
    .target code {{ background: #f1f3f6; padding: 1px 4px; border-radius: 4px; }}
    .muted {{ color: #8a94a3; }}
    @media (max-width: 920px) {{ .layout, .summary {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <main class="page">
    <h1>{html.escape(title)}</h1>
    <section class="summary">
      <div class="metric"><b>Poster</b>{html.escape(poster_id)}</div>
      <div class="metric"><b>Masked Slot</b>{masked_slot} ({html.escape(element_kind(target))})</div>
      <div class="metric"><b>Context Masked</b>{html.escape(context)}</div>
      <div class="metric"><b>Pred BBox</b>{html.escape(bbox_text(pred_box))}</div>
    </section>
    <section class="layout">
      <div class="panel">
        <div class="poster-wrap">
          {image_markup}
          {''.join(rects)}
          {predicted_box}
        </div>
        <div class="legend">
          <span><span class="swatch" style="border-color:#d62728;background:rgba(214,39,40,.14)"></span>GT target</span>
          <span><span class="swatch" style="border-color:#f97316;border-style:dashed;background:rgba(249,115,22,.08)"></span>predicted pos+size</span>
          <span><span class="swatch" style="border-color:#1f77b4;background:rgba(31,119,180,.22)"></span>top rollout source</span>
          <span><span class="swatch" style="border-color:rgba(15,118,110,.65)"></span>text element</span>
        </div>
      </div>
      <div class="panel">
        <div class="target">
          <b>Target text</b><br>
          {html.escape(target_text) if target_text else '<span class="muted">No text captured</span>'}<br>
          <b>GT bbox</b> <code>{html.escape(bbox_text(target_box))}</code><br>
          <b>Pred bbox</b> <code>{html.escape(bbox_text(pred_box))}</code><br>
          <b>GT pos</b> {html.escape(fmt_vec(gt_pos))} &nbsp; <b>Pred pos</b> {html.escape(fmt_vec(pred_pos))}<br>
          <b>GT size</b> {html.escape(fmt_vec(gt_size))} &nbsp; <b>Pred size</b> {html.escape(fmt_vec(pred_size))}<br>
          <b>Abs err pos</b> {html.escape(fmt_vec(err_pos))}<br>
          <b>Abs err size</b> {html.escape(fmt_vec(err_size))}
          {fallback_note}
        </div>
        <table>
          <thead>
            <tr><th>Rank</th><th>Slot</th><th>Score</th><th>Kind</th><th>Text</th><th>BBox</th></tr>
          </thead>
          <tbody>{''.join(source_rows)}</tbody>
        </table>
      </div>
    </section>
  </main>
</body>
</html>
"""


def main():
    args = parse_args()
    if args.all:
        records = [
            rec for rec in load_rollout_records(args.rollout)
            if rec.get("poster_id") and rec.get("is_text", True)
        ]
        records_per_poster = Counter(str(rec.get("poster_id")) for rec in records)
        grouped = load_elements_many(args.elements_csv, [rec.get("poster_id") for rec in records])
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        skipped = 0
        for rec in records:
            poster_id = str(rec.get("poster_id"))
            rows = grouped.get(poster_id) or []
            if not rows:
                skipped += 1
                continue
            poster_idx = int(rec.get("poster_idx", written))
            suffix = ""
            if records_per_poster[poster_id] > 1:
                suffix = f"_slot{int(rec.get('slot', 0))}"
            out = out_dir / f"{poster_idx}_{safe_filename_part(poster_id)}{suffix}.html"
            out.write_text(render_html(rec, rows, args.base_dir), encoding="utf-8")
            written += 1
        print(f"Wrote {written} HTML files to {out_dir}")
        if skipped:
            print(f"Skipped {skipped} records with missing element rows")
        return

    record = load_rollout_record(args.rollout, poster_id=args.poster_id, record_index=args.record_index)
    poster_id = str(record.get("poster_id"))
    rows = load_elements(args.elements_csv, poster_id)
    out = args.out or f"evaluations/rollout_pos_size_overlay_{poster_id}.html"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(render_html(record, rows, args.base_dir), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

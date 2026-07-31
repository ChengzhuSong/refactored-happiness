#!/usr/bin/env python3
"""Select good and outlier attention overlays from an evaluation CSV."""

import argparse
import csv
import html
import math
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-csv", required=True)
    parser.add_argument("--attention-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--eps", type=float, default=1e-4)
    return parser.parse_args()


def fnum(row, name):
    return float(row[name])


def find_overlay(attention_dir, row):
    poster_idx = int(float(row["poster_idx"]))
    poster_id = row["poster_id"]
    slot = int(float(row["slot_idx"]))
    candidates = [
        attention_dir / f"{poster_idx}_{poster_id}_slot{slot}.html",
        attention_dir / f"{poster_idx}_{poster_id}.html",
    ]
    return next((path for path in candidates if path.exists()), None)


def load_candidates(csv_path, attention_dir, eps):
    candidates = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            source = find_overlay(attention_dir, row)
            if source is None:
                continue
            gt = [fnum(row, "gt_0"), fnum(row, "gt_1")]
            pred = [fnum(row, "pred_0"), fnum(row, "pred_1")]
            abs_errors = [abs(p - g) for p, g in zip(pred, gt)]
            log_errors = [
                abs(math.log(max(p, eps)) - math.log(max(g, eps)))
                for p, g in zip(pred, gt)
            ]
            candidates.append({
                "row": row,
                "source": source,
                "mean_abs_error": sum(abs_errors) / len(abs_errors),
                "width_abs_error": abs_errors[0],
                "height_abs_error": abs_errors[1],
                "mean_log_error": sum(log_errors) / len(log_errors),
                "width_log_error": log_errors[0],
                "height_log_error": log_errors[1],
            })
    return candidates


def output_name(kind, rank, item):
    row = item["row"]
    poster_idx = int(float(row["poster_idx"]))
    slot = int(float(row["slot_idx"]))
    return (
        f"{kind}_{rank:02d}_{poster_idx}_{row['poster_id']}_slot{slot}_"
        f"logerr_{item['mean_log_error']:.4f}.html"
    )


def write_manifest(out_dir, selected):
    fieldnames = [
        "kind", "rank", "file", "poster_idx", "poster_id", "slot",
        "mean_log_error", "width_log_error", "height_log_error",
        "mean_abs_error", "width_abs_error", "height_abs_error",
        "gt_width", "gt_height", "pred_width", "pred_height",
    ]
    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for kind, rank, filename, item in selected:
            row = item["row"]
            writer.writerow({
                "kind": kind,
                "rank": rank,
                "file": filename,
                "poster_idx": int(float(row["poster_idx"])),
                "poster_id": row["poster_id"],
                "slot": int(float(row["slot_idx"])),
                "mean_log_error": f"{item['mean_log_error']:.8f}",
                "width_log_error": f"{item['width_log_error']:.8f}",
                "height_log_error": f"{item['height_log_error']:.8f}",
                "mean_abs_error": f"{item['mean_abs_error']:.8f}",
                "width_abs_error": f"{item['width_abs_error']:.8f}",
                "height_abs_error": f"{item['height_abs_error']:.8f}",
                "gt_width": row["gt_0"],
                "gt_height": row["gt_1"],
                "pred_width": row["pred_0"],
                "pred_height": row["pred_1"],
            })


def write_index(out_dir, selected, eval_csv):
    rows = []
    for kind, rank, filename, item in selected:
        row = item["row"]
        rows.append(
            "<tr>"
            f"<td>{html.escape(kind)}</td><td>{rank}</td>"
            f'<td><a href="{html.escape(filename)}">open overlay</a></td>'
            f"<td>{int(float(row['poster_idx']))}</td>"
            f"<td>{html.escape(row['poster_id'])}</td>"
            f"<td>{int(float(row['slot_idx']))}</td>"
            f"<td>{item['mean_log_error']:.4f}</td>"
            f"<td>{item['mean_abs_error']:.4f}</td>"
            f"<td>{item['width_abs_error']:.4f}</td>"
            f"<td>{item['height_abs_error']:.4f}</td>"
            "</tr>"
        )
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Current Model Attention Examples</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 24px; color: #202124; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
th, td {{ border-bottom: 1px solid #ddd; padding: 7px 8px; text-align: left; }}
th {{ background: #f5f6f8; }}
a {{ color: #1f5fbf; text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
code {{ color: #4b5563; }}
</style>
</head>
<body>
<h1>Current Model Attention Examples</h1>
<p>Eight lowest and eight highest scale-corrected mean log-ratio errors from
<code>{html.escape(eval_csv.name)}</code>.</p>
<table>
<thead><tr><th>Kind</th><th>Rank</th><th>Overlay</th><th>Poster idx</th>
<th>Poster ID</th><th>Slot</th><th>Log error</th><th>Mean abs error</th>
<th>Width error</th><th>Height error</th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table>
</body>
</html>
"""
    (out_dir / "index.html").write_text(document, encoding="utf-8")


def main():
    args = parse_args()
    csv_path = Path(args.eval_csv)
    attention_dir = Path(args.attention_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = load_candidates(csv_path, attention_dir, args.eps)
    if len(candidates) < args.count * 2:
        raise RuntimeError(f"Only {len(candidates)} matching overlays were found")

    ordered = sorted(candidates, key=lambda item: item["mean_log_error"])
    groups = [("good", ordered[:args.count]), ("outlier", list(reversed(ordered[-args.count:])))]
    selected = []
    for kind, items in groups:
        for rank, item in enumerate(items, start=1):
            filename = output_name(kind, rank, item)
            shutil.copy2(item["source"], out_dir / filename)
            selected.append((kind, rank, filename, item))

    write_manifest(out_dir, selected)
    write_index(out_dir, selected, csv_path)
    print(f"Wrote {len(selected)} examples to {out_dir}")


if __name__ == "__main__":
    main()

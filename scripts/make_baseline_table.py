#!/usr/bin/env python3
"""Slide table: linear baselines vs 1-stage vs 2-stage transformer, train and test MAE."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LIN = ROOT / "evaluations/target_linear_baselines_tightbbox"
EVAL = ROOT / "evaluations/onestage_baseline"
OUT = EVAL / "results_table"

ROWS = [
    ("Linear: target only", "linear", "target_geometry"),
    ("Linear: target + hand-made context", "linear", "target_geometry_context"),
    ("1-stage transformer", "model", "onestage"),
    ("2-stage transformer (ours)", "model", "textae"),
]


def model_mae(task, split, name):
    d = pd.read_csv(EVAL / f"{task}_{split}_{name}.csv")
    return len(d), ((d.pred_0 - d.gt_0).abs().mean() + (d.pred_1 - d.gt_1).abs().mean()) / 2


def linear_mae(task, split, name):
    m = pd.read_csv(LIN / f"{task}_{split}_tightbbox_metrics.csv")
    r = m[m.baseline == name].iloc[0]
    return int(r.n), float(r.avg_mae)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, kind, name in ROWS:
        row = {"Model": label}
        for task in ("size", "pos"):
            for split in ("train", "test"):
                n, mae = (linear_mae if kind == "linear" else model_mae)(task, split, name)
                row[f"{task}_{split}"] = mae
                row[f"n_{task}_{split}"] = n
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results_table.csv", index=False)
    cols = [("size", "train"), ("size", "test"), ("pos", "train"), ("pos", "test")]
    best = {c: df[f"{c[0]}_{c[1]}"].min() for c in cols}

    md = ["| Model | Size: train | Size: test | Position: train | Position: test |", "|---|---:|---:|---:|---:|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[f"{c[0]}_{c[1]}"]
            cells.append(f"**{v:.4f}**" if v == best[c] else f"{v:.4f}")
        md.append(f"| {r.Model} | " + " | ".join(cells) + " |")
    n = df.iloc[-1]
    md.append(
        f"\nMean absolute error of the hidden text's size (width, height) or position (x, y), averaged over both "
        f"coordinates; lower is better. Units: canvas coordinates / 1000 (about 1 px per 0.001). "
        f"Every text element is evaluated separately: {int(n.n_size_train):,} train and {int(n.n_size_test):,} test."
    )
    (OUT / "results_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    body = []
    for _, r in df.iterrows():
        ours = "ours" in r.Model
        tds = "".join(
            f'<td class="{"best" if r[f"{c[0]}_{c[1]}"] == best[c] else ""}">{r[f"{c[0]}_{c[1]}"]:.4f}</td>' for c in cols
        )
        body.append(f'<tr class="{"ours" if ours else ""}"><th>{r.Model}</th>{tds}</tr>')
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body {{ margin:0; background:#fff; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color:#0b0b0b; }}
.wrap {{ display:inline-block; padding:28px 32px; }}
table {{ border-collapse:collapse; font-size:22px; }}
th, td {{ padding:10px 22px; border-bottom:1px solid #e1e0d9; }}
thead th {{ color:#52514e; font-weight:600; text-align:right; border-bottom:2px solid #c3c2b7; }}
thead th:first-child, tbody th {{ text-align:left; }}
thead tr.group th {{ text-align:center; border-bottom:1px solid #c3c2b7; color:#0b0b0b; }}
tbody th {{ font-weight:500; }}
td {{ text-align:right; font-variant-numeric:tabular-nums; }}
td.best {{ font-weight:700; }}
tr.ours th, tr.ours td {{ background:#eef4fc; }}
.note {{ color:#52514e; font-size:16px; margin-top:12px; max-width:880px; line-height:1.4; }}
</style></head><body><div class="wrap"><table>
<thead><tr class="group"><th></th><th colspan="2">Size (w, h)</th><th colspan="2">Position (x, y)</th></tr>
<tr><th>Model</th><th>Train</th><th>Test</th><th>Train</th><th>Test</th></tr></thead>
<tbody>{"".join(body)}</tbody></table>
<div class="note">Mean absolute error, lower is better (canvas units / 1000 ≈ 1 px per 0.001). Bold = best.
Each text element evaluated separately: {int(n.n_size_train):,} train / {int(n.n_size_test):,} test.</div></div></body></html>"""
    (OUT / "results_table.html").write_text(html, encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

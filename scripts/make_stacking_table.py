#!/usr/bin/env python3
"""Slide table for stacking-order prediction: pairwise accuracy on train and test,
for all pairs, overlapping pairs and non-overlapping pairs."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train_stacking_order as tso  # noqa: E402
from scripts.visualize_stacking_order import breakdown, model_scores  # noqa: E402

OUT = ROOT / "evaluations/stacking_order"
SPLITS = [("Train", "train_textae_tighttext"), ("Test", "test_textae_tighttext")]
METHODS = [("random", "Random"), ("content", "Model: content only (positions and sizes hidden)"),
           ("full", "Model: content + geometry")]
device = "cuda" if __import__("torch").cuda.is_available() else "cpu"

results = {}
for label, split in SPLITS:
    data = tso.load_split(str(ROOT / "data/crello"), split)
    posters = tso.rankable_posters(data)
    scores = {
        "random": np.random.default_rng(0).random(data["mask"][posters].shape),
        "content": model_scores("checkpoints/stacking_order_content_only/best_epoch.pth", data, posters, device)[0],
        "full": model_scores("checkpoints/stacking_order_full/best_epoch.pth", data, posters, device)[0],
    }
    br = breakdown(scores, data, posters, None)
    res = {"n_posters": int(len(posters)), "n_pairs": int(len(br)), "n_overlap": int(br.overlap.sum())}
    for key, _ in METHODS:
        res[key] = {"all": float(br[key].mean()), "overlap": float(br.loc[br.overlap, key].mean()),
                    "nonoverlap": float(br.loc[~br.overlap, key].mean())}
    results[label] = res
    print(label, json.dumps(res))

(OUT / "stacking_table.json").write_text(json.dumps(results, indent=1))
pct = lambda v: f"{v * 100:.1f}%"
head = "".join(f'<th colspan="3" class="grp">{s} set</th>' for s, _ in SPLITS)
sub = "".join('<th>All pairs</th><th>Overlapping</th><th>Not overlapping</th>' for _ in SPLITS)
body = ""
for key, name in METHODS:
    cells = "".join(f"<td>{pct(results[s][key][k])}</td>" for s, _ in SPLITS for k in ("all", "overlap", "nonoverlap"))
    body += f'<tr class="{"m" if key != "random" else ""}"><td>{name}</td>{cells}</tr>'
note = " ".join(
    f"{s}: {results[s]['n_posters']:,} posters, {results[s]['n_pairs']:,} pairs ({results[s]['n_overlap'] / results[s]['n_pairs']:.0%} overlapping)."
    for s, _ in SPLITS)
html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;background:#fff;font:15px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif;color:#0b0b0b;padding:22px 26px}}
h2{{font-size:18px;margin:0 0 10px}} table{{border-collapse:collapse;margin-bottom:8px}}
th,td{{padding:6px 14px;border-bottom:1px solid #e1e0d9;text-align:right;font-variant-numeric:tabular-nums}}
th:first-child,td:first-child{{text-align:left}} th{{color:#52514e;font-weight:600}}
th.grp{{text-align:center;color:#0b0b0b;border-bottom:1.5px solid #c3c2b7}}
tr.sub th{{border-bottom:1.5px solid #c3c2b7}} td.sep, th.sep{{border-left:1px solid #e1e0d9}}
tr.m td{{font-weight:700}} p{{color:#52514e;font-size:12.5px;margin:4px 0 0;max-width:900px}}
</style></head><body>
<h2>Predicting stacking order: pairwise accuracy (which of two elements is drawn on top)</h2>
<table><tr><th></th>{head}</tr><tr class="sub"><th>Method</th>{sub}</tr>{body}</table>
<p>50% = guessing. {note} Elements are shuffled and the slot embedding is removed, so the true order cannot leak into the input.</p>
</body></html>"""
(OUT / "stacking_table.html").write_text(html, encoding="utf-8")
print("wrote", OUT / "stacking_table.html")

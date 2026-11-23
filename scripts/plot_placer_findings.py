#!/usr/bin/env python3
"""Figure for the 2026-11-24 meeting: relation-aware text placement (scripts/relation_placer.py) vs the model alone.

A: text-to-text structure of the placed texts (one random order per test poster) vs real posters;
B: how much the placement order matters (every order): random - best and worst - best, 95% CIs.
Colours follow the deck: model alone = orange (no-render model), relation-aware = violet (yellow fails next to orange
for normal vision), real posters = grey.
Usage: python scripts/plot_placer_findings.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("notes/figures_2026-11-24")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ORANGE, VIOLET = "#eb6834", "#6250d6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = json.load(open("evaluations/relation_placer/single_order_test_summary.json"))
    a = json.load(open("evaluations/relation_placer/allorders_model_inputs_summary.json"))
    alone, rel = s["means"]["model alone"], s["means"]["model inputs @ 0.7"]
    real = {"aligned": 0.586, "stacked": 0.246, "overlap": 0.038}  # text-structure check, real test posters

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 3.7), gridspec_kw={"width_ratios": [1.35, 1]})
    metrics = [("aligned", "aligned with another text\n(shared edge, no overlap)"), ("stacked", "stacked\n(directly above/below)"),
               ("overlap", "overlapping another text")]
    series = [("Real posters", real, INK2), ("Model alone", alone, ORANGE), ("Relation-aware placer", rel, VIOLET)]
    h = 0.26
    for j, (label, vals, col) in enumerate(series):
        for i, (k, _) in enumerate(metrics):
            y = len(metrics) - 1 - i + (1 - j) * h
            a1.barh(y, vals[k] * 100, height=h - 0.05, color=col, label=label if i == 0 else None)
            a1.text(vals[k] * 100 + 0.8, y, f"{vals[k] * 100:.0f}%", va="center", color=INK2, fontsize=9)
    a1.set_yticks(range(len(metrics)))
    a1.set_yticklabels([m[1] for m in metrics][::-1])
    a1.set_xlim(0, 70)
    a1.set_xlabel("share of text pairs (%)")
    a1.grid(axis="x", color=GRID, linewidth=0.8)
    a1.set_axisbelow(True)
    a1.legend(frameon=False, loc="lower right", fontsize=9)
    err = (rel["error"] - alone["error"]) / alone["error"] * 100
    a1.set_title(f"A. Text structure (1,542 test posters, one random order)\nposition error {alone['error']:.4f} → "
                 f"{rel['error']:.4f} (+{err:.1f}%)", loc="left", fontsize=10.5)

    rows = [("random − best", "random - best"), ("worst − best", "worst - best")]
    for i, (label, k) in enumerate(rows):
        for j, (name, key, col) in enumerate((("Model alone", "model alone", ORANGE),
                                              ("Relation-aware placer", "relation-aware", VIOLET))):
            y = len(rows) - 1 - i + (0.15 if j == 0 else -0.15)
            mean, lo, hi = a[k][key]
            a2.plot([lo, hi], [y, y], color=col, linewidth=1.5)
            a2.scatter(mean, y, s=55, color=col, zorder=3, label=name if i == 0 else None)
            a2.text(hi + 0.0006, y, f"{mean:.3f}", va="center", color=INK2, fontsize=9)
    a2.set_yticks(range(len(rows)))
    a2.set_yticklabels([r[0] for r in rows][::-1])
    a2.set_ylim(-0.6, 1.6)
    a2.set_xlim(0, 0.033)
    a2.set_xlabel("error difference between orders\n(box centre, fraction of canvas; 95% CI)")
    a2.grid(axis="x", color=GRID, linewidth=0.8)
    a2.set_axisbelow(True)
    a2.legend(frameon=False, loc="lower right", fontsize=9)
    a2.set_title("B. How much order matters\n(every order of every poster)", loc="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_relation_placer.png", dpi=200)
    print("saved", OUT / "fig4_relation_placer.png")


if __name__ == "__main__":
    main()

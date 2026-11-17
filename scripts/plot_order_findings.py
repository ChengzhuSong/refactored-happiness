#!/usr/bin/env python3
"""Figures for the 2026-11-19 meeting handout (text placement order, image reliance, spatial features).

Reads evaluations/order_pilot_compare.json (every-order pilots) and evaluations/image_swap_v2/summary.json (swap test,
same 1,542 test posters). Writes PNGs to notes/figures_2026-11-19/.
Colours follow the model in every figure (old = blue, no-render = orange, spatial = aqua; reference palette slots 1-3,
checked for colour-blind separation); marker shapes / labels carry identity too.
Usage: python scripts/plot_order_findings.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("notes/figures_2026-11-19")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False})


def style(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_order(c):
    rows = [("Old model (size given)", "size given", BLUE, True),
            ("New model, seed 42", "size hidden, no render", ORANGE, True),
            ("New model, seed 43", "size hidden, no render, seed 43", ORANGE, False),
            ("Spatial model", "size hidden, no render + spatial patches", AQUA, True)]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    marks = [("best", "best order", "o"), ("random", "random order (mean of all orders)", "D"),
             ("all_at_once", "all at once (no other texts)", "s"), ("worst", "worst order", "v")]
    for i, (label, key, col, filled) in enumerate(rows):
        y = len(rows) - 1 - i
        e = c[key]["error"]
        ax.plot([e["best"], e["worst"]], [y, y], color=col, linewidth=2, solid_capstyle="round", zorder=1)
        for k, _, m in marks:  # all-at-once drawn just below the line so it never hides the random-order marker
            ax.scatter(e[k], y - (0.22 if k == "all_at_once" else 0), marker=m, s=56, zorder=3,
                       edgecolor=SURFACE if filled else col, linewidth=1.5, facecolor=col if filled else SURFACE)
        ax.text(0.162, y, f"random − best = {e['random'] - e['best']:.3f}", va="center", ha="left", color=INK2, fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xlim(0.06, 0.205)
    ax.set_xlabel("mean text position error (box centre, fraction of canvas)")
    handles = [plt.Line2D([], [], marker=m, linestyle="", color=INK2, markersize=7, label=l) for _, l, m in marks]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.42, -0.24), ncol=2, frameon=False, fontsize=9)
    ax.set_title("Placing texts one at a time, in every order (1,542 test posters, 2–6 texts)", loc="left",
                 fontsize=11, color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_order_effect.png", dpi=200)


def fig_movement(s):
    changes = [("true_texts", "other texts added\n(at their true spots)"), ("bg", "background picture\nswapped"),
               ("deco", "one element swapped\n(content + box)"), ("noimg", "all images\nremoved")]
    models = [("old", "Old model", BLUE), ("new", "New model", ORANGE), ("spatial", "Spatial model", AQUA)]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    h = 0.26
    for j, (m, label, col) in enumerate(models):
        mv = s[m]["movement (center, canvas fraction)"]
        for i, (k, _) in enumerate(changes):
            y = len(changes) - 1 - i + (1 - j) * h
            mean, lo, hi = mv[k][:3]
            ax.barh(y, mean, height=h - 0.04, color=col, label=label if i == 0 else None)
            ax.plot([lo, hi], [y, y], color=INK, linewidth=1)
    ax.set_yticks(range(len(changes)))
    ax.set_yticklabels([c[1] for c in changes][::-1])
    ax.set_xlabel("how far the texts move (box centre, fraction of canvas; 95% CI)")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("What moves a text's predicted position (each text placed alone)", loc="left", fontsize=11)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_what_moves_texts.png", dpi=200)


def fig_free_space(s):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})
    occ = s["sanity_original_images"]["occlusion"]
    rows = [("designer layout", "designer", INK2, "o", True), ("random positions", "random positions", INK2, "X", True),
            ("Old model", "old model", BLUE, "o", True), ("New model, seed 42", "new model", ORANGE, "o", True),
            ("New model, seed 43", "new43 model", ORANGE, "o", False), ("Spatial model", "spatial model", AQUA, "o", True)]
    for i, (label, k, col, m, filled) in enumerate(rows):
        y = len(rows) - 1 - i
        mean, lo, hi = occ[k][:3]
        a1.plot([lo, hi], [y, y], color=col, linewidth=1.5)
        a1.scatter(mean, y, marker=m, s=60, color=col if filled else SURFACE, edgecolor=col, linewidth=1.5, zorder=3)
        a1.text(hi + 0.02, y, f"{mean:.2f}", va="center", color=INK2, fontsize=9)
    a1.set_yticks(range(len(rows)))
    a1.set_yticklabels([r[0] for r in rows][::-1])
    a1.set_xlim(0.3, 1.15)
    a1.set_xlabel("saliency under the texts / image mean\n(lower = calmer spot; 95% CI)")
    a1.set_title("A. Original posters", loc="left", fontsize=11)
    style(a1)

    diffs = [("Old model", "old", BLUE, True), ("New model, seed 42", "new", ORANGE, True),
             ("New model, seed 43", "new43", ORANGE, False), ("Spatial model", "spatial", AQUA, True)]
    for i, (label, k, col, filled) in enumerate(diffs):
        y = len(diffs) - 1 - i
        mean, lo, hi = s[k]["bg swap: occlusion adapted - stale"][:3]
        a2.plot([lo, hi], [y, y], color=col, linewidth=1.5)
        a2.scatter(mean, y, s=60, color=col if filled else SURFACE, edgecolor=col, linewidth=1.5, zorder=3)
    a2.axvline(0, color=INK2, linewidth=1)
    a2.set_yticks(range(len(diffs)))
    a2.set_yticklabels([d[0] for d in diffs][::-1])
    a2.set_xlabel("re-placed − left at old spots\n(< 0: moved to calmer spots; 95% CI)")
    a2.set_title("B. Background picture swapped", loc="left", fontsize=11)
    style(a2)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_free_space.png", dpi=200)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = json.load(open("evaluations/order_pilot_compare.json"))
    s = json.load(open("evaluations/image_swap_v2/summary.json"))
    fig_order(c)
    fig_movement(s)
    fig_free_space(s)
    print("saved to", OUT)


if __name__ == "__main__":
    main()

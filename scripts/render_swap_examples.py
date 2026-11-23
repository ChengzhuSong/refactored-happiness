#!/usr/bin/env python3
"""Simple 4-panel sheets for the image swap test (2026-11-20): original design | background swapped | element swapped |
all images removed, with the texts placed by one model (each text placed alone, as in scripts/image_swap_test.py).

The swaps are rebuilt by replaying image_swap_test.py's random draws (same seed and poster order) and checked against
the donors recorded in <run-dir>/per_poster.csv for every poster before anything is drawn.
Usage: python scripts/render_swap_examples.py [--run-dir evaluations/image_swap] [--model new] [posters ...]
       (default posters: those with a sheet in <run-dir>/examples)
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.image_swap_test import BG, LABELS, MODELS, PHOTO_TYPES, PIC, SHAPE, TEXT, PatchEncoder, key  # noqa: E402
from scripts.order_common import PositionSetup  # noqa: E402
from scripts.render_order_examples import PANEL_H, background, font, panel  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("posters", type=int, nargs="*")
    p.add_argument("--run-dir", default="evaluations/image_swap")
    p.add_argument("--model", default="new", choices=list(MODELS))
    p.add_argument("--seed", type=int, default=20261113)
    p.add_argument("--out-dir", default=None, help="default: <run-dir>/examples_4panel")
    return p.parse_args()


def plan_swaps(S0, el_by, posters, seed):
    """replay image_swap_test.py's random choices; returns {poster: (bg_swap or None, deco_swap or None)}"""
    rng = np.random.default_rng(seed)
    f = S0.fields
    pos_s, pos_e = f["pos"]["offset"]
    size_s, size_e = f["size"]["offset"]
    ang_s, ang_e = f["angle"]["offset"]
    op_s, op_e = f["opacity"]["offset"]
    canvas = S0.canvas_all
    aspect = np.log(canvas[:, 0] / canvas[:, 1])
    size_all = np.asarray(S0.x_all[:, :, size_s:size_e])
    area = np.clip(size_all[..., 0], 0, None) * np.clip(size_all[..., 1], 0, None) / (canvas[:, None, 0] * canvas[:, None, 1])
    valid = S0.mask_all == 1
    bg_pool = [(q, s) for q, s in zip(*np.nonzero(valid & (S0.group == BG) & np.isin(S0.type_all, PHOTO_TYPES)))]
    deco_pool = {g: [(q, s) for q, s in zip(*np.nonzero(valid & (S0.group == g) & (area >= 0.01)))] for g in (PIC, SHAPE)}

    def donor(pool, p):
        cand = [(q, s) for q, s in pool if q != p and abs(aspect[q] - aspect[p]) < np.log(1.1)]
        return cand[rng.integers(len(cand))] if cand else None

    plans = {}
    for p in posters:
        rows = el_by.get(key(S0.poster_ids[p]))
        if rows is None:
            continue
        T = S0.texts(p)
        canvas_px = (canvas[p] * 1000).round().astype(int)
        nontext = [int(s) for s in np.flatnonzero(valid[p] & (S0.group[p] != TEXT))]
        bg_swap = deco_swap = None
        bg_slots = [s for s in nontext if S0.group[p, s] == BG]
        if bg_slots:
            s = max(bg_slots, key=lambda k: area[p, k])
            d = donor(bg_pool, p)
            if d is not None and s < len(rows):
                q, r = d
                xv = np.array(S0.x_all[q, r], dtype=np.float32)
                orig = np.array(S0.x_all[p, s], dtype=np.float32)
                for a, b in ((pos_s, pos_e), (size_s, size_e), (ang_s, ang_e), (op_s, op_e)):
                    xv[a:b] = orig[a:b]
                rows_bg = rows.copy()
                rows_bg.loc[s, "image"] = el_by[key(S0.poster_ids[q])].iloc[r].image
                bg_swap = (s, {"x": xv, "type": int(S0.type_all[q, r])}, rows_bg, f"{q}:{r}")
        deco_slots = [s for s in nontext if S0.group[p, s] in (PIC, SHAPE) and area[p, s] >= 0.01 and s < len(rows)]
        if deco_slots:
            s = deco_slots[rng.integers(len(deco_slots))]
            d = donor(deco_pool[int(S0.group[p, s])], p)
            if d is not None:
                q, r = d
                xv = np.array(S0.x_all[q, r], dtype=np.float32)
                scale = canvas[p] / canvas[q]
                xv[pos_s:pos_e] = xv[pos_s:pos_e] * scale
                xv[size_s:size_e] = xv[size_s:size_e] * scale
                drow = el_by[key(S0.poster_ids[q])].iloc[r]
                rows_de = rows.copy()
                sx, sy = canvas_px / (canvas[q] * 1000)
                rows_de.loc[s, ["image", "left", "top", "width", "height", "angle", "opacity"]] = [
                    drow.image, drow.left * sx, drow.top * sy, drow.width * sx, drow.height * sy, drow.angle, drow.opacity]
                deco_swap = (s, {"x": xv, "type": int(S0.type_all[q, r])}, rows_de, f"{q}:{r}")
        rng.uniform(0, 1, len(T))  # the random reference boxes drawn in image_swap_test.py
        rng.uniform(0, 1, len(T))
        plans[int(p)] = (bg_swap, deco_swap)
    return plans


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir or run_dir / "examples_4panel")
    out_dir.mkdir(parents=True, exist_ok=True)
    posters = args.posters or sorted({int(re.match(r"swap_poster(\d+)", f.name).group(1))
                                      for f in (run_dir / "examples").glob("swap_poster*.png")})
    S0 = PositionSetup(*MODELS["old"])
    S = S0 if args.model == "old" else PositionSetup(*MODELS[args.model])
    el = pd.read_parquet(ROOT / "data/crello/crello_test_elements_per_image_textae_tighttext.parquet",
                         columns=["poster_id", "element_index", "left", "top", "width", "height", "angle", "opacity",
                                  "image", "preview", "text"])
    el["text"] = el.text.fillna("").astype(str)
    el_by = {pid: g.sort_values("element_index").reset_index(drop=True) for pid, g in el.groupby("poster_id")}
    all_posters = pd.read_csv("evaluations/order_pilot/posters_max6.csv").poster_idx.to_numpy()
    plans = plan_swaps(S0, el_by, all_posters, args.seed)
    rec = pd.read_csv(run_dir / "per_poster.csv").set_index("poster_idx")
    mism = sum((str(rec.loc[p, "bg_donor"]) if pd.notna(rec.loc[p, "bg_donor"]) else None) != (b[3] if b else None)
               or (str(rec.loc[p, "deco_donor"]) if pd.notna(rec.loc[p, "deco_donor"]) else None) != (d[3] if d else None)
               for p, (b, d) in plans.items())
    print(f"replayed swaps for {len(plans)} posters; donors differing from {run_dir}/per_poster.csv: {mism}")
    assert mism == 0, "replay does not reproduce the recorded swaps"
    enc = PatchEncoder() if S.patches is not None else None

    for p in posters:
        bg_swap, deco_swap = plans[p]
        assert bg_swap and deco_swap, f"poster {p} has no background or element swap"
        rows = el_by[key(S0.poster_ids[p])]
        T = S0.texts(p)
        W, H = (S0.canvas_all[p] * 1000).round().astype(int)
        others = lambda t: tuple(o for o in T if o != t)
        nontext = [int(s) for s in np.flatnonzero((S0.mask_all[p] == 1) & (S0.group[p] != TEXT))]
        pt = {}
        if enc is not None:
            e = enc([enc.job(bg_swap[2], (W, H)), enc.job(deco_swap[2], (W, H)), ((float(W), float(H)), [])])
            pt = {"bg": e[0], "deco": e[1], "noimg": e[2]}
        base = S.predict(p, [(t, others(t), {}) for t in T], boxes=True)
        pb = S.predict(p, [(t, others(t), {bg_swap[0]: bg_swap[1]}) for t in T], boxes=True, patches=pt.get("bg"))
        pd_ = S.predict(p, [(t, others(t), {deco_swap[0]: deco_swap[1]}) for t in T], boxes=True, patches=pt.get("deco"))
        pn = S.predict(p, [(t, others(t) + tuple(nontext), {}) for t in T], boxes=True, patches=pt.get("noimg"))
        box = lambda a: {t: a[k] for k, t in enumerate(T)}
        sc = PANEL_H / H
        panels = [
            panel(background(rows, W, H), rows, T, box(base), None, "original design", sc),
            panel(background(bg_swap[2], W, H), bg_swap[2], T, box(pb), None, "background swapped", sc),
            panel(background(deco_swap[2], W, H), deco_swap[2], T, box(pd_), None, "element swapped", sc),
            panel(Image.new("RGBA", (W, H), (255, 255, 255, 255)), rows, T, box(pn), None, "all images removed", sc),
        ]
        cols = 2 if W > H * 1.2 else 4  # wide posters: 2 x 2 grid
        pw, ph = panels[0].width, panels[0].height
        n_rows = (len(panels) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * pw + 8 * (cols - 1), n_rows * (ph + 8) + 30), "white")
        for k, pn_ in enumerate(panels):
            sheet.paste(pn_, ((k % cols) * (pw + 8), (k // cols) * (ph + 8)))
        legend = "   ".join(f"{chr(65 + i)} = \"{rows.text[t][:24].replace(chr(10), ' / ')}\"" for i, t in enumerate(T))
        ImageDraw.Draw(sheet).text((4, n_rows * (ph + 8) + 6), f"{LABELS[args.model]}; each text placed alone.   {legend}",
                                   fill=(90, 90, 90), font=font(13))
        path = out_dir / f"swap_poster{p}_{args.model}.png"
        sheet.save(path)
        print("saved", path)


if __name__ == "__main__":
    main()

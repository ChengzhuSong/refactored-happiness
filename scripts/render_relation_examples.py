#!/usr/bin/env python3
"""Show what the text-relation classifier predicts on test posters (2026-11-20; scripts/text_relation_predictor.py).

Per poster: real poster | true relations (computed from the designer's layout = the labels) | relations predicted from
content only (the classifier never sees positions or sizes; boxes are drawn at their true places only so the pairs can
be seen). A pair counts as predicted related when its probability is >= 0.5:
  green solid = predicted related and truly related, red dashed = predicted related but not (false alarm),
  grey dotted = truly related but not predicted (missed).
Posters: random test posters with 3-6 texts and no near-copy in training (fixed seed).
Usage: python scripts/render_relation_examples.py [--n 6] [--score "boosting: model inputs"] [posters ...]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_attribute_influence_maskedattr import load_canvas_sizes, load_poster_ids  # noqa: E402
from scripts.render_order_examples import PANEL_H, background, font  # noqa: E402

GREEN, RED, GREY = (0, 131, 0), (227, 73, 72), (150, 150, 150)
TRUE_COL = {"aligned": (42, 120, 214), "stacked": (27, 175, 122), "both": (98, 80, 214)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("posters", type=int, nargs="*")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261120)
    p.add_argument("--score", default="boosting: model inputs")
    p.add_argument("--out-dir", default="evaluations/text_relations/examples")
    return p.parse_args()


def key(pid):
    s = str(pid)
    return s.split("'")[1] if "'" in s else s


def line(draw, a, b, color, width, style="solid"):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if style == "solid":
        draw.line([tuple(a), tuple(b)], fill=color, width=width)
        return
    on, off = (5 * width, 3 * width) if style == "dashed" else (1.2 * width, 2.2 * width)
    d = np.linalg.norm(b - a)
    u = (b - a) / max(d, 1e-9)
    t = 0.0
    while t < d:
        s, e = a + u * t, a + u * min(t + on, d)
        if style == "dotted":
            r = width * 0.7
            draw.ellipse([s[0] - r, s[1] - r, s[0] + r, s[1] + r], fill=color)
        else:
            draw.line([tuple(s), tuple(e)], fill=color, width=width)
        t += on + off


def layout_image(rows, T, boxes, W, H, scale):
    img = background(rows, W, H)
    draw = ImageDraw.Draw(img)
    lw = max(2, round(2.5 / scale))
    f = font(max(14, round(24 / scale)))
    for i, t in enumerate(T):
        x, y, w, h = boxes[t]
        try:
            crop = Image.open(ROOT / "data/crello" / rows.iloc[t].image).convert("RGBA").resize(
                (max(1, round(w)), max(1, round(h))), Image.Resampling.BICUBIC)
            img.paste(crop, (round(x), round(y)), crop)
        except (FileNotFoundError, OSError):
            pass
        draw.rectangle([x, y, x + w, y + h], outline=(60, 60, 60), width=lw)
        tag = chr(65 + i)
        tw, th = draw.textbbox((0, 0), tag, font=f)[2:]
        draw.rectangle([x, max(0, y - th - 6), x + tw + 8, max(0, y - th - 6) + th + 6], fill=(30, 30, 30))
        draw.text((x + 4, max(0, y - th - 6) + 2), tag, fill="white", font=f)
    return img, draw


def finish(img, title, scale):
    small = img.convert("RGB").resize((round(img.width * scale), PANEL_H), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (small.width, PANEL_H + 46), "white")
    out.paste(small, (0, 0))
    d = ImageDraw.Draw(out)
    for k, ln in enumerate(title.split("\n")):
        d.text((4, PANEL_H + 4 + 20 * k), ln, fill="black", font=font(15))
    return out


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = pd.read_parquet("evaluations/text_relations/test_pair_scores.parquet")
    col = f"score: {args.score} [related]"
    prefix = ROOT / "data/crello/poster_input_test_textae_tighttext"
    x_all = np.load(f"{prefix}_X.npy", mmap_mode="r")
    ids = [key(p) for p in load_poster_ids(f"{prefix}_index.csv")]
    canvas = load_canvas_sizes(str(ROOT / "data/crello"), "test_textae_tighttext", x_all.shape[0], coord_scale=1000.0)
    el = pd.read_parquet(ROOT / "data/crello/crello_test_elements_per_image_textae_tighttext.parquet",
                         columns=["poster_id", "element_index", "left", "top", "width", "height", "angle", "opacity",
                                  "image", "preview", "text"])
    el["text"] = el.text.fillna("").astype(str)
    by = {pid: g.sort_values("element_index").reset_index(drop=True) for pid, g in el.groupby("poster_id")}
    posters = args.posters
    if not posters:
        dup = pd.read_csv("evaluations/image_swap/layout_duplicates.csv")
        clean = set(dup[~dup.layout_duplicate].poster_id)
        n_txt = sc.groupby("poster").size()  # pairs per poster: 3 texts = 3 pairs ... 6 texts = 15 pairs
        cand = [p for p, n in n_txt.items() if 3 <= n <= 15 and ids[p] in clean]
        posters = sorted(np.random.default_rng(args.seed).choice(cand, args.n, replace=False))
    for p in posters:
        g = sc[sc.poster == p]
        rows = by[ids[p]]
        T = sorted(set(g.slot_i) | set(g.slot_j))
        W, H = (canvas[p] * 1000).round().astype(int)
        scale = PANEL_H / H
        boxes = {t: (rows.left[t], rows.top[t], rows.width[t], rows.height[t]) for t in T}
        cen = {t: (boxes[t][0] + boxes[t][2] / 2, boxes[t][1] + boxes[t][3] / 2) for t in T}
        letter = {t: chr(65 + i) for i, t in enumerate(T)}
        lw = max(3, round(4 / scale))
        # true relations
        img_t, d_t = layout_image(rows, T, boxes, W, H, scale)
        for r in g.itertuples():
            kind = "both" if (r.aligned and r.stacked) else "aligned" if r.aligned else "stacked" if r.stacked else None
            if kind:
                line(d_t, cen[r.slot_i], cen[r.slot_j], TRUE_COL[kind], lw)
        # predicted relations
        img_p, d_p = layout_image(rows, T, boxes, W, H, scale)
        notes = []
        f = font(max(13, round(20 / scale)))
        for r in g.itertuples():
            prob = float(g.loc[r.Index, col])
            pred, true = prob >= 0.5, bool(r.related)
            if pred or true:
                style, color = (("solid", GREEN) if pred and true else ("dashed", RED) if pred else ("dotted", GREY))
                line(d_p, cen[r.slot_i], cen[r.slot_j], color, lw, style)
                if pred:
                    mx, my = (np.asarray(cen[r.slot_i]) + np.asarray(cen[r.slot_j])) / 2
                    lab = f"{prob:.2f}"
                    tw, th = d_p.textbbox((0, 0), lab, font=f)[2:]
                    d_p.rectangle([mx - tw / 2 - 3, my - th / 2 - 3, mx + tw / 2 + 3, my + th / 2 + 3], fill="white")
                    d_p.text((mx - tw / 2, my - th / 2), lab, fill=color, font=f)
            kind = "aligned+stacked" if (r.aligned and r.stacked) else "aligned" if r.aligned else "stacked" if r.stacked else "not related"
            verdict = "correct" if pred == true else ("false alarm" if pred else "missed")
            notes.append(f"{letter[r.slot_i]}–{letter[r.slot_j]}: true {kind}, predicted {prob:.2f} → {verdict}")
        prev = Image.open(ROOT / "data/crello" / rows.preview.iloc[0]).convert("RGB")
        prev = prev.resize((round(prev.width * PANEL_H / prev.height), PANEL_H))
        pv = Image.new("RGB", (prev.width, PANEL_H + 46), "white")
        pv.paste(prev, (0, 0))
        ImageDraw.Draw(pv).text((4, PANEL_H + 4), "real poster", fill="black", font=font(15))
        panels = [pv, finish(img_t, "true relations (from the designer's layout)\nblue aligned · teal stacked · violet both", scale),
                  finish(img_p, "predicted from content only (no positions)\ngreen correct · red dashed false alarm · grey dotted missed", scale)]
        legend = ["   ".join(f"{letter[t]} = \"{rows.text[t][:22].replace(chr(10), ' / ')}\"" for t in T)] + notes
        width = sum(x.width for x in panels) + 16
        sheet = Image.new("RGB", (max(width, 900), PANEL_H + 46 + 18 * (len(legend) + 1) + 8), "white")
        x = 0
        for pn in panels:
            sheet.paste(pn, (x, 0))
            x += pn.width + 8
        d = ImageDraw.Draw(sheet)
        for k, ln in enumerate(legend):
            d.text((4, PANEL_H + 52 + 18 * k), ln, fill=(40, 40, 40) if k == 0 else (90, 90, 90), font=font(13))
        path = out_dir / f"relations_poster{p}.png"
        sheet.save(path)
        print("saved", path)


if __name__ == "__main__":
    main()

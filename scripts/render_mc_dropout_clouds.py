#!/usr/bin/env python3
"""What "distribution" does the point-regression position model have? (2026-11-13)

The model outputs one box center per text. The only spread we can get without retraining is Monte Carlo dropout:
the same input run N times with dropout on. For each text placed ALONE (no other text on the poster), this draws:
the N sampled centers (dots), the normal prediction (cross) and the true center (ring), in the text's colour, on the
non-text elements at their true positions. Prints alone error vs dropout spread per text, and over all test texts
(features from scripts/order_reliability.py) how spread relates to error.
Usage: python scripts/render_mc_dropout_clouds.py 4 421 [--samples 100]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.order_common import DEFAULT_CKPT, PositionSetup  # noqa: E402
from scripts.render_order_examples import COLORS, PANEL_H, background, font  # noqa: E402

MODELS = {
    "old model (size given)": (DEFAULT_CKPT, "test_textae_tighttext"),
    "new model (size hidden, no render)": ("checkpoints/order_sizehidden_norender_s42/best_epoch.pth", "test_textae_tighttext"),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("posters", type=int, nargs="+")
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--out-dir", default="evaluations/order_pilot/examples")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(0)
    el = pd.read_parquet(ROOT / "data/crello/crello_test_elements_per_image_textae_tighttext.parquet",
                         columns=["poster_id", "element_index", "left", "top", "width", "height", "angle", "opacity",
                                  "image", "preview", "text"])
    setups = {name: PositionSetup(ckpt, split) for name, (ckpt, split) in MODELS.items()}
    for p in args.posters:
        S0 = next(iter(setups.values()))
        pid = str(S0.poster_ids[p])
        pid = pid.split("'")[1] if "'" in pid else pid
        rows = el[el.poster_id == pid].sort_values("element_index").reset_index(drop=True)
        rows["text"] = rows.text.fillna("").astype(str)
        T = S0.texts(p)
        W, H = (S0.canvas_all[p] * 1000).round().astype(int)
        scale = PANEL_H / H
        bg = background(rows, W, H)
        panels = []
        print(f"poster {p}: " + "   ".join(f"{chr(65 + i)} = \"{rows.text[t][:30].replace(chr(10), ' / ')}\""
                                             for i, t in enumerate(T)))
        for name, S in setups.items():
            canvas = S.canvas_all[p]
            img = bg.copy()
            draw = ImageDraw.Draw(img)
            r = max(3, round(2.5 / scale))
            for i, t in enumerate(T):
                c = COLORS[i % len(COLORS)]
                alone_row = (t, tuple(o for o in T if o != t), {})
                point = S.predict(p, [alone_row], boxes=True)[0]
                mc = S.predict(p, [alone_row] * args.samples, dropout=True, boxes=True)
                centers = (mc[:, :2] + mc[:, 2:] / 2) * 1000
                for cx, cy in centers:
                    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c + (110,))
                px, py = (point[:2] + point[2:] / 2) * 1000
                k = 4 * r
                draw.line([px - k, py - k, px + k, py + k], fill=c, width=r)
                draw.line([px - k, py + k, px + k, py - k], fill=c, width=r)
                tx, ty = (S.gt(p, t) + S.size(p, t) / 2) * 1000
                draw.ellipse([tx - 3 * k, ty - 3 * k, tx + 3 * k, ty + 3 * k], outline=c, width=r)
                draw.text((tx + 3 * k, ty - 3 * k), chr(65 + i), fill=c, font=font(round(28 / scale)))
                err = np.mean(np.abs((point[:2] + point[2:] / 2) - (S.gt(p, t) + S.size(p, t) / 2)) / canvas)
                spread = np.mean(centers.std(0) / 1000 / canvas)
                print(f"  {name:36s} {chr(65 + i)}: alone error {err:.3f}   dropout spread {spread:.3f}")
            small = img.convert("RGB").resize((round(W * scale), PANEL_H), Image.Resampling.LANCZOS)
            out = Image.new("RGB", (small.width, PANEL_H + 30), "white")
            out.paste(small, (0, 0))
            ImageDraw.Draw(out).text((4, PANEL_H + 6), name, fill="black", font=font(15))
            panels.append(out)
        sheet = Image.new("RGB", (sum(x.width for x in panels) + 10 * (len(panels) - 1), PANEL_H + 30 + 26), "white")
        x = 0
        for pn in panels:
            sheet.paste(pn, (x, 0))
            x += pn.width + 10
        ImageDraw.Draw(sheet).text(
            (4, PANEL_H + 34), f"each text placed alone: ring = true center, cross = prediction, dots = {args.samples} "
            "dropout samples", fill=(90, 90, 90), font=font(13))
        path = Path(args.out_dir) / f"mc_dropout_poster{p}.png"
        sheet.save(path)
        print("  saved", path)

    f = ROOT / "evaluations/order_reliability/features_test.parquet"
    if f.exists():
        d = pd.read_parquet(f)
        spread = (d.mc_sx + d.mc_sy) / 2
        print(f"\nold model, all {len(d)} test texts placed alone: median error {d.alone_error.median():.3f}, "
              f"median dropout spread {spread.median():.4f} (error / spread = {d.alone_error.median() / spread.median():.0f}x); "
              f"Spearman(spread, error) = {spearmanr(spread, d.alone_error)[0]:.2f}")
        q = pd.qcut(spread, 4, labels=["most certain 25%", "2nd", "3rd", "least certain 25%"])
        print(d.groupby(q, observed=True).alone_error.agg(["median", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()

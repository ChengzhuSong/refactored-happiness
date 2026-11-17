#!/usr/bin/env python3
"""How much do the other texts help? Random example posters (2026-11-13).

For randomly chosen pilot posters (2..6 texts), every text is predicted on its own in two conditions:
  removed = the other texts are left out of the poster (what the first text of any order sees),
  true    = the other texts are present at their TRUE boxes (perfect context: the best any order could give),
by the old model (size given) and the new size-hidden no-render model (which also predicts the box size).
Panels: real poster | true layout | old: removed | old: true context | new: removed | new: true context.
Each panel shows all texts, but each was predicted separately. Error = mean box-center error / canvas.
Usage: python scripts/render_context_examples.py [--n 4] [--seed 20261113] [posters ...]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.order_common import DEFAULT_CKPT, PositionSetup  # noqa: E402
from scripts.render_order_examples import PANEL_H, background, font, panel  # noqa: E402

MODELS = {
    "old": (DEFAULT_CKPT, "test_textae_tighttext"),
    "new": ("checkpoints/order_sizehidden_norender_s42/best_epoch.pth", "test_textae_tighttext"),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("posters", type=int, nargs="*")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261113)
    p.add_argument("--out-dir", default="evaluations/order_pilot/examples")
    return p.parse_args()


def center_error(S, p, boxes):
    cv = S.canvas_all[p]
    return float(np.mean([np.abs((b[:2] + b[2:] / 2) - (S.gt(p, t) + S.size(p, t) / 2)) / cv for t, b in boxes.items()]))


def main():
    args = parse_args()
    pilot = pd.read_csv("evaluations/order_pilot/posters_max6.csv")
    posters = args.posters or sorted(np.random.default_rng(args.seed).choice(pilot.poster_idx, args.n, replace=False))
    el = pd.read_parquet(ROOT / "data/crello/crello_test_elements_per_image_textae_tighttext.parquet",
                         columns=["poster_id", "element_index", "left", "top", "width", "height", "angle", "opacity",
                                  "image", "preview", "text"])
    setups = {k: PositionSetup(c, s) for k, (c, s) in MODELS.items()}
    out_dir = Path(args.out_dir)
    for p in posters:
        S0 = setups["old"]
        pid = str(S0.poster_ids[p])
        pid = pid.split("'")[1] if "'" in pid else pid
        rows = el[el.poster_id == pid].sort_values("element_index").reset_index(drop=True)
        rows["text"] = rows.text.fillna("").astype(str)
        T = S0.texts(p)
        W, H = (S0.canvas_all[p] * 1000).round().astype(int)
        scale = PANEL_H / H
        bg = background(rows, W, H)
        prev = Image.open(ROOT / "data/crello" / rows.preview.iloc[0]).convert("RGB")
        prev = prev.resize((round(prev.width * PANEL_H / prev.height), PANEL_H))
        pv = Image.new("RGB", (prev.width, PANEL_H + 46), "white")
        pv.paste(prev, (0, 0))
        ImageDraw.Draw(pv).text((4, PANEL_H + 4), "real poster", fill="black", font=font(15))
        truth = {t: np.concatenate([S0.gt(p, t), S0.size(p, t)]) for t in T}
        panels = [pv, panel(bg, rows, T, truth, None, "true layout", scale)]
        line = f"poster {p}: {len(T)} texts"
        for key, label in (("old", "old model"), ("new", "new model")):
            S = setups[key]
            removed = dict(zip(T, S.predict(p, [(t, tuple(o for o in T if o != t), {}) for t in T], boxes=True)))
            true_ctx = dict(zip(T, S.predict(p, [(t, (), {}) for t in T], boxes=True)))
            er, et = center_error(S, p, removed), center_error(S, p, true_ctx)
            panels.append(panel(bg, rows, T, removed, None, f"{label}: other texts removed\nerror {er:.3f}", scale))
            panels.append(panel(bg, rows, T, true_ctx, None, f"{label}: others at true spots\nerror {et:.3f}", scale))
            line += f" | {label}: removed {er:.3f} -> true context {et:.3f}"
        print(line)
        legend = "   ".join(f"{chr(65 + i)} = \"{rows.text[t][:26].replace(chr(10), ' / ')}\"" for i, t in enumerate(T))
        note = ("Each text predicted separately (others removed / others at their true boxes). "
                "Old model: size given. New model: size hidden, no render embedding (box size is predicted too).")
        total_w = sum(x.width for x in panels) + 8 * (len(panels) - 1)
        sheet = Image.new("RGB", (total_w, PANEL_H + 46 + 56), "white")
        x = 0
        for pn in panels:
            sheet.paste(pn, (x, 0))
            x += pn.width + 8
        d = ImageDraw.Draw(sheet)
        d.text((4, PANEL_H + 50), legend, fill="black", font=font(15))
        d.text((4, PANEL_H + 72), note, fill=(90, 90, 90), font=font(13))
        path = out_dir / f"context_example_poster{p}.png"
        sheet.save(path)
        print("  saved", path)


if __name__ == "__main__":
    main()

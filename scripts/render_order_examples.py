#!/usr/bin/env python3
"""Render example posters from the every-order pilot (2026-11-13): the same poster with its texts placed by different
orders (old size-given position model by default). Non-text elements are drawn at their true positions from the
Crello element images; each text is its tight crop pasted at the predicted top-left corner with its (given) size,
outlined in the text's colour and numbered by its step in the order.

Panels: real poster (Crello preview) | true layout | all at once | worst order | net influence first | oracle easy
first | best order; the error under each panel is the pilot's (mean box-center error / canvas).
Usage: python scripts/render_order_examples.py 4 [more poster indices] [--out-dir evaluations/order_pilot/examples]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.order_common import DEFAULT_CKPT, PositionSetup  # noqa: E402

COLORS = [(220, 40, 40), (30, 90, 220), (20, 150, 60), (240, 140, 0), (140, 60, 200), (0, 150, 160)]
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
PANEL_H = 440


def font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("posters", type=int, nargs="+")
    p.add_argument("--model-ckpt", default=DEFAULT_CKPT)
    p.add_argument("--split", default="test_textae_tighttext")
    p.add_argument("--pilot-dir", default="evaluations/order_pilot")
    p.add_argument("--out-dir", default="evaluations/order_pilot/examples")
    return p.parse_args()


def place(S, p, T, seq):
    """texts placed one at a time in `seq`; returns {slot: box (left, top, w, h)} in canvas px / 1000"""
    preds = {}
    for t in seq:
        rows = [(t, tuple(o for o in T if o not in preds and o != t), {s: preds[s] for s in preds})]
        preds[t] = S.predict(p, rows, boxes=True)[0]
    return preds


def alone_and_influence(S, p, T):
    alone = dict(zip(T, S.predict(p, [(t, tuple(o for o in T if o != t), {}) for t in T], boxes=True)))
    canvas = np.maximum(S.canvas_all[p], 1e-9)
    center = lambda b: b[:2] + 0.5 * b[2:]
    pairs = [(a, b) for a in T for b in T if a != b]
    pp = S.predict(p, [(b, tuple(o for o in T if o not in (a, b)), {a: alone[a]}) for a, b in pairs], boxes=True)
    move = {(a, b): float(np.mean(np.abs(center(v) - center(alone[b])) / canvas)) for (a, b), v in zip(pairs, pp)}
    net = {a: np.mean([move[(a, b)] for b in T if b != a]) - np.mean([move[(b, a)] for b in T if b != a]) for a in T}
    return alone, net


def error(S, p, boxes):
    canvas = np.maximum(S.canvas_all[p], 1e-9)
    return float(np.mean([np.abs((boxes[t][:2] + boxes[t][2:] / 2) - (S.gt(p, t) + S.size(p, t) / 2)) / canvas
                          for t in boxes]))


def background(rows, W, H):
    img = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    for r in rows.itertuples():
        if r.text:
            continue
        try:
            el = Image.open(ROOT / "data/crello" / r.image).convert("RGBA")
        except (FileNotFoundError, OSError):
            continue
        w, h = max(1, round(r.width)), max(1, round(r.height))
        el = el.resize((w, h), Image.Resampling.BICUBIC)
        if r.angle:
            el = el.rotate(-r.angle, expand=True, resample=Image.Resampling.BICUBIC)
        if r.opacity < 1:
            el.putalpha(el.getchannel("A").point(lambda v: int(v * r.opacity)))
        x = round(r.left + (w - el.width) / 2)
        y = round(r.top + (h - el.height) / 2)
        img.alpha_composite(el, (x, y)) if x >= 0 and y >= 0 else img.paste(el, (x, y), el)
    return img


def panel(bg, rows, slots, boxes, order, title, scale):
    img = bg.copy()
    W, H = img.size
    draw = ImageDraw.Draw(img)
    for i, t in enumerate(slots):
        r = rows.iloc[t]
        x, y, w, h = (np.asarray(boxes[t]) * 1000).tolist()
        try:
            crop = Image.open(ROOT / "data/crello" / r.image).convert("RGBA").resize(
                (max(1, round(w)), max(1, round(h))), Image.Resampling.BICUBIC)
            img.paste(crop, (round(x), round(y)), crop)
        except (FileNotFoundError, OSError):
            pass
        c = COLORS[i % len(COLORS)]
        lw = max(3, round(4 / scale))
        draw.rectangle([x, y, x + w, y + h], outline=c, width=lw)
        tag = f"{chr(65 + i)}{order.index(t) + 1}" if order else chr(65 + i)
        f = font(max(14, round(26 / scale)))
        tw, th = draw.textbbox((0, 0), tag, font=f)[2:]
        bx, by = max(0, x), max(0, y - th - 6)
        draw.rectangle([bx, by, bx + tw + 8, by + th + 6], fill=c)
        draw.text((bx + 4, by + 2), tag, fill="white", font=f)
    small = img.convert("RGB").resize((round(W * scale), PANEL_H), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (small.width, PANEL_H + 46), "white")
    out.paste(small, (0, 0))
    d = ImageDraw.Draw(out)
    for k, line in enumerate(title.split("\n")):
        d.text((4, PANEL_H + 4 + 20 * k), line, fill="black", font=font(15))
    return out


def main():
    args = parse_args()
    S = PositionSetup(args.model_ckpt, args.split)
    el = pd.read_parquet(ROOT / "data/crello/crello_test_elements_per_image_textae_tighttext.parquet",
                         columns=["poster_id", "element_index", "left", "top", "width", "height", "angle", "opacity",
                                  "image", "preview", "text"])
    pilot = pd.read_csv(Path(args.pilot_dir) / "posters_max6.csv").set_index("poster_idx")
    orders = pd.read_parquet(Path(args.pilot_dir) / "all_orders_max6.parquet")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in args.posters:
        pid = str(S.poster_ids[p])
        pid = pid.split("'")[1] if "'" in pid else pid
        rows = el[el.poster_id == pid].sort_values("element_index").reset_index(drop=True)
        rows["text"] = rows.text.fillna("").astype(str)
        T = S.texts(p)
        W, H = (S.canvas_all[p] * 1000).round().astype(int)
        scale = PANEL_H / H
        alone, net = alone_and_influence(S, p, T)
        alone_err = {t: error(S, p, {t: alone[t]}) for t in T}
        po = orders[orders.poster_idx == p].sort_values("error")
        parse = lambda s: tuple(int(v) for v in s.split("-"))
        seqs = {
            "worst order": parse(po.order.iloc[-1]),
            "net influence first": tuple(sorted(T, key=lambda t: (-net[t], t))),
            "oracle: easy first": tuple(sorted(T, key=lambda t: (alone_err[t], t))),
            "best order": parse(po.order.iloc[0]),
        }
        bg = background(rows, W, H)
        letter = {t: chr(65 + i) for i, t in enumerate(T)}
        panels = []
        prev = Image.open(ROOT / "data/crello" / rows.preview.iloc[0]).convert("RGB")
        prev = prev.resize((round(prev.width * PANEL_H / prev.height), PANEL_H))
        pv = Image.new("RGB", (prev.width, PANEL_H + 46), "white")
        pv.paste(prev, (0, 0))
        ImageDraw.Draw(pv).text((4, PANEL_H + 4), "real poster", fill="black", font=font(15))
        panels.append(pv)
        truth = {t: np.concatenate([S.gt(p, t), S.size(p, t)]) for t in T}
        panels.append(panel(bg, rows, T, truth, None, "true layout\n(letters = texts)", scale))
        panels.append(panel(bg, rows, T, alone, None, f"all at once (no order)\nerror {error(S, p, alone):.3f}", scale))
        print(f"poster {p} ({pid}): texts", {letter[t]: rows.text[t][:40].replace(chr(10), ' / ') for t in T})
        print("  alone error", {letter[t]: round(alone_err[t], 3) for t in T}, " net influence",
              {letter[t]: round(net[t] * 100, 1) for t in T})
        for name, seq in seqs.items():
            boxes = place(S, p, T, seq)
            e = error(S, p, boxes)
            stored = po.set_index("order").error.get("-".join(map(str, seq)))
            assert stored is None or abs(stored - e) < 1e-6, (name, stored, e)
            panels.append(panel(bg, rows, T, boxes, list(seq),
                                f"{name}: {'→'.join(letter[t] for t in seq)}\nerror {e:.3f}", scale))
            print(f"  {name}: {'->'.join(letter[t] for t in seq)} error {e:.3f}")
        r = pilot.loc[p]
        legend = "   ".join(f"{letter[t]} = \"{rows.text[t][:28].replace(chr(10), ' / ')}\"" for t in T)
        legend2 = (f"Number after the letter = step at which the text was placed. Old model (size given). "
                   f"Random order (mean of all {int(r.n_orders)}): {r.random:.3f}")
        total_w = sum(pn.width for pn in panels) + 8 * (len(panels) - 1)
        sheet = Image.new("RGB", (total_w, PANEL_H + 46 + 56), "white")
        x = 0
        for pn in panels:
            sheet.paste(pn, (x, 0))
            x += pn.width + 8
        d = ImageDraw.Draw(sheet)
        d.text((4, PANEL_H + 50), legend, fill="black", font=font(15))
        d.text((4, PANEL_H + 72), legend2, fill=(90, 90, 90), font=font(14))
        path = out_dir / f"order_example_poster{p}.png"
        sheet.save(path)
        print("  saved", path)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Before/after examples for the relation-aware placer (2026-11-23): real poster | model alone | relation-aware, with the
SAME random placement order. Violet lines join a text to the already-placed partner it was placed relative to.
Posters: random test posters (3-6 texts, no near-copy in training) among those where the placer used at least one
relation (otherwise both panels are identical). Numbers per panel: centre error, share of text pairs cleanly aligned,
share overlapping.
Usage: python scripts/render_placer_examples.py [--n 4]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.order_common import PositionSetup  # noqa: E402
from scripts.relation_placer import CKPT, Relations, adjust, place, scores  # noqa: E402
from scripts.render_order_examples import PANEL_H, background, font, panel  # noqa: E402

VIOLET = (98, 80, 214)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument("--tag", default="model inputs")
    p.add_argument("--out-dir", default="evaluations/relation_placer/examples")
    p.add_argument("--any", action="store_true", help="plain random test posters: no filter on texts, duplicates or "
                   "whether a relation was used")
    return p.parse_args()


def key(pid):
    s = str(pid)
    return s.split("'")[1] if "'" in s else s


def place_with_links(S, p, seq, rel, cutoff, tag):
    placed, links, T = {}, [], list(seq)
    for t in seq:
        m = S.predict(p, [(t, tuple(o for o in T if o not in placed and o != t), dict(placed))], boxes=True)[0]
        cand = [(rel.get(p, t, u, tag), u) for u in placed]
        cand = [(r, u) for r, u in cand if r is not None and r["related"] >= cutoff]
        if cand:
            r, u = max(cand, key=lambda c: c[0]["related"])
            links.append((t, u, r["stacked"] >= 0.5))
        placed[t] = adjust(p, t, m, placed, rel, cutoff, tag, S.canvas_all[p])
    return placed, links


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cutoff = json.load(open("evaluations/relation_placer/chosen_cutoffs.json"))["chosen_cutoffs"][args.tag]
    S = PositionSetup(CKPT, "test_textae_tighttext")
    rel = Relations("test")
    el = pd.read_parquet(ROOT / "data/crello/crello_test_elements_per_image_textae_tighttext.parquet",
                         columns=["poster_id", "element_index", "left", "top", "width", "height", "angle", "opacity",
                                  "image", "preview", "text"])
    el["text"] = el.text.fillna("").astype(str)
    by = {pid: g.sort_values("element_index").reset_index(drop=True) for pid, g in el.groupby("poster_id")}
    dup = pd.read_csv("evaluations/image_swap/layout_duplicates.csv")
    clean = set(dup[~dup.layout_duplicate].poster_id)
    pilot = pd.read_csv("evaluations/order_pilot/posters_max6.csv")
    cand = [int(p) for p, n in zip(pilot.poster_idx, pilot.n_texts)
            if args.any or (3 <= n <= 6 and key(S.poster_ids[p]) in clean)]
    rng = np.random.default_rng(args.seed)
    done = 0
    for p in rng.permutation(cand):
        T = S.texts(p)
        seq = list(np.random.default_rng(args.seed + int(p)).permutation(T))
        rel_boxes, links = place_with_links(S, p, seq, rel, cutoff, args.tag)
        if not links and not args.any:
            continue
        alone = place(S, p, seq, rel, None, None)
        rows = by[key(S.poster_ids[p])]
        W, H = (S.canvas_all[p] * 1000).round().astype(int)
        sc = PANEL_H / H
        bg = background(rows, W, H)
        bg_links = bg.copy()
        d = ImageDraw.Draw(bg_links)
        cen = lambda b: ((b[0] + b[2] / 2) * 1000, (b[1] + b[3] / 2) * 1000)  # boxes are in canvas px / 1000
        for t, u, stacked in links:
            d.line([cen(rel_boxes[t]), cen(rel_boxes[u])], fill=VIOLET + (255,), width=max(4, round(5 / sc)))
        letter = {t: chr(65 + i) for i, t in enumerate(T)}
        title = lambda name, boxes: (lambda s: f"{name}\nerror {s['error']:.3f} · aligned {s['aligned'] * 100:.0f}% · "
                                               f"overlap {s['overlap'] * 100:.0f}%")(scores(S, p, boxes))
        prev = Image.open(ROOT / "data/crello" / rows.preview.iloc[0]).convert("RGB")
        prev = prev.resize((round(prev.width * PANEL_H / prev.height), PANEL_H))
        pv = Image.new("RGB", (prev.width, PANEL_H + 46), "white")
        pv.paste(prev, (0, 0))
        ImageDraw.Draw(pv).text((4, PANEL_H + 4), "real poster", fill="black", font=font(15))
        panels = [pv, panel(bg, rows, T, alone, seq, title("model alone", alone), sc),
                  panel(bg_links, rows, T, rel_boxes, seq, title("relation-aware placer", rel_boxes), sc)]
        notes = ["   ".join(f"{letter[t]} = \"{rows.text[t][:22].replace(chr(10), ' / ')}\"" for t in T),
                 f"order: {' → '.join(letter[t] for t in seq)}   (number after the letter = step)   " +
                 ("violet line = placed relative to that partner: " + ", ".join(
                     f"{letter[t]}→{letter[u]} ({'stacked' if s else 'aligned'})" for t, u, s in links)
                  if links else "no confident relation used: both panels are the same")]
        width = sum(x.width for x in panels) + 16
        sheet = Image.new("RGB", (max(width, 1000), PANEL_H + 46 + 50), "white")
        x = 0
        for pn in panels:
            sheet.paste(pn, (x, 0))
            x += pn.width + 8
        dd = ImageDraw.Draw(sheet)
        for k, ln in enumerate(notes):
            dd.text((4, PANEL_H + 50 + 20 * k), ln, fill=(40, 40, 40) if k == 0 else (90, 90, 90), font=font(13))
        path = out / f"placer_poster{p}.png"
        sheet.save(path)
        print("saved", path)
        done += 1
        if done == args.n:
            break


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Does the rendered-text embedding carry layout information beyond content and font?

The text-render embedding (scripts/train_text_render_autoencoder.py) encodes Crello's own image of each text element,
letterboxed with its aspect ratio kept. If text size were hidden from the model, could it be recovered from this
embedding? Linear probes (ridge, fit on train texts, R^2 on test texts) predict layout targets from
  C   content + style that would still be given: character count, typed lines, longest typed line, uppercase share,
      font id, bold/italic, letter spacing, line height, plus the CLIP text embedding,
  R   the render embedding alone,
  C+R both: the gain over C is what the render embedding adds.
Targets: box aspect log(w/h) (loose box), tight-box aspect, rendered line count, width / canvas width, font size /
canvas width, x centre / canvas width. Embeddings: textae (loose crops; used by the position model
textae_maskgatefont_pos_center_canvasnorm_balanced_smoothl1), textae_tighttext, and textae_tightfit (tight crops scaled
to fit 128 px, train_text_render_autoencoder.py --resize fit; 2026-11-09). Variants other than textae read the tight-box
table (same row order). Pass: with textae_tightfit, adding the embedding should no longer raise R^2 for font size /
canvas and width / canvas.
Usage: python scripts/probe_text_render_leak.py [VARIANT ...]   (results are merged into the JSON)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/crello"
OUT = ROOT / "evaluations/probe_text_render_leak.json"
COLS = ["type", "text", "text_line", "font", "font_bold", "font_italic", "letter_spacing", "line_height", "width",
        "height", "left", "canvas_width", "font_size", "text_embedding"]


def load(split, variant):
    if variant == "textae":
        df = pd.read_parquet(D / f"crello_{split}_elements_per_image_textae.parquet", columns=COLS)
        tight = pd.read_parquet(D / f"crello_{split}_elements_per_image_textae_tighttext.parquet",
                                columns=["width", "height"])
        df["tight_w"], df["tight_h"] = tight["width"].to_numpy(), tight["height"].to_numpy()
    else:
        df = pd.read_parquet(D / f"crello_{split}_elements_per_image_textae_tighttext.parquet",
                             columns=COLS + ["original_width", "original_height"])
        df["tight_w"], df["tight_h"] = df["width"].to_numpy(), df["height"].to_numpy()
        df["width"], df["height"] = df["original_width"].to_numpy(), df["original_height"].to_numpy()
    emb = np.load(D / f"crello_{split}_text_render_embeddings_{variant}.npy")
    keep = (df["type"] == 1).to_numpy()
    return df[keep].reset_index(drop=True), emb[keep]


def features(df, fonts):
    txt = df["text"].fillna("").astype(str)
    lines = txt.str.split("\n")
    chars = txt.str.len().to_numpy()
    upper = np.array([sum(c.isupper() for c in s) / max(sum(c.isalpha() for c in s), 1) for s in txt])
    base = np.stack([np.log1p(chars), lines.str.len().to_numpy(), np.log1p(lines.apply(lambda l: max(map(len, l))).to_numpy()),
                     upper, df["font_bold"].apply(lambda a: float(np.mean(a)) if len(a) else 0.0), df["font_italic"].apply(lambda a: float(np.mean(a)) if len(a) else 0.0),
                     pd.to_numeric(df["letter_spacing"], errors="coerce").fillna(0), pd.to_numeric(df["line_height"], errors="coerce").fillna(1)], 1)
    font = pd.to_numeric(df["font"], errors="coerce").fillna(-1).to_numpy()
    onehot = (font[:, None] == fonts[None, :]).astype(float)
    clip = np.stack(df["text_embedding"].to_numpy()).astype(float)
    return np.concatenate([base, onehot, clip], 1)


def targets(df):
    cw = df["canvas_width"].to_numpy(float)
    w, h = df["width"].to_numpy(float), df["height"].to_numpy(float)
    tw, th = df["tight_w"].to_numpy(float), df["tight_h"].to_numpy(float)
    rendered = np.array([int(np.max(l)) + 1 if len(l) else 1 for l in df["text_line"]])
    return {"box aspect log(w/h)": np.log(w / h), "tight-box aspect log(w/h)": np.log(np.maximum(tw, 1e-3) / np.maximum(th, 1e-3)),
            "rendered lines": rendered.astype(float), "width / canvas": w / cw,
            "font size / canvas": df["font_size"].to_numpy(float) / cw, "x centre / canvas": (df["left"].to_numpy(float) + w / 2) / cw}


def probe(xtr, ytr, xte, yte):
    sc = StandardScaler().fit(xtr)
    m = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(sc.transform(xtr), ytr)
    return float(r2_score(yte, m.predict(sc.transform(xte))))


VARIANTS = sys.argv[1:] or ["textae", "textae_tighttext"]  # e.g. textae_tightfit (tight crops, scaled to fit)
res = json.load(open(OUT)) if OUT.exists() else {}  # results of earlier variants are kept
for variant in VARIANTS:
    tr, etr = load("train", variant)
    te, ete = load("test", variant)
    fonts = pd.to_numeric(tr["font"], errors="coerce").value_counts().index[:300].to_numpy()
    ctr, cte = features(tr, fonts), features(te, fonts)
    ttr, tte = targets(tr), targets(te)
    res[variant] = {}
    for name in ttr:
        ok_tr, ok_te = np.isfinite(ttr[name]), np.isfinite(tte[name])
        r = {"C": probe(ctr[ok_tr], ttr[name][ok_tr], cte[ok_te], tte[name][ok_te]),
             "R": probe(etr[ok_tr], ttr[name][ok_tr], ete[ok_te], tte[name][ok_te]),
             "C+R": probe(np.concatenate([ctr, etr], 1)[ok_tr], ttr[name][ok_tr],
                          np.concatenate([cte, ete], 1)[ok_te], tte[name][ok_te])}
        res[variant][name] = r
        print(f"{variant:17s} {name:26s} R2  content {r['C']:.2f}  render {r['R']:.2f}  both {r['C+R']:.2f}", flush=True)
OUT.parent.mkdir(exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)

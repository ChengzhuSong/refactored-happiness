#!/usr/bin/env python3
"""Direction 2, step 1 (2026-11-20): can text-to-text relations be predicted from what is known BEFORE any text is
placed?

Pairs of texts on each poster (train / validation / test), labels from the designer's layout (canvas fractions, as in
scripts/text_structure_check.py, tau = 1% of canvas width):
  aligned - left edges, centre lines or right edges within tau, and the boxes do not overlap;
  stacked - x-ranges overlap by >= 50% of the narrower box and the vertical gap is 0..5% of the canvas height;
  related - aligned or stacked.
Features (no position, size, font size or wrapping information):
  set "model inputs": both texts' CLIP text vectors (PCA 32 each, fitted on train) + their cosine similarity; same font;
      font frequency ranks; layer distance between the two texts (rank among the poster's texts and among all
      elements) and whether they are neighbours; characters, words, typed line breaks, share of capitals and digits
      per text; number of texts and elements on the poster.
  set "+ typographic style": text alignment setting (left/centre/right inside the box), capitalize flag, share of bold
      and italic characters, mean text colour and the colour distance between the two texts.
Classifier: gradient boosting (sklearn HistGradientBoosting) trained on train pairs (early stopping on 10% of
them); validation AUC as a check; reported on test.
Baselines (single features): layer neighbours (-layer distance), same font, CLIP cosine.
Metrics: ROC AUC and average precision per label; partner accuracy = for each text with at least one truly related
partner, is its highest-scoring partner one of them (vs chance = share of related partners).
Bar fixed before running: AUC >= 0.75 and partner accuracy >= 2x chance for "related" -> relations are predictable
from content. Also reported on the 1,542 pilot posters with / without a training layout duplicate.
Usage: python scripts/text_relation_predictor.py
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_attribute_influence_maskedattr import load_canvas_sizes, load_poster_ids  # noqa: E402

BASE = ROOT / "data/crello"
OUT = ROOT / "evaluations/text_relations"
TAU = 0.01
LABELS = ["aligned", "stacked", "related"]


def key(pid):
    s = str(pid)
    return s.split("'")[1] if "'" in s else s


def rgb(colors):
    vals = []
    for c in (colors if colors is not None else []):
        m = re.match(r"rgba?\(([\d.]+),\s*([\d.]+),\s*([\d.]+)", str(c))
        if m:
            vals.append([float(v) / 255 for v in m.groups()])
    return np.mean(vals, 0) if vals else np.full(3, np.nan)


def text_stats(s):
    s = s or ""
    letters = [ch for ch in s if ch.isalpha()]
    return [np.log1p(len(s)), np.log1p(len(s.split())), s.count("\n") + 1,
            (sum(ch.isupper() for ch in letters) / len(letters)) if letters else 0.0,
            (sum(ch.isdigit() for ch in s) / len(s)) if s else 0.0]


def labels_for(a, b):
    al, ar, ac = a[0], a[0] + a[2], a[0] + a[2] / 2
    bl, br, bc = b[0], b[0] + b[2], b[0] + b[2] / 2
    xo = max(0.0, min(ar, br) - max(al, bl))
    yo = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    overlap = xo * yo > 0.1 * max(min(a[2] * a[3], b[2] * b[3]), 1e-12)
    aligned = min(abs(al - bl), abs(ac - bc), abs(ar - br)) < TAU and not overlap
    upper, lower = (a, b) if a[1] <= b[1] else (b, a)
    gap = lower[1] - (upper[1] + upper[3])
    stacked = xo >= 0.5 * max(min(a[2], b[2]), 1e-9) and 0.0 <= gap <= 0.05
    return aligned, stacked, aligned or stacked


def relation_details(a, b):
    """how two boxes relate: shared edge (0 left, 1 centre, 2 right: the closest of the three), whether a is above b
    (smaller top), and the vertical gap between them (canvas fraction, upper box's bottom to lower box's top)"""
    diffs = [abs(a[0] - b[0]), abs(a[0] + a[2] / 2 - b[0] - b[2] / 2), abs(a[0] + a[2] - b[0] - b[2])]
    upper, lower = (a, b) if a[1] <= b[1] else (b, a)
    return int(np.argmin(diffs)), int(a[1] <= b[1]), float(lower[1] - (upper[1] + upper[3]))


def build_pairs(split, font_rank=None):
    t0 = time.time()
    prefix = BASE / f"poster_input_{split}_textae_tighttext"
    x_all = np.load(f"{prefix}_X.npy", mmap_mode="r")
    mask = np.load(f"{prefix}_mask.npy")
    fonts = np.load(f"{prefix}_font_idx.npy")
    fields = {f["name"]: f for f in json.load(open(f"{prefix}_schema.json"))["fields"]}
    canvas = load_canvas_sizes(str(BASE), f"{split}_textae_tighttext", x_all.shape[0], coord_scale=1000.0)
    ids = [key(p) for p in load_poster_ids(f"{prefix}_index.csv")]
    el = pd.read_parquet(BASE / f"crello_{split}_elements_per_image_textae_tighttext.parquet",
                         columns=["poster_id", "element_index", "text", "text_align", "capitalize", "font_bold",
                                  "font_italic", "text_color"])
    by = {pid: g.sort_values("element_index").reset_index(drop=True) for pid, g in el.groupby("poster_id")}
    (ts, te), (ps, pe), (ss, se) = fields["text"]["offset"], fields["pos"]["offset"], fields["size"]["offset"]
    if font_rank is None:
        vals, counts = np.unique(fonts[(mask == 1) & (fonts != 0)], return_counts=True)
        font_rank = {int(v): r for r, v in enumerate(vals[np.argsort(-counts)])}
    texts, pairs = [], []
    for p in range(x_all.shape[0]):
        T = np.flatnonzero((mask[p] == 1) & (fonts[p] != 0))
        g = by.get(ids[p])
        if len(T) < 2 or g is None:
            continue
        x = np.asarray(x_all[p, T])
        cv = canvas[p]
        box = np.c_[x[:, ps] / cv[0], x[:, ps + 1] / cv[1], x[:, ss] / cv[0], x[:, ss + 1] / cv[1]]
        n_el = int((mask[p] == 1).sum())
        base_i = len(texts)
        for k, s in enumerate(T):
            row = g.iloc[s] if s < len(g) else None
            texts.append({
                "poster": p, "slot": int(s), "rank": k, "font": int(fonts[p, s]),
                "font_rank": font_rank.get(int(fonts[p, s]), len(font_rank)),
                "stats": text_stats(row.text if row is not None and isinstance(row.text, str) else ""),
                "align": float(row.text_align) if row is not None and pd.notna(row.text_align) else np.nan,
                "caps": float(bool(row.capitalize)) if row is not None and pd.notna(row.capitalize) else np.nan,
                "bold": float(np.mean(row.font_bold)) if row is not None and row.font_bold is not None and len(row.font_bold) else np.nan,
                "italic": float(np.mean(row.font_italic)) if row is not None and row.font_italic is not None and len(row.font_italic) else np.nan,
                "color": rgb(row.text_color) if row is not None else np.full(3, np.nan),
                "clip": x[k, ts:te].astype(np.float32), "n_texts": len(T), "n_el": n_el})
        for i in range(len(T)):
            for j in range(i + 1, len(T)):
                pairs.append((base_i + i, base_i + j, p, *labels_for(box[i], box[j]),
                              *relation_details(box[i], box[j])))
    pairs = pd.DataFrame(pairs, columns=["i", "j", "poster", *LABELS, "edge", "i_above", "gap"])
    print(f"{split}: {len(texts)} texts, {len(pairs)} pairs, related {pairs.related.mean():.1%} ({time.time() - t0:.0f}s)",
          flush=True)
    return texts, pairs, font_rank


def features(texts, pairs, pca, style):
    clip = pca.transform(np.stack([t["clip"] for t in texts]))
    raw = np.stack([t["clip"] for t in texts])
    raw = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-9)
    st = np.array([t["stats"] for t in texts])
    I, J = pairs.i.to_numpy(), pairs.j.to_numpy()
    rank = np.array([t["rank"] for t in texts])
    slot = np.array([t["slot"] for t in texts])
    font = np.array([t["font"] for t in texts])
    frank = np.array([t["font_rank"] for t in texts])
    cols = [clip[I], clip[J], (raw[I] * raw[J]).sum(1, keepdims=True), (font[I] == font[J])[:, None],
            frank[I][:, None], frank[J][:, None], np.abs(rank[I] - rank[J])[:, None],
            (np.abs(rank[I] - rank[J]) == 1)[:, None], np.abs(slot[I] - slot[J])[:, None], st[I], st[J],
            np.abs(st[I] - st[J]), np.array([[t["n_texts"], t["n_el"]] for t in texts])[I]]
    if style:
        al = np.array([t["align"] for t in texts])
        sty = np.array([[t["caps"], t["bold"], t["italic"]] for t in texts])
        col = np.stack([t["color"] for t in texts])
        cols += [al[I][:, None], al[J][:, None], (al[I] == al[J])[:, None], sty[I], sty[J], col[I], col[J],
                 np.linalg.norm(col[I] - col[J], axis=1, keepdims=True)]
    return np.concatenate([np.asarray(c, dtype=np.float32) for c in cols], 1)


def partner_accuracy(pairs, score, label):
    df = pd.DataFrame({"i": pairs.i, "j": pairs.j, "y": pairs[label].to_numpy(), "s": score})
    both = pd.concat([df.rename(columns={"i": "a", "j": "b"}), df.rename(columns={"j": "a", "i": "b"})])
    hits, chance = [], []
    for _, g in both.groupby("a"):
        if g.y.sum() == 0 or len(g) < 2:
            continue
        hits.append(float(g.y.iloc[int(np.argmax(g.s.to_numpy()))]))
        chance.append(g.y.mean())
    return float(np.mean(hits)), float(np.mean(chance)), len(hits)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr_t, tr_p, font_rank = build_pairs("train")
    va_t, va_p, _ = build_pairs("validation", font_rank)
    te_t, te_p, _ = build_pairs("test", font_rank)
    pca = PCA(32, random_state=0).fit(np.stack([t["clip"] for t in tr_t]))
    summary = {"tau": TAU, "pairs": {"train": len(tr_p), "validation": len(va_p), "test": len(te_p)},
               "label_rates_test": {l: round(float(te_p[l].mean()), 3) for l in LABELS}}
    # single-feature baselines on test
    rank = np.array([t["rank"] for t in te_t])
    font = np.array([t["font"] for t in te_t])
    raw = np.stack([t["clip"] for t in te_t])
    raw = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-9)
    I, J = te_p.i.to_numpy(), te_p.j.to_numpy()
    base = {"layer neighbours (-layer distance)": -np.abs(rank[I] - rank[J]).astype(float),
            "same font": (font[I] == font[J]).astype(float) + 1e-6 * -np.abs(rank[I] - rank[J]),
            "CLIP cosine": (raw[I] * raw[J]).sum(1)}
    scores = {}
    for name, s in base.items():
        scores[name] = s
    val_auc = {}
    for style in (False, True):
        name = "boosting: model inputs" + (" + typographic style" if style else "")
        Xtr, Xva, Xte = (features(t, p, pca, style) for t, p in ((tr_t, tr_p), (va_t, va_p), (te_t, te_p)))
        for l in LABELS:
            clf = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, early_stopping=True,
                                                 validation_fraction=0.1, n_iter_no_change=30, random_state=0)
            clf.fit(Xtr, tr_p[l].astype(int))  # early stopping on 10% of the training pairs
            scores[f"{name} [{l}]"] = clf.predict_proba(Xte)[:, 1]
            val_auc[f"{name} [{l}]"] = round(float(roc_auc_score(va_p[l], clf.predict_proba(Xva)[:, 1])), 3)
        print("trained", name, flush=True)
    res = {}
    for name, s in scores.items():
        labs = [name.split("[")[1].rstrip("]")] if "[" in name else LABELS
        for l in labs:
            pa, ch, n = partner_accuracy(te_p, s, l)
            res[f"{name.split(' [')[0]} -> {l}"] = {"auc": round(float(roc_auc_score(te_p[l], s)), 3),
                                                   "avg_precision": round(float(average_precision_score(te_p[l], s)), 3),
                                                   "partner_acc": round(pa, 3), "partner_chance": round(ch, 3),
                                                   "texts": n}
    summary["test"] = res
    summary["validation_auc"] = val_auc
    slot = np.array([t["slot"] for t in te_t])
    export = te_p.assign(slot_i=slot[te_p.i.to_numpy()], slot_j=slot[te_p.j.to_numpy()])
    for name, s_ in scores.items():
        export[f"score: {name}"] = s_
    export.to_parquet(OUT / "test_pair_scores.parquet", index=False)  # per pair, for the example renders
    # pilot posters, split by train layout duplicates
    dup_path = ROOT / "evaluations/image_swap/layout_duplicates.csv"
    if dup_path.exists():
        dup = pd.read_csv(dup_path)
        ids = [key(p) for p in load_poster_ids(BASE / "poster_input_test_textae_tighttext_index.csv")]
        dmap = dict(zip(dup.poster_id, dup.layout_duplicate))
        flag = np.array([dmap.get(ids[p]) for p in te_p.poster], dtype=object)
        s = scores["boosting: model inputs + typographic style [related]"]
        s0 = scores["boosting: model inputs [related]"]
        out = {}
        for nm, m in (("with train duplicate", flag == True), ("without train duplicate", flag == False)):  # noqa: E712
            m = np.asarray(m, bool)
            out[nm] = {"pairs": int(m.sum()), "auc model inputs": round(float(roc_auc_score(te_p.related[m], s0[m])), 3),
                       "auc + style": round(float(roc_auc_score(te_p.related[m], s[m])), 3)}
        summary["pilot posters by duplicate"] = out
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

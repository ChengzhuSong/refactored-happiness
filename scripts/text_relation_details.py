#!/usr/bin/env python3
"""Direction 2, step 2 part 1 (2026-11-20): HOW do two related texts sit together — predicted before placing.

Same pairs and features as scripts/text_relation_predictor.py (no positions, sizes, font size or wrapping). Labels from
the designer's layout:
  edge    - for aligned pairs: the shared edge (left / centre / right; the closest of the three);
  i_above - for stacked pairs: whether the first text of the pair (lower layer) is the upper one;
  gap     - for stacked pairs: vertical gap between them, as a fraction of the canvas height (0 .. 0.05).
Models (gradient boosting, trained on train pairs) for both feature sets ("model inputs", "+ typographic style"),
evaluated on test pairs that truly have the relation, against baselines:
  edge: most common edge in train; per shared text-alignment setting, its most common edge in train (setting -> edge);
  i_above: majority; "lower layer is on top";
  gap: median train gap.
Also re-fits the "related" classifier and writes, for validation and test pairs, every prediction step 2 needs:
evaluations/text_relations/pair_predictions_{validation,test}.parquet.
Usage: python scripts/text_relation_details.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.text_relation_predictor import OUT, build_pairs, features  # noqa: E402

EDGES = ["left", "centre", "right"]


def clf():
    return HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, early_stopping=True,
                                          validation_fraction=0.1, n_iter_no_change=30, random_state=0)


def main():
    tr_t, tr_p, font_rank = build_pairs("train")
    va_t, va_p, _ = build_pairs("validation", font_rank)
    te_t, te_p, _ = build_pairs("test", font_rank)
    pca = PCA(32, random_state=0).fit(np.stack([t["clip"] for t in tr_t]))
    summary = {"test pairs with the relation": {"aligned": int(te_p.aligned.sum()), "stacked": int(te_p.stacked.sum())}}
    preds = {"validation": va_p.copy(), "test": te_p.copy()}
    for split, t_, p_ in (("validation", va_t, va_p), ("test", te_t, te_p)):
        slot = np.array([t["slot"] for t in t_])
        preds[split]["slot_i"], preds[split]["slot_j"] = slot[p_.i.to_numpy()], slot[p_.j.to_numpy()]

    # baselines
    al = {s: np.array([t["align"] for t in t_]) for s, t_ in (("train", tr_t), ("test", te_t))}
    a_tr, a_te = tr_p.aligned.to_numpy(), te_p.aligned.to_numpy()
    maj_edge = int(np.bincount(tr_p.edge[a_tr]).argmax())
    same_tr = al["train"][tr_p.i] == al["train"][tr_p.j]
    setting_edge = {}
    for v in np.unique(al["train"][tr_p.i][a_tr & same_tr]):
        m = a_tr & same_tr & (al["train"][tr_p.i] == v)
        setting_edge[v] = int(np.bincount(tr_p.edge[m]).argmax())
    te_set = np.where(al["test"][te_p.i] == al["test"][te_p.j],
                      [setting_edge.get(v, maj_edge) for v in al["test"][te_p.i]], maj_edge)
    s_tr, s_te = tr_p.stacked.to_numpy(), te_p.stacked.to_numpy()
    rank = {s: np.array([t["rank"] for t in t_]) for s, t_ in (("train", tr_t), ("test", te_t))}
    lower_layer_on_top = (rank["test"][te_p.i] < rank["test"][te_p.j]).astype(int)  # i is the lower layer
    med_gap = float(np.median(tr_p.gap[s_tr]))
    edge_te, above_te, gap_te = te_p.edge.to_numpy()[a_te], te_p.i_above.to_numpy()[s_te], te_p.gap.to_numpy()[s_te]
    summary["baselines"] = {
        "edge: always the most common edge": round(float((edge_te == maj_edge).mean()), 3),
        "edge: from the shared text-alignment setting": round(float((te_set[a_te] == edge_te).mean()), 3),
        "edge distribution (test aligned pairs)": {EDGES[k]: round(float((edge_te == k).mean()), 3) for k in range(3)},
        "on top: majority": round(float(max(above_te.mean(), 1 - above_te.mean())), 3),
        "on top: lower layer is on top": round(float((lower_layer_on_top[s_te] == above_te).mean()), 3),
        "gap MAE: median train gap": round(float(np.abs(gap_te - med_gap).mean()), 4),
        "median gap (canvas height)": round(med_gap, 4)}

    for style in (False, True):
        tag = "model inputs" + (" + style" if style else "")
        Xtr, Xva, Xte = (features(t, p, pca, style) for t, p in ((tr_t, tr_p), (va_t, va_p), (te_t, te_p)))
        rel = clf().fit(Xtr, tr_p.related.astype(int))
        alg = clf().fit(Xtr, tr_p.aligned.astype(int))
        stk = clf().fit(Xtr, tr_p.stacked.astype(int))
        edge = clf().fit(Xtr[a_tr], tr_p.edge[a_tr])
        above = clf().fit(Xtr[s_tr], tr_p.i_above[s_tr])
        gap = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=True, validation_fraction=0.1,
                                            n_iter_no_change=30, random_state=0, loss="absolute_error").fit(
            Xtr[s_tr], tr_p.gap[s_tr])
        summary[tag] = {
            "edge accuracy": round(float((edge.predict(Xte[a_te]) == edge_te).mean()), 3),
            "on-top accuracy": round(float((above.predict(Xte[s_te]) == above_te).mean()), 3),
            "gap MAE": round(float(np.abs(gap.predict(Xte[s_te]) - gap_te).mean()), 4)}
        print(tag, summary[tag], flush=True)
        for split, X in (("validation", Xva), ("test", Xte)):
            d = preds[split]
            d[f"p_related | {tag}"] = rel.predict_proba(X)[:, 1]
            d[f"p_aligned | {tag}"] = alg.predict_proba(X)[:, 1]
            d[f"p_stacked | {tag}"] = stk.predict_proba(X)[:, 1]
            for k, nm in enumerate(EDGES):
                d[f"p_edge_{nm} | {tag}"] = edge.predict_proba(X)[:, k]
            d[f"p_i_above | {tag}"] = above.predict_proba(X)[:, 1]
            d[f"gap | {tag}"] = gap.predict(X)
    for split, d in preds.items():
        d.to_parquet(OUT / f"pair_predictions_{split}.parquet", index=False)
    json.dump(summary, open(OUT / "details_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

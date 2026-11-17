#!/usr/bin/env python3
"""Learned placement order: predict how accurately each text can be placed on its own, place the most reliable first.
(2026-11-12, follow-up of order_pilot_all_orders.py.)

In the pilot, "oracle easy first" (sort texts by their true error when placed with no other text) closed 44% of the
random-to-best gap, but it needs the answer. Here a predictor learns that error from information available at test
time, and the order "predicted easiest first" is evaluated on the pilot posters (errors of every order are stored in
evaluations/order_pilot/all_orders_max6.parquet, so no new placement runs are needed).

Part 1, per text of every poster with >= 2 texts (validation and test): placed alone (other texts removed) ->
  target: alone error (|pred - true| of the top-left corner / canvas, as in the pilot),
  features (no answer): size and aspect relative to the canvas, text length, numbers of texts and elements, the
  predicted position, canvas aspect, stacking rank among the texts, Monte Carlo dropout spread (16 samples), and the
  model's element-stage vector for the text (256-d); plus answer-free influence given / received (as in the pilot).
Part 2: fit on VALIDATION (the position model never trained on it; its training-set errors are too small), choose the
  model by grouped 5-fold CV on validation (within-poster Spearman), report on TEST:
  within-poster rank correlation, how often the predicted easiest text is truly the easiest, and the order
  "predicted easiest first" vs random, the pilot's rules and the oracle. Secondary (fixed before looking): rank average
  of predicted ease and net influence.
Usage: python scripts/order_reliability.py [--device cpu]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.order_common import DEFAULT_CKPT, PositionSetup  # noqa: E402

MC_SAMPLES = 16
HAND = ["w_rel", "h_rel", "log_area_rel", "log_aspect", "log_chars", "n_texts", "n_elements", "pred_cx", "pred_cy",
        "log_canvas_aspect", "stack_rank", "mc_sx", "mc_sy"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-ckpt", default=DEFAULT_CKPT)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=20261112)
    p.add_argument("--out-dir", default="evaluations/order_reliability")
    p.add_argument("--pilot-dir", default="evaluations/order_pilot")
    return p.parse_args()


def extract(S, out_dir, split):
    feat_path, hid_path = out_dir / f"features_{split}.parquet", out_dir / f"hidden_{split}.npy"
    if feat_path.exists() and hid_path.exists():
        return pd.read_parquet(feat_path), np.load(hid_path)
    rows, hidden = [], []
    chosen = np.flatnonzero((S.group == 0).sum(1) >= 2)
    started = time.time()
    for count, p in enumerate(chosen, start=1):
        T = S.texts(p)
        canvas = np.maximum(S.canvas_all[p], 1e-9)
        alone_rows = [(t, tuple(o for o in T if o != t), {}) for t in T]
        alone, hid = S.predict(p, alone_rows, return_hidden=True)
        alone = dict(zip(T, alone))
        mc = S.predict(p, [r for r in alone_rows for _ in range(MC_SAMPLES)], dropout=True).reshape(len(T), MC_SAMPLES, 2)
        pairs = [(a, b) for a in T for b in T if a != b]
        pp = S.predict(p, [(b, tuple(o for o in T if o not in (a, b)), {a: alone[a]}) for a, b in pairs])
        move = {(a, b): float(np.mean(np.abs(v - alone[b]) / canvas)) for (a, b), v in zip(pairs, pp)}
        strings = S.text_strings[p] if S.text_strings and S.text_strings[p] else None
        n_el = int(S.mask_all[p].sum())
        for i, t in enumerate(T):
            w, h = S.size(p, t)
            gt = S.gt(p, t)
            rows.append({
                "poster_idx": int(p), "slot": t, "n_texts": len(T), "n_elements": n_el,
                "alone_error": float(np.mean(np.abs(alone[t] - gt) / canvas)),
                "w_rel": w / canvas[0], "h_rel": h / canvas[1],
                "log_area_rel": float(np.log(max(w * h, 1e-9) / (canvas[0] * canvas[1]))),
                "log_aspect": float(np.log(max(w, 1e-6) / max(h, 1e-6))),
                "log_chars": float(np.log1p(len(strings[t]) if strings and t < len(strings) else 0)),
                "pred_cx": (alone[t][0] + w / 2) / canvas[0], "pred_cy": (alone[t][1] + h / 2) / canvas[1],
                "log_canvas_aspect": float(np.log(canvas[0] / canvas[1])), "stack_rank": i / max(len(T) - 1, 1),
                "mc_sx": float(mc[i, :, 0].std() / canvas[0]), "mc_sy": float(mc[i, :, 1].std() / canvas[1]),
                "influence_given": float(np.mean([move[(t, b)] for b in T if b != t])),
                "influence_received": float(np.mean([move[(a, t)] for a in T if a != t])),
            })
            hidden.append(hid[i])
        if count % 200 == 0 or count == len(chosen):
            print(f"  {split}: [{count}/{len(chosen)}] {time.time() - started:.0f}s", flush=True)
    df, hidden = pd.DataFrame(rows), np.stack(hidden)
    df.to_parquet(feat_path, index=False)
    np.save(hid_path, hidden)
    return df, hidden


def within_poster_spearman(df, score):
    rs = [spearmanr(g[score], g["alone_error"])[0] for _, g in df.groupby("poster_idx") if len(g) >= 3]
    return float(np.nanmean(rs))


def first_pick(df, score):
    hits = [g.loc[g[score].idxmin(), "slot"] == g.loc[g["alone_error"].idxmin(), "slot"] for _, g in df.groupby("poster_idx")]
    return float(np.mean(hits))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {}
    for split in ("validation", "test"):
        S = PositionSetup(args.model_ckpt, f"{split}_textae_tighttext", device=args.device)
        data[split] = extract(S, out_dir, split)
        del S
    (va, hva), (te, hte) = data["validation"], data["test"]
    yva = np.log(va.alone_error.to_numpy() + 5e-3)
    models = {
        "gbm: hand features": (lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0),
                               lambda df, h: df[HAND].to_numpy()),
        "ridge: hand + hidden": (lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 11))),
                                 lambda df, h: np.concatenate([df[HAND].to_numpy(), h], 1)),
        "gbm: hand + hidden": (lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0),
                               lambda df, h: np.concatenate([df[HAND].to_numpy(), h], 1)),
    }
    cv = {}
    for name, (make, feats) in models.items():  # model choice on validation only
        X = feats(va, hva)
        pred = np.zeros(len(va))
        for tr, ho in GroupKFold(5).split(X, yva, va.poster_idx):
            pred[ho] = make().fit(X[tr], yva[tr]).predict(X[ho])
        cv[name] = within_poster_spearman(va.assign(score=pred), "score")
        print(f"validation CV within-poster Spearman, {name}: {cv[name]:.3f}", flush=True)
    chosen = max(cv, key=cv.get)
    make, feats = models[chosen]
    te = te.assign(pred_error=make().fit(feats(va, hva), yva).predict(feats(te, hte)))
    te["net_influence"] = te.influence_given - te.influence_received
    te["mc_spread"] = te.mc_sx + te.mc_sy
    for c in ("pred_error", "net_influence", "mc_spread"):
        te[f"rank_{c}"] = te.groupby("poster_idx")[c].rank(method="first")
    te["combined"] = te.rank_pred_error + te.groupby("poster_idx")["net_influence"].rank(method="first", ascending=False)
    te.to_parquet(out_dir / "test_scores.parquet", index=False)

    quality = {"chosen_model": chosen, "validation_cv_spearman": cv,
               "test_within_poster_spearman": {s: within_poster_spearman(te, s) for s in ("pred_error", "mc_spread")},
               "test_first_pick_is_truly_easiest": {s: first_pick(te, s) for s in ("pred_error", "mc_spread")},
               "chance_first_pick": float(te.groupby("poster_idx").n_texts.first().rdiv(1).mean())}
    print(json.dumps(quality, indent=1), flush=True)

    # orders on the pilot posters
    pilot = pd.read_csv(Path(args.pilot_dir) / "posters_max6.csv").set_index("poster_idx")
    orders = pd.read_parquet(Path(args.pilot_dir) / "all_orders_max6.parquet")
    lookup = {(p, o): (e, ov) for p, o, e, ov in orders[["poster_idx", "order", "error", "text_overlap"]].itertuples(index=False)}
    res = []
    for p, g in te[te.poster_idx.isin(pilot.index)].groupby("poster_idx"):
        r = {"poster_idx": p}
        for rule, col, asc in (("predicted easiest first", "pred_error", True), ("combined (ease + net influence)", "combined", True)):
            seq = g.sort_values([col, "slot"], ascending=[asc, True]).slot.tolist()
            r[rule], r[f"overlap: {rule}"] = lookup[(p, "-".join(map(str, seq)))]
        res.append(r)
    res = pd.DataFrame(res).set_index("poster_idx").join(pilot)
    rng = np.random.default_rng(0)

    def ci(diff):
        bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        return [float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

    gap = res["random"].mean() - res["best"].mean()
    rules = ["predicted easiest first", "combined (ease + net influence)", "oracle: easy first", "net influence first",
             "certain first", "influence first", "largest box first", "influence last"]
    summary = {**quality, "posters": len(res),
               "random": float(res["random"].mean()), "best": float(res["best"].mean()),
               "rules": {r: {"error": float(res[r].mean()), "gap_closed": float((res["random"].mean() - res[r].mean()) / gap),
                             "text_overlap": float(res[f"overlap: {r}"].mean())} for r in rules},
               "differences_95ci": {
                   "predicted easiest first - random": ci((res["predicted easiest first"] - res["random"]).to_numpy()),
                   "predicted easiest first - net influence first": ci((res["predicted easiest first"] - res["net influence first"]).to_numpy()),
                   "predicted easiest first - certain first": ci((res["predicted easiest first"] - res["certain first"]).to_numpy()),
                   "combined - predicted easiest first": ci((res["combined (ease + net influence)"] - res["predicted easiest first"]).to_numpy()),
                   "predicted easiest first - oracle easy first": ci((res["predicted easiest first"] - res["oracle: easy first"]).to_numpy())}}
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k in ("posters", "random", "best", "rules", "differences_95ci")}, indent=1))


if __name__ == "__main__":
    main()

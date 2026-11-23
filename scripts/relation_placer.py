#!/usr/bin/env python3
"""Direction 2, step 2 (2026-11-20): relation-aware step-by-step text placement, no retraining.

Texts are placed one at a time (as in the order pilot) by the size-hidden no-render position model. A text's size
always comes from the model. Its position:
  - if an already-placed text is a confident partner (predicted P(related) >= cut-off; the most probable one is
    taken), it is placed RELATIVE to it: x from the predicted shared edge (left / centre / right); if the pair is
    predicted stacked (P(stacked) >= 0.5), y = directly above or below the partner (predicted side) with the predicted
    gap; otherwise y from the model;
  - otherwise (or with no cut-off = "model alone") the model's own position.
Relation predictions come from scripts/text_relation_details.py (content, font, layer order, text statistics; "+ style"
adds the typographic style); none of them uses positions or sizes.
Modes:
  tune     - 300 validation posters (2..6 texts), one random order each: model alone vs cut-offs 0.5/0.6/0.7/0.8 for both
             feature sets; per feature set: the cut-off with the highest clean alignment among those whose centre
             error is at most 5% above the model alone (the step-2 bar; else the lowest error) -> chosen_cutoffs.json;
  single   - the 1,542 pilot test posters, one random order each: model alone vs the chosen cut-offs; paired CIs for
             centre error, size error and text structure (aligned / stacked / overlapping text pairs);
  allorders- every order on the pilot test posters with the relation-aware placer (chosen cut-off, one feature set):
             best / random / worst per poster, to compare with the model-alone pilot (does order start to matter?).
Usage: python scripts/relation_placer.py tune | single | allorders --tag "model inputs"
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.order_common import PositionSetup  # noqa: E402
from scripts.text_structure_check import layout_rates  # noqa: E402

CKPT = "checkpoints/order_sizehidden_norender_s42/best_epoch.pth"
OUT = ROOT / "evaluations/relation_placer"
TAGS = ["model inputs", "model inputs + style"]
EDGES = ["left", "centre", "right"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["tune", "single", "allorders"])
    p.add_argument("--tag", default="model inputs", choices=TAGS)
    p.add_argument("--seed", type=int, default=20261120)
    p.add_argument("--n-posters", type=int, default=0, help="tune: default 300; single/allorders: 0 = all pilot posters")
    p.add_argument("--out", default=None, help="output folder (default evaluations/relation_placer)")
    return p.parse_args()


class Relations:
    """predictions for every text pair of a split, looked up as (poster, slot a, slot b) in either order"""

    def __init__(self, split):
        d = pd.read_parquet(ROOT / f"evaluations/text_relations/pair_predictions_{split}.parquet")
        self.d = {}
        for r in d.to_dict("records"):
            self.d[(int(r["poster"]), int(r["slot_i"]), int(r["slot_j"]))] = (r, False)
            self.d[(int(r["poster"]), int(r["slot_j"]), int(r["slot_i"]))] = (r, True)

    def get(self, p, a, b, tag):
        """relation of text a to text b: P(related), P(stacked), edge probabilities, P(a above b), gap"""
        if (p, a, b) not in self.d:
            return None
        r, flipped = self.d[(p, a, b)]
        above = r[f"p_i_above | {tag}"]
        return {"related": r[f"p_related | {tag}"], "stacked": r[f"p_stacked | {tag}"],
                "edge": int(np.argmax([r[f"p_edge_{e} | {tag}"] for e in EDGES])),
                "a_above": (1 - above) if flipped else above, "gap": max(float(r[f"gap | {tag}"]), 0.0)}


def adjust(p, t, model_box, placed, rel, cutoff, tag, canvas):
    """relation-aware position for text t given the model's box (px/1000) and the already-placed boxes"""
    if cutoff is None or not placed:
        return model_box
    cand = [(rel.get(p, t, u, tag), u) for u in placed]
    cand = [(r, u) for r, u in cand if r is not None and r["related"] >= cutoff]
    if not cand:
        return model_box
    r, u = max(cand, key=lambda c: c[0]["related"])
    w, h = model_box[2], model_box[3]
    ux, uy, uw, uh = placed[u]
    x = [ux, ux + uw / 2 - w / 2, ux + uw - w][r["edge"]]
    y = model_box[1]
    if r["stacked"] >= 0.5:
        gap = r["gap"] * canvas[1]
        y = uy - gap - h if r["a_above"] >= 0.5 else uy + uh + gap
    x = float(np.clip(x, 0, max(canvas[0] - w, 0)))
    y = float(np.clip(y, 0, max(canvas[1] - h, 0)))
    return np.array([x, y, w, h])


def place(S, p, seq, rel, cutoff, tag):
    placed, T = {}, list(seq)
    for t in seq:
        m = S.predict(p, [(t, tuple(o for o in T if o not in placed and o != t), dict(placed))], boxes=True)[0]
        placed[t] = adjust(p, t, m, placed, rel, cutoff, tag, S.canvas_all[p])
    return placed


def scores(S, p, boxes):
    T = sorted(boxes)
    cv = S.canvas_all[p]
    pred = np.array([boxes[t] for t in T], float)
    gt = np.array([np.r_[S.gt(p, t), S.size(p, t)] for t in T])
    c = lambda b: b[:, :2] + b[:, 2:] / 2
    err = float(np.mean(np.abs(c(pred) - c(gt)) / cv))
    size_err = float(np.mean(np.abs(pred[:, 2:] - gt[:, 2:]) / cv))
    nb = pred.copy()
    nb[:, [0, 2]] /= cv[0]
    nb[:, [1, 3]] /= cv[1]
    aligned, stacked, overlap, clean = layout_rates(nb, 0.01)
    return {"error": err, "size_error": size_err, "aligned": clean, "stacked": stacked, "overlap": overlap}


def posters_for(S, n, seed):
    n_text = (S.group == 0).sum(1)
    chosen = np.flatnonzero((n_text >= 2) & (n_text <= 6))
    return chosen if not n else np.sort(np.random.default_rng(seed).choice(chosen, n, replace=False))


def ci(x, rng):
    x = np.asarray(x, float)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return [round(float(x.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def run_configs(split, posters, configs, seed):
    S = PositionSetup(CKPT, f"{split}_textae_tighttext")
    rel = Relations(split)
    rng = np.random.default_rng(seed)
    if posters is None or split == "test":
        pilot = pd.read_csv("evaluations/order_pilot/posters_max6.csv").poster_idx.to_numpy()
        posters = pilot if posters is None else pilot[:posters]
    else:
        posters = posters_for(S, posters, seed)
    rows = []
    for k, p in enumerate(posters, start=1):
        seq = list(rng.permutation(S.texts(p)))
        for name, (cutoff, tag) in configs.items():
            rows.append({"poster": int(p), "config": name, **scores(S, p, place(S, p, seq, rel, cutoff, tag))})
        if k % 100 == 0:
            print(f"  {split}: [{k}/{len(posters)}]", flush=True)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    global OUT
    OUT = Path(args.out) if args.out else OUT
    OUT.mkdir(parents=True, exist_ok=True)
    crng = np.random.default_rng(0)
    if args.mode == "tune":
        configs = {"model alone": (None, None)}
        for tag in TAGS:
            for c in (0.5, 0.6, 0.7, 0.8):
                configs[f"{tag} @ {c}"] = (c, tag)
        df = run_configs("validation", args.n_posters or 300, configs, args.seed)
        df.to_csv(OUT / "tune_validation.csv", index=False)
        table = df.groupby("config")[["error", "size_error", "aligned", "stacked", "overlap"]].mean().round(4)
        print(table.to_string(), flush=True)
        chosen = {}
        limit = 1.05 * table.loc["model alone", "error"]
        for tag in TAGS:
            sub = table[table.index.str.startswith(tag + " @")]
            ok = sub[sub.error <= limit]
            best = ok.aligned.idxmax() if len(ok) else sub.error.idxmin()
            chosen[tag] = float(best.split("@ ")[1])
        json.dump({"chosen_cutoffs": chosen, "rule": "highest clean alignment among cut-offs whose validation centre "
                   "error is <= 1.05 x model alone (else lowest error); set 2026-11-20 after a 20-poster smoke test",
                   "validation table": table.to_dict("index")}, open(OUT / "chosen_cutoffs.json", "w"), indent=1)
        print("chosen:", chosen)
    elif args.mode == "single":
        chosen = json.load(open(OUT / "chosen_cutoffs.json"))["chosen_cutoffs"]
        configs = {"model alone": (None, None), **{f"{t} @ {c}": (c, t) for t, c in chosen.items()}}
        df = run_configs("test", args.n_posters or None, configs, args.seed)
        df.to_csv(OUT / "single_order_test.csv", index=False)
        base = df[df.config == "model alone"].set_index("poster")
        summary = {"posters": int(base.shape[0]), "means": df.groupby("config")[
            ["error", "size_error", "aligned", "stacked", "overlap"]].mean().round(4).to_dict("index"),
            "real posters (text structure check)": {"aligned": 0.586, "stacked": 0.246, "overlap": 0.038}}
        for name in configs:
            if name == "model alone":
                continue
            o = df[df.config == name].set_index("poster").loc[base.index]
            summary[f"{name} - model alone (paired)"] = {k: ci(o[k] - base[k], crng) for k in
                                                         ("error", "size_error", "aligned", "stacked", "overlap")}
        json.dump(summary, open(OUT / "single_order_test_summary.json", "w"), indent=1)
        print(json.dumps(summary, indent=1))
    else:
        chosen = json.load(open(OUT / "chosen_cutoffs.json"))["chosen_cutoffs"]
        cutoff, tag = chosen[args.tag], args.tag
        S = PositionSetup(CKPT, "test_textae_tighttext")
        rel = Relations("test")
        posters = pd.read_csv("evaluations/order_pilot/posters_max6.csv").poster_idx.to_numpy()
        if args.n_posters:
            posters = posters[:args.n_posters]
        recs, order_rows = [], []
        t0 = time.time()
        for k, p in enumerate(posters, start=1):
            T = S.texts(p)
            states = [((), {})]
            for _ in range(len(T)):  # prefix tree: each prefix predicted once
                rows, meta = [], []
                for seq, placed in states:
                    for t in T:
                        if t in seq:
                            continue
                        rows.append((t, tuple(o for o in T if o not in seq and o != t), dict(placed)))
                        meta.append((seq, placed, t))
                out = S.predict(p, rows, boxes=True)
                states = [(seq + (t,), {**placed, t: adjust(p, t, m, placed, rel, cutoff, tag, S.canvas_all[p])})
                          for (seq, placed, t), m in zip(meta, out)]
            res = {seq: scores(S, p, placed) for seq, placed in states}
            errs = np.array([v["error"] for v in res.values()])
            recs.append({"poster_idx": int(p), "n_texts": len(T), "best": errs.min(), "random": errs.mean(),
                         "worst": errs.max(), **{f"random_{k_}": float(np.mean([v[k_] for v in res.values()]))
                                                  for k_ in ("aligned", "stacked", "overlap", "size_error")}})
            for seq, v in res.items():
                order_rows.append((int(p), "-".join(map(str, seq)), v["error"], v["aligned"], v["overlap"]))
            if k % 100 == 0:
                print(f"[{k}/{len(posters)}] {time.time() - t0:.0f}s", flush=True)
        df = pd.DataFrame(recs)
        tagf = tag.replace(" ", "_").replace("+", "plus")
        df.to_csv(OUT / f"allorders_{tagf}.csv", index=False)
        pd.DataFrame(order_rows, columns=["poster_idx", "order", "error", "aligned", "overlap"]).to_parquet(
            OUT / f"allorders_{tagf}.parquet", index=False)
        base = pd.read_csv("evaluations/order_pilot_sizehidden_norender/posters_max6.csv").set_index("poster_idx")
        b = base.loc[df.poster_idx]
        summary = {"tag": tag, "cutoff": cutoff, "posters": len(df),
                   "relation-aware": {k: round(float(df[k].mean()), 4) for k in ("best", "random", "worst")},
                   "model alone (order pilot)": {k: round(float(b[k].mean()), 4) for k in ("best", "random", "worst")},
                   "random - best": {"relation-aware": ci(df.random - df.best, crng),
                                     "model alone": ci(b.random.to_numpy() - b.best.to_numpy(), crng)},
                   "worst - best": {"relation-aware": ci(df.worst - df.best, crng),
                                    "model alone": ci(b.worst.to_numpy() - b.best.to_numpy(), crng)},
                   "random order, text structure": {k: round(float(df[f"random_{k}"].mean()), 4)
                                                    for k in ("aligned", "stacked", "overlap")}}
        json.dump(summary, open(OUT / f"allorders_{tagf}_summary.json", "w"), indent=1)
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

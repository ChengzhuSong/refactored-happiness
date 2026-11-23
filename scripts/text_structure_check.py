#!/usr/bin/env python3
"""Do real posters have text-to-text structure that the position models miss? (2026-11-17)

Model-free structure measures on pairs of text boxes (canvas fractions), on the 1,542 every-order pilot posters:
  aligned  - left edges, centre lines or right edges within TAU of the canvas width (horizontal alignment);
  stacked  - the x-ranges overlap by >= 50% of the narrower box and the vertical gap between them is 0..5% of the
             canvas height (one text directly above the other);
  overlap  - intersection > 10% of the smaller box (as in the order pilot);
  aligned_no_overlap - aligned and not overlapping (a clean column; texts piled on one spot also count as "aligned").
Layouts compared:
  real          - the designer's boxes;
  chance        - each text keeps its true size, its centre is drawn from the centres of texts on OTHER test posters
                  (independent of the other texts; 5 draws averaged);
  per model (old size-given, new no-render seeds 42/43, spatial): all at once (every text without the others) and
                  one random order placed step by step (predicted boxes).
Conditional measure ("does a text placed WITH the true other texts relate to them?"): each text predicted with all
other texts at their true boxes; pairs (predicted text, true other text) vs (true, true) for real and
(chance, true) for chance.
Reading fixed before running: real >> chance on aligned/stacked means posters have text-to-text structure; a model
close to chance in the conditional measure does not use it even when the other texts are given exactly.
Usage: python scripts/text_structure_check.py [--tau 0.01]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.order_common import DEFAULT_CKPT, PositionSetup  # noqa: E402

MODELS = {
    "old": DEFAULT_CKPT,
    "new": "checkpoints/order_sizehidden_norender_s42/best_epoch.pth",
    "new43": "checkpoints/order_sizehidden_norender_s43/best_epoch.pth",
    "spatial": "checkpoints/order_sizehidden_norender_spatial_s42/best_epoch.pth",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tau", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=20261117)
    p.add_argument("--out-dir", default="evaluations/text_structure")
    p.add_argument("--n-posters", type=int, default=0, help="0 = all pilot posters (quick tests: first n)")
    return p.parse_args()


def norm(boxes, cv):
    """(n, 4) boxes in canvas px/1000 -> canvas fractions"""
    b = np.asarray(boxes, float).copy()
    b[:, [0, 2]] /= cv[0]
    b[:, [1, 3]] /= cv[1]
    return b


def pair_flags(a, b, tau):
    """structure flags for box a vs box b (canvas fractions: left, top, w, h)"""
    al, ar, ac = a[0], a[0] + a[2], a[0] + a[2] / 2
    bl, br, bc = b[0], b[0] + b[2], b[0] + b[2] / 2
    aligned = min(abs(al - bl), abs(ac - bc), abs(ar - br)) < tau
    xo = max(0.0, min(ar, br) - max(al, bl))
    upper, lower = (a, b) if a[1] <= b[1] else (b, a)
    gap = lower[1] - (upper[1] + upper[3])
    stacked = xo >= 0.5 * max(min(a[2], b[2]), 1e-9) and 0.0 <= gap <= 0.05
    yo = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    overlap = xo * yo > 0.1 * max(min(a[2] * a[3], b[2] * b[3]), 1e-12)
    return aligned, stacked, overlap, aligned and not overlap


def layout_rates(b, tau):
    n = len(b)
    f = np.array([pair_flags(b[i], b[j], tau) for i in range(n) for j in range(i + 1, n)], float)
    return f.mean(0)


def conditional_rates(pred, truth, tau):
    """pairs (pred_i, true_j), j != i"""
    n = len(truth)
    f = np.array([pair_flags(pred[i], truth[j], tau) for i in range(n) for j in range(n) if j != i], float)
    return f.mean(0)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setups = {k: PositionSetup(c, "test_textae_tighttext") for k, c in MODELS.items()}
    S0 = setups["old"]
    posters = pd.read_csv("evaluations/order_pilot/posters_max6.csv").poster_idx.to_numpy()
    if args.n_posters:
        posters = posters[:args.n_posters]
    # pool of real text centres (canvas fractions) with their poster, for the chance layout
    pool, pool_p = [], []
    for p in np.flatnonzero((S0.group == 0).sum(1) >= 1):
        for t in S0.texts(p):
            b = norm([np.r_[S0.gt(p, t), S0.size(p, t)]], S0.canvas_all[p])[0]
            pool.append(b[:2] + b[2:] / 2)
            pool_p.append(p)
    pool, pool_p = np.array(pool), np.array(pool_p)

    def chance(truth, p):
        cand = np.flatnonzero(pool_p != p)
        c = pool[rng.choice(cand, len(truth))]
        b = truth.copy()
        b[:, 0] = np.clip(c[:, 0] - b[:, 2] / 2, 0, np.maximum(1 - b[:, 2], 0))
        b[:, 1] = np.clip(c[:, 1] - b[:, 3] / 2, 0, np.maximum(1 - b[:, 3], 0))
        return b

    names = ["aligned", "stacked", "overlap", "aligned_no_overlap"]
    recs = []
    for count, p in enumerate(posters, start=1):
        T = S0.texts(p)
        cv = S0.canvas_all[p]
        truth = norm([np.r_[S0.gt(p, t), S0.size(p, t)] for t in T], cv)
        rec = {"poster_idx": int(p), "n_texts": len(T)}
        draws = [chance(truth, p) for _ in range(5)]
        for k, v in zip(names, layout_rates(truth, args.tau)):
            rec[f"real_{k}"] = v
        for k, v in zip(names, np.mean([layout_rates(d, args.tau) for d in draws], 0)):
            rec[f"chance_{k}"] = v
        for k, v in zip(names, np.mean([conditional_rates(d, truth, args.tau) for d in draws], 0)):
            rec[f"cond_chance_{k}"] = v
        order = list(rng.permutation(T))
        for m, S in setups.items():
            others = lambda t: tuple(o for o in T if o != t)
            alone = norm(S.predict(p, [(t, others(t), {}) for t in T], boxes=True), cv)
            ctx = norm(S.predict(p, [(t, (), {}) for t in T], boxes=True), cv)
            placed = {}
            for t in order:  # one random order, step by step (placed texts keep their predicted boxes)
                placed[t] = S.predict(p, [(t, tuple(o for o in T if o not in placed and o != t), dict(placed))],
                                      boxes=True)[0]
            seq = norm([placed[t] for t in T], cv)
            for k, v in zip(names, layout_rates(alone, args.tau)):
                rec[f"{m}_alone_{k}"] = v
            for k, v in zip(names, layout_rates(seq, args.tau)):
                rec[f"{m}_random_order_{k}"] = v
            for k, v in zip(names, conditional_rates(ctx, truth, args.tau)):
                rec[f"cond_{m}_{k}"] = v
        for k, v in zip(names, conditional_rates(truth, truth, args.tau)):
            rec[f"cond_real_{k}"] = v
        recs.append(rec)
        if count % 300 == 0:
            print(f"[{count}/{len(posters)}]", flush=True)

    df = pd.DataFrame(recs)
    df.to_csv(out_dir / f"per_poster_tau{args.tau}.csv", index=False)
    crng = np.random.default_rng(0)

    def ci(x):
        x = np.asarray(x, float)
        bs = [x[crng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        return [round(float(x.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]

    layouts = ["real", "chance"] + [f"{m}_{w}" for m in MODELS for w in ("alone", "random_order")]
    cond = ["cond_real", "cond_chance"] + [f"cond_{m}" for m in MODELS]
    summary = {"posters": len(df), "tau": args.tau,
               "layout (all texts generated)": {l: {k: ci(df[f"{l}_{k}"]) for k in names} for l in layouts},
               "conditional (each text predicted with the true other texts)": {c: {k: ci(df[f"{c}_{k}"]) for k in names}
                                                                              for c in cond}}
    json.dump(summary, open(out_dir / f"summary_tau{args.tau}.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

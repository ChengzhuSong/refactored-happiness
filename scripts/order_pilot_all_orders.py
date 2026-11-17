#!/usr/bin/env python3
"""Pilot: does the order in which texts are placed matter, and which answer-free rule gets close to the best order?
(2026-11-12; plan agreed with the user before running.)

Setting (size given): every non-text element and each text's content, font and size are given; text positions are
hidden. Texts are placed one at a time with the 2-stage position model: texts not yet placed are left out of the
poster, placed texts keep their PREDICTED position. Every order is tried for test posters with 2..--max-texts texts
(prefix tree: each prefix is predicted once).
Per order: mean position error of the poster's texts (|pred - true| of the top-left corner / canvas size, as in
ceiling_text_context.py) and the share of text pairs that overlap (> 10% of the smaller box).
Orders compared (rules use only given information; ties broken by stacking order):
  random = mean over all orders; best; worst; all at once (every text placed with no other text);
  stacking (bottom first) / reverse; largest box first / smallest; longest text first / shortest;
  influence first / last (answer-free influence of A = mean change of the other texts' predictions when A is added
  at its all-at-once prediction to a poster without other texts); net influence first ("causes before effects":
  influence given minus received); certain first / uncertain first (Monte Carlo dropout spread of the all-at-once
  prediction, 16 samples); oracle easy first (true all-at-once error; uses the answer, analysis only).
Pre-registered reading (agreed 2026-11-12): order matters if best and random differ clearly; a rule is useful if it
closes >= ~20% of the random-to-best gap; influence first must beat influence last.
2026-11-13, size-hidden retrains (scripts/run_order_retrain.sh): if the model hides the target's size, each placed text
keeps its predicted BOX (position and size), "largest box first" uses the predicted size, overlaps use predicted boxes,
and the error is measured on box CENTERS (identical to the old top-left error when size is given, since then the
predicted and true sizes are the same); size error is reported separately.
Usage: python scripts/order_pilot_all_orders.py [--max-texts 6] [--n-posters 0] [--device cpu]
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.order_common import DEFAULT_CKPT, PositionSetup  # noqa: E402

MC_SAMPLES = 16


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-ckpt", default=DEFAULT_CKPT)
    p.add_argument("--split", default="test_textae_tighttext")
    p.add_argument("--max-texts", type=int, default=6)
    p.add_argument("--n-posters", type=int, default=0, help="0 = all posters with 2..max-texts texts")
    p.add_argument("--seed", type=int, default=20261112)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", default="evaluations/order_pilot")
    return p.parse_args()


def center(box):
    return box[:2] + 0.5 * box[2:]


def error(preds, gts, canvas):
    """mean |predicted - true box center| / canvas (boxes = top-left + width/height)"""
    return float(np.mean([np.abs(center(preds[t]) - center(gts[t])) / canvas for t in gts]))


def size_error(preds, gts, canvas):
    return float(np.mean([np.abs(preds[t][2:] - gts[t][2:]) / canvas for t in gts]))


def overlap_share(boxes):
    slots = list(boxes)
    hits = pairs = 0
    for i, a in enumerate(slots):
        for b in slots[i + 1:]:
            ax, ay, aw, ah = boxes[a]
            bx, by, bw, bh = boxes[b]
            iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
            ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
            pairs += 1
            hits += iw * ih > 0.1 * max(min(aw * ah, bw * bh), 1e-12)
    return hits / max(pairs, 1)


def order_by(texts, score, descending):
    """texts sorted by score (ties: stacking order, i.e. slot index)"""
    return tuple(sorted(texts, key=lambda t: ((-score[t]) if descending else score[t], t)))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    S = PositionSetup(args.model_ckpt, args.split, device=args.device)
    n_text = (S.group == 0).sum(1)
    chosen = np.flatnonzero((n_text >= 2) & (n_text <= args.max_texts))
    if args.n_posters and args.n_posters < len(chosen):
        chosen = np.sort(np.random.default_rng(args.seed).choice(chosen, size=args.n_posters, replace=False))
    print(f"posters with 2..{args.max_texts} texts: {len(chosen)} on {S.device}; text strings "
          f"{'found' if S.text_strings else 'missing'}; size {'HIDDEN' if S.size_hidden else 'given'}", flush=True)

    order_rows, poster_rows = [], []
    started = time.time()
    for count, p in enumerate(chosen, start=1):
        T = S.texts(p)
        canvas = np.maximum(S.canvas_all[p], 1e-9)
        gts = {t: np.concatenate([S.gt(p, t), S.size(p, t)]) for t in T}
        # all at once: each text with no other text
        alone = dict(zip(T, S.predict(p, [(t, tuple(o for o in T if o != t), {}) for t in T], boxes=True)))
        # answer-free influence: B's prediction with only A added (at A's all-at-once position) vs with no text
        pairs = [(a, b) for a in T for b in T if a != b]
        pp = S.predict(p, [(b, tuple(o for o in T if o not in (a, b)), {a: alone[a]}) for a, b in pairs], boxes=True)
        move = {(a, b): float(np.mean(np.abs(center(v) - center(alone[b])) / canvas)) for (a, b), v in zip(pairs, pp)}
        given = {a: np.mean([move[(a, b)] for b in T if b != a]) for a in T}
        received = {b: np.mean([move[(a, b)] for a in T if a != b]) for b in T}
        # Monte Carlo dropout spread of the all-at-once prediction
        mc_rows = [(t, tuple(o for o in T if o != t), {}) for t in T for _ in range(MC_SAMPLES)]
        mc = S.predict(p, mc_rows, dropout=True, boxes=True).reshape(len(T), MC_SAMPLES, 4)
        mc = mc[..., :2] + 0.5 * mc[..., 2:]  # centers
        spread = {t: float(np.mean(mc[i].std(0) / canvas)) for i, t in enumerate(T)}
        alone_err = {t: error({t: alone[t]}, {t: gts[t]}, canvas) for t in T}
        area = {t: float(alone[t][2] * alone[t][3]) for t in T}  # predicted size (= given size if size is given)
        strings = S.text_strings[p] if S.text_strings and S.text_strings[p] else None
        length = {t: (len(strings[t]) if strings and t < len(strings) else 0) for t in T}

        # every order, prefix tree
        states = [((), {})]
        for _ in range(len(T)):
            rows, meta = [], []
            for seq, preds in states:
                for t in T:
                    if t in seq:
                        continue
                    rows.append((t, tuple(o for o in T if o not in seq and o != t), {s: preds[s] for s in seq}))
                    meta.append((seq, preds, t))
            out = S.predict(p, rows, boxes=True)
            states = [(seq + (t,), {**preds, t: o}) for (seq, preds, t), o in zip(meta, out)]
        results = {seq: (error(preds, gts, canvas), overlap_share(preds), size_error(preds, gts, canvas))
                   for seq, preds in states}
        errs = np.array([v[0] for v in results.values()])

        rules = {
            "stacking (bottom first)": tuple(sorted(T)), "reverse stacking": tuple(sorted(T, reverse=True)),
            "largest box first": order_by(T, area, True), "smallest box first": order_by(T, area, False),
            "longest text first": order_by(T, length, True), "shortest text first": order_by(T, length, False),
            "influence first": order_by(T, given, True), "influence last": order_by(T, given, False),
            "net influence first": order_by(T, {t: given[t] - received[t] for t in T}, True),
            "certain first": order_by(T, spread, False), "uncertain first": order_by(T, spread, True),
            "oracle: easy first": order_by(T, alone_err, False),
        }
        best_seq = min(results, key=lambda s: results[s][0])
        row = {"poster_idx": int(p), "poster_id": S.poster_ids[p], "n_texts": len(T), "n_orders": len(results),
               "best": float(errs.min()), "worst": float(errs.max()), "random": float(errs.mean()),
               "all_at_once": float(np.mean(list(alone_err.values()))),
               "overlap_random": float(np.mean([v[1] for v in results.values()])),
               "overlap_best_order": results[best_seq][1], "overlap_all_at_once": overlap_share(alone),
               "size_error_random": float(np.mean([v[2] for v in results.values()])),
               "size_error_best_order": results[best_seq][2], "size_error_all_at_once": size_error(alone, gts, canvas),
               "overlap_true": overlap_share(gts), "best_order": "-".join(map(str, best_seq))}
        for name, seq in rules.items():
            row[name] = results[seq][0]
            row[f"overlap: {name}"] = results[seq][1]
            row[f"size error: {name}"] = results[seq][2]
            row[f"pct: {name}"] = float((errs < results[seq][0]).mean())  # share of orders that are better
            row[f"best first = {name} first"] = bool(best_seq[0] == seq[0])
        poster_rows.append(row)
        for seq, (e, o, se) in results.items():
            order_rows.append((int(p), "-".join(map(str, seq)), e, o, se))
        if count % 100 == 0 or count == len(chosen):
            print(f"[{count}/{len(chosen)}] {time.time() - started:.0f}s", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(poster_rows)
    df.to_csv(out_dir / f"posters_max{args.max_texts}.csv", index=False)
    pd.DataFrame(order_rows, columns=["poster_idx", "order", "error", "text_overlap", "size_error"]).to_parquet(
        out_dir / f"all_orders_max{args.max_texts}.parquet", index=False)

    rule_names = [c for c in df.columns if c.startswith("pct: ")]
    gap = df["random"].mean() - df["best"].mean()
    summary = {
        "model": args.model_ckpt, "split": args.split, "size": "hidden" if S.size_hidden else "given",
        "error_measure": "mean |predicted - true box center| / canvas",
        "posters": len(df), "texts": int(df.n_texts.sum()),
        "mean_error": {k: float(df[k].mean()) for k in ["best", "random", "worst", "all_at_once"]},
        "best_vs_random_relative": float(gap / df["random"].mean()),
        "rules": {name[5:]: {"error": float(df[name[5:]].mean()),
                             "gap_closed": float((df["random"].mean() - df[name[5:]].mean()) / gap),
                             "share_of_orders_better": float(df[name].mean()),
                             "text_overlap": float(df[f"overlap: {name[5:]}"].mean()),
                             "size_error": float(df[f"size error: {name[5:]}"].mean()),
                             "best_order_starts_with_its_first_text": float(df[f"best first = {name[5:]} first"].mean())}
                  for name in rule_names},
        "chance_best_first_text": float((1 / df.n_texts).mean()),
        "text_overlap": {"true": float(df.overlap_true.mean()), "random": float(df.overlap_random.mean()),
                         "best_order": float(df.overlap_best_order.mean()),
                         "all_at_once": float(df.overlap_all_at_once.mean())},
        "size_error": {"random": float(df.size_error_random.mean()), "best_order": float(df.size_error_best_order.mean()),
                       "all_at_once": float(df.size_error_all_at_once.mean())},
        "by_n_texts": {str(k): {"posters": int(len(g)), "best": float(g.best.mean()), "random": float(g.random.mean()),
                                "worst": float(g.worst.mean()), "all_at_once": float(g.all_at_once.mean())}
                       for k, g in df.groupby("n_texts")},
    }
    json.dump(summary, open(out_dir / f"summary_max{args.max_texts}.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

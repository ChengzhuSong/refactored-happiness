#!/usr/bin/env python3
"""Compare the every-order pilots (2026-11-13): size given (main position model) vs size hidden (retrains with the
tightfit render embedding and with no render embedding). Same 1,542 test posters (2..6 texts) in all three.

Per setting: mean error (box center / canvas) of best, random (mean over all orders), worst, all at once, and every
rule, with the share of the random-to-best gap it closes; paired bootstrap 95% CIs (posters resampled) for the
pre-registered comparisons; size error and text overlap where available. Between the two size-hidden models: paired
differences of all-at-once, random and best error.
Usage: python scripts/order_pilot_compare.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SETTINGS = {
    "size given": "evaluations/order_pilot",
    "size hidden, tightfit render": "evaluations/order_pilot_sizehidden_tightfit",
    "size hidden, no render": "evaluations/order_pilot_sizehidden_norender",
    "size hidden, no render, seed 43": "evaluations/order_pilot_sizehidden_norender_s43",
    "size hidden, no render + spatial patches": "evaluations/order_pilot_sizehidden_norender_spatial_s42",
}
RULES = ["oracle: easy first", "net influence first", "certain first", "influence first", "largest box first",
         "longest text first", "stacking (bottom first)", "uncertain first", "influence last"]
rng = np.random.default_rng(0)


def ci(diff):
    diff = np.asarray(diff, dtype=float)
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    return [round(float(diff.mean()), 5), round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)]


def main():
    out, frames = {}, {}
    for name, d in SETTINGS.items():
        path = Path(d) / "posters_max6.csv"
        if not path.exists():
            print(f"missing {path}")
            continue
        df = pd.read_csv(path).set_index("poster_idx").sort_index()
        frames[name] = df
        gap = df["random"].mean() - df["best"].mean()
        res = {"posters": len(df),
               "error": {k: round(float(df[k].mean()), 4) for k in ("best", "random", "worst", "all_at_once")},
               "step_by_step_random_beats_all_at_once": round(float((df["random"] < df["all_at_once"]).mean()), 3),
               "best_beats_all_at_once": round(float((df["best"] < df["all_at_once"]).mean()), 3),
               "rules": {r: {"error": round(float(df[r].mean()), 4),
                             "gap_closed": round(float((df["random"].mean() - df[r].mean()) / gap), 3),
                             "best_order_starts_with_its_first_text": round(float(df[f"best first = {r} first"].mean()), 3)}
                         for r in RULES},
               "chance_first_text": round(float((1 / df.n_texts).mean()), 3),
               "ci_95": {"random - best": ci(df["random"] - df["best"]),
                         "all at once - random": ci(df["all_at_once"] - df["random"]),
                         "influence first - influence last": ci(df["influence first"] - df["influence last"]),
                         "net influence first - random": ci(df["net influence first"] - df["random"]),
                         "certain first - random": ci(df["certain first"] - df["random"]),
                         "largest box first - random": ci(df["largest box first"] - df["random"]),
                         "net influence first - largest box first": ci(df["net influence first"] - df["largest box first"])},
               "text_overlap": {k: round(float(df[c].mean()), 3) for k, c in
                                (("true", "overlap_true"), ("random", "overlap_random"), ("best order", "overlap_best_order"),
                                 ("influence first", "overlap: influence first"), ("influence last", "overlap: influence last"))}}
        if "size_error_random" in df:
            res["size_error"] = {k: round(float(df[c].mean()), 4) for k, c in
                                 (("all at once", "size_error_all_at_once"), ("random", "size_error_random"),
                                  ("best order", "size_error_best_order"),
                                  ("net influence first", "size error: net influence first"))}
            res["text_overlap"]["all at once"] = round(float(df["overlap_all_at_once"].mean()), 3)
        out[name] = res
    a, b = "size hidden, tightfit render", "size hidden, no render"
    if a in frames and b in frames:
        fa, fb = frames[a], frames[b]
        assert (fa.index == fb.index).all()
        out["tightfit - no render (paired)"] = {k: ci(fa[k] - fb[k]) for k in ("all_at_once", "random", "best")}
    ref = "size hidden, no render"
    for other in ("size hidden, no render, seed 43", "size hidden, no render + spatial patches"):
        if ref in frames and other in frames:
            out[f"{other} - {ref} (paired)"] = {k: ci(frames[other][k] - frames[ref][k]) for k in
                                                ("all_at_once", "random", "best", "net influence first")}
    g, h = "size given", a
    if g in frames and h in frames:
        out["size hidden (tightfit) - size given (paired)"] = {k: ci(frames[h][k] - frames[g].loc[frames[h].index, k])
                                                               for k in ("all_at_once", "random", "best")}
    Path("evaluations/order_pilot_compare.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

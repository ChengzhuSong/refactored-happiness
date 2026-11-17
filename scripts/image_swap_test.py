#!/usr/bin/env python3
"""Does the position model place texts from WHERE the free space is, or by recognising the images? (2026-11-13)

On the every-order pilot posters (2..6 texts), each text is placed ALONE (other texts removed) by the old model (size
given) and the new size-hidden no-render model, while the non-text elements are changed:
  bg    - the background's CONTENT is swapped for a photo background of another test poster (same box);
  deco  - one picture/shape (>= 1% of the canvas) is swapped for another poster's element of the same group, with the
          donor's own position and size (relative to the canvas);
  noimg - all non-text elements removed.
Donors come from test posters with a similar canvas aspect ratio (within 10%).
After a swap the old text positions are no longer "the answer", so placement quality is scored WITHOUT ground truth on
the rendered non-text composite: occlusion = mean saliency (OpenCV spectral residual) under the text boxes, readability
= mean edge strength (Sobel) under the text boxes, both divided by the image mean (1 = like an average spot; lower =
calmer spot); for deco also the share of text area on the new element's box. "adapted" = predictions made with the
swapped images, "stale" = predictions made with the original images, both scored on the swapped composite.
Sanity references on the original composite: designer layout and random positions (same box sizes).
Also: how far texts move per change, and train/test layout duplicates (training poster with the same canvas, the same
number of texts and text boxes matching within 2% of the canvas on average).
2026-11-17: models with spatial patch tokens (--patch-features) get their base layers re-rendered and re-encoded
(DINOv2-small, as in scripts/build_base_layer_patches.py) for every swap, and blank patches when images are removed;
per model also the error placed alone and with the true other texts, split by train/test layout duplicates.
The swaps use the same random draws as the first run (same seed), so results are comparable across runs.
Usage: python scripts/image_swap_test.py [--models old new new43 spatial] [--n-posters 0] [--n-render 8]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.order_common import DEFAULT_CKPT, PositionSetup  # noqa: E402
from scripts.render_order_examples import PANEL_H, background, font, panel  # noqa: E402

TEXT, BG, PIC, SHAPE = 0, 1, 2, 3  # analyze_element_group_influence.GROUPS
PHOTO_TYPES = (2, 4)  # type ids counted as pictures by element_groups
MODELS = {
    "old": (DEFAULT_CKPT, "test_textae_tighttext"),
    "new": ("checkpoints/order_sizehidden_norender_s42/best_epoch.pth", "test_textae_tighttext"),
    "new43": ("checkpoints/order_sizehidden_norender_s43/best_epoch.pth", "test_textae_tighttext"),
    "spatial": ("checkpoints/order_sizehidden_norender_spatial_s42/best_epoch.pth", "test_textae_tighttext"),
}
LABELS = {"old": "Old model (size given)", "new": "New model (size hidden, no render)",
          "new43": "New model, second seed", "spatial": "Spatial model (new model + 8x8 DINOv2 patches of the base layers)"}
SIDE = 384  # metric composites: longer side in px


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-posters", type=int, default=0, help="0 = all pilot posters")
    p.add_argument("--n-render", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261113)
    p.add_argument("--out-dir", default="evaluations/image_swap")
    p.add_argument("--dup-threshold", type=float, default=0.02)
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--render-model", default=None, help="model drawn in the example sheets (default: spatial if run)")
    return p.parse_args()


class PatchEncoder:
    """re-render the base layers of a (modified) poster and encode them like the stored patch features"""

    def __init__(self):
        import torch
        from transformers import AutoModel
        from scripts.build_base_layer_patches import MEAN, MIN_COVERAGE, STD, render
        self.torch, self.render, self.mean, self.std, self.min_cov = torch, render, MEAN, STD, MIN_COVERAGE
        self.model = AutoModel.from_pretrained("facebook/dinov2-small").eval()

    def job(self, rows, canvas_px):
        W, H = float(canvas_px[0]), float(canvas_px[1])
        layers = [(r.image, r.left, r.top, r.width, r.height, r.angle, r.opacity) for r in rows.itertuples()
                  if not r.text and r.width * r.height >= self.min_cov * W * H]
        return (W, H), layers

    def __call__(self, jobs):
        out = [self.render(j) for j in jobs]
        arr = np.stack([o[0] for o in out]).astype(np.float32) / 255
        x = self.torch.from_numpy(((arr - self.mean) / self.std).transpose(0, 3, 1, 2)).float()
        with self.torch.no_grad():
            h = self.model(pixel_values=x).last_hidden_state[:, 1:, :].reshape(-1, 16, 16, 384).permute(0, 3, 1, 2)
            h = self.torch.nn.functional.avg_pool2d(h, 2).permute(0, 2, 3, 1).reshape(-1, 64, 384).numpy()
        sal = np.log1p(np.stack([o[1] for o in out]))[..., None]
        return np.concatenate([h, sal], -1).astype(np.float16).astype(np.float32)


def key(pid):
    s = str(pid)
    return s.split("'")[1] if "'" in s else s


def composite(rows, canvas_px, side=SIDE):
    W, H = canvas_px
    s = side / max(W, H)
    img = Image.new("RGBA", (max(1, round(W * s)), max(1, round(H * s))), (255, 255, 255, 255))
    for r in rows.itertuples():
        if r.text:
            continue
        try:
            el = Image.open(ROOT / "data/crello" / r.image).convert("RGBA")
        except (FileNotFoundError, OSError):
            continue
        bw, bh = max(1, round(r.width * s)), max(1, round(r.height * s))
        el = el.resize((bw, bh), Image.Resampling.BILINEAR)
        if r.angle:
            el = el.rotate(-r.angle, expand=True)
        if r.opacity < 1:
            el.putalpha(el.getchannel("A").point(lambda v: int(v * r.opacity)))
        img.paste(el, (round(r.left * s + (bw - el.width) / 2), round(r.top * s + (bh - el.height) / 2)), el)
    return np.asarray(img.convert("RGB"))


SAL = cv2.saliency.StaticSaliencySpectralResidual_create()


def maps(img):
    ok, sal = SAL.computeSaliency(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    sal = sal.astype(np.float32) if ok else np.zeros(img.shape[:2], np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    return sal, grad


def under_boxes(m, boxes, canvas):
    """mean of map m under the union of boxes (left, top, w, h in canvas units), divided by the image mean"""
    h, w = m.shape
    mask = np.zeros((h, w), bool)
    for b in boxes:
        x0, y0 = b[0] / canvas[0] * w, b[1] / canvas[1] * h
        x1, y1 = (b[0] + b[2]) / canvas[0] * w, (b[1] + b[3]) / canvas[1] * h
        x0, x1 = int(np.clip(np.floor(x0), 0, w)), int(np.clip(np.ceil(x1), 0, w))
        y0, y1 = int(np.clip(np.floor(y0), 0, h)), int(np.clip(np.ceil(y1), 0, h))
        mask[y0:y1, x0:x1] = True
    if not mask.any() or m.mean() <= 1e-9:
        return np.nan
    return float(m[mask].mean() / m.mean())


def share_on(boxes, region):
    tot = inter = 0.0
    for b in boxes:
        iw = max(0.0, min(b[0] + b[2], region[0] + region[2]) - max(b[0], region[0]))
        ih = max(0.0, min(b[1] + b[3], region[1] + region[3]) - max(b[1], region[1]))
        inter += iw * ih
        tot += max(b[2], 0) * max(b[3], 0)
    return inter / tot if tot > 0 else np.nan


def move(a, b, canvas):
    ca, cb = a[:, :2] + a[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2
    return float(np.mean(np.abs(ca - cb) / canvas))


def ci(x, rng):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return None
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return [round(float(x.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4),
            int(len(x))]


def text_layouts(split):
    el = pd.read_parquet(ROOT / f"data/crello/crello_{split}_elements_per_image_textae_tighttext.parquet",
                         columns=["poster_id", "left", "top", "width", "height", "text", "canvas_width", "canvas_height"])
    el = el[el.text.fillna("").astype(str).str.strip() != ""]
    out = {}
    for pid, g in el.groupby("poster_id"):
        cw, ch = float(g.canvas_width.iloc[0]), float(g.canvas_height.iloc[0])
        out[pid] = ((int(round(cw)), int(round(ch)), len(g)),
                    np.c_[(g.left + g.width / 2) / cw, (g.top + g.height / 2) / ch, g.width / cw, g.height / ch])
    return out


def duplicates(pilot_ids, threshold):
    test, train = text_layouts("test"), text_layouts("train")
    by_key = {}
    for pid, (k, c) in train.items():
        by_key.setdefault(k, []).append((pid, c))
    rows = []
    for pid in pilot_ids:
        if pid not in test:
            continue
        k, c = test[pid]
        best, best_pid = np.inf, None
        for tpid, tc in by_key.get(k, []):
            cost = np.abs(c[:, None, :] - tc[None, :, :]).mean(-1)
            i, j = linear_sum_assignment(cost)
            d = float(cost[i, j].mean())
            if d < best:
                best, best_pid = d, tpid
        rows.append({"poster_id": pid, "nearest_train_layout_distance": best, "nearest_train_poster": best_pid,
                     "layout_duplicate": bool(best < threshold)})
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    (out_dir / "examples").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    names = list(dict.fromkeys(["old"] + args.models))
    setups = {k: PositionSetup(*MODELS[k]) for k in names}
    S0 = setups["old"]
    enc = PatchEncoder() if any(S.patches is not None for S in setups.values()) else None
    render_model = args.render_model or ("spatial" if "spatial" in setups else "new")
    enc_check = []
    fields = S0.fields
    pos_s, pos_e = fields["pos"]["offset"]
    size_s, size_e = fields["size"]["offset"]
    ang_s, ang_e = fields["angle"]["offset"]
    op_s, op_e = fields["opacity"]["offset"]
    el = pd.read_parquet(ROOT / "data/crello/crello_test_elements_per_image_textae_tighttext.parquet",
                         columns=["poster_id", "element_index", "left", "top", "width", "height", "angle", "opacity",
                                  "image", "preview", "text"])
    el["text"] = el.text.fillna("").astype(str)
    el_by = {pid: g.sort_values("element_index").reset_index(drop=True) for pid, g in el.groupby("poster_id")}
    pilot = pd.read_csv("evaluations/order_pilot/posters_max6.csv")
    posters = pilot.poster_idx.to_numpy()
    if args.n_posters:
        posters = np.sort(rng.choice(posters, args.n_posters, replace=False))

    N = S0.x_all.shape[0]
    canvas = S0.canvas_all
    aspect = np.log(canvas[:, 0] / canvas[:, 1])
    size_all = np.asarray(S0.x_all[:, :, size_s:size_e])
    area = np.clip(size_all[..., 0], 0, None) * np.clip(size_all[..., 1], 0, None) / (canvas[:, None, 0] * canvas[:, None, 1])
    valid = S0.mask_all == 1
    bg_pool = [(q, s) for q, s in zip(*np.nonzero(valid & (S0.group == BG) & np.isin(S0.type_all, PHOTO_TYPES)))]
    deco_pool = {g: [(q, s) for q, s in zip(*np.nonzero(valid & (S0.group == g) & (area >= 0.01)))] for g in (PIC, SHAPE)}

    def donor(pool, p):
        cand = [(q, s) for q, s in pool if q != p and abs(aspect[q] - aspect[p]) < np.log(1.1)]
        return cand[rng.integers(len(cand))] if cand else None

    render_set = set()
    records, examples = [], []
    for count, p in enumerate(posters, start=1):
        pid = key(S0.poster_ids[p])
        rows = el_by.get(pid)
        if rows is None:
            continue
        T = S0.texts(p)
        cv_ = canvas[p]
        canvas_px = (canvas[p] * 1000).round().astype(int)
        nontext = [int(s) for s in np.flatnonzero(valid[p] & (S0.group[p] != TEXT))]
        rec = {"poster_idx": int(p), "poster_id": pid, "n_texts": len(T)}

        # --- background content swap (same box) ---
        bg_slots = [s for s in nontext if S0.group[p, s] == BG]
        bg_swap = None
        if bg_slots:
            s = max(bg_slots, key=lambda k: area[p, k])
            d = donor(bg_pool, p)
            if d is not None and s < len(rows):
                q, r = d
                xv = np.array(S0.x_all[q, r], dtype=np.float32)
                orig = np.array(S0.x_all[p, s], dtype=np.float32)
                for a, b in ((pos_s, pos_e), (size_s, size_e), (ang_s, ang_e), (op_s, op_e)):
                    xv[a:b] = orig[a:b]
                drow = el_by[key(S0.poster_ids[q])].iloc[r]
                rows_bg = rows.copy()
                rows_bg.loc[s, "image"] = drow.image
                bg_swap = (s, {"x": xv, "type": int(S0.type_all[q, r])}, rows_bg)
                rec["bg_donor"] = f"{q}:{r}"
        # --- decoration swap (content and box) ---
        deco_slots = [s for s in nontext if S0.group[p, s] in (PIC, SHAPE) and area[p, s] >= 0.01 and s < len(rows)]
        deco_swap = None
        if deco_slots:
            s = deco_slots[rng.integers(len(deco_slots))]
            d = donor(deco_pool[int(S0.group[p, s])], p)
            if d is not None:
                q, r = d
                xv = np.array(S0.x_all[q, r], dtype=np.float32)
                scale = canvas[p] / canvas[q]
                xv[pos_s:pos_e] = xv[pos_s:pos_e] * scale
                xv[size_s:size_e] = xv[size_s:size_e] * scale
                drow = el_by[key(S0.poster_ids[q])].iloc[r]
                rows_de = rows.copy()
                sx, sy = canvas_px / (canvas[q] * 1000)
                rows_de.loc[s, ["image", "left", "top", "width", "height", "angle", "opacity"]] = [
                    drow.image, drow.left * sx, drow.top * sy, drow.width * sx, drow.height * sy, drow.angle, drow.opacity]
                box = np.r_[xv[pos_s:pos_e], xv[size_s:size_e]]
                deco_swap = (s, {"x": xv, "type": int(S0.type_all[q, r])}, rows_de, box)
                rec["deco_donor"] = f"{q}:{r}"

        img_o = composite(rows, canvas_px)
        sal_o, grad_o = maps(img_o)
        if bg_swap:
            img_b = composite(bg_swap[2], canvas_px)
            sal_b, grad_b = maps(img_b)
        if deco_swap:
            img_d = composite(deco_swap[2], canvas_px)
            sal_d, grad_d = maps(img_d)
        pt = {}
        if enc is not None:
            jobs = [enc.job(rows, canvas_px), ((float(canvas_px[0]), float(canvas_px[1])), [])]
            jobs += [enc.job(bg_swap[2], canvas_px)] if bg_swap else []
            jobs += [enc.job(deco_swap[2], canvas_px)] if deco_swap else []
            e = enc(jobs)
            pt = {"orig": e[0], "noimg": e[1]}
            k = 2
            if bg_swap:
                pt["bg"], k = e[k], k + 1
            if deco_swap:
                pt["deco"] = e[k]
        truth = np.array([np.r_[S0.gt(p, t), S0.size(p, t)] for t in T])
        rand = truth.copy()
        rand[:, 0] = rng.uniform(0, 1, len(T)) * np.maximum(cv_[0] - truth[:, 2], 0)
        rand[:, 1] = rng.uniform(0, 1, len(T)) * np.maximum(cv_[1] - truth[:, 3], 0)
        for name, sal, grad in (("truth", sal_o, grad_o),):
            rec["occ_truth"], rec["rea_truth"] = under_boxes(sal, truth, cv_), under_boxes(grad, truth, cv_)
        rec["occ_random"], rec["rea_random"] = under_boxes(sal_o, rand, cv_), under_boxes(grad_o, rand, cv_)

        preds = {}
        for m, S in setups.items():
            others = lambda t: tuple(o for o in T if o != t)
            base = S.predict(p, [(t, others(t), {}) for t in T], boxes=True)
            true_ctx = S.predict(p, [(t, (), {}) for t in T], boxes=True)
            noimg = S.predict(p, [(t, others(t) + tuple(nontext), {}) for t in T], boxes=True, patches=pt.get("noimg"))
            if S.patches is not None and len(enc_check) < 50:  # re-encoding the original must match the stored patches
                enc_check.append(float(np.abs(pt["orig"] - np.asarray(S.patches[p], dtype=np.float32)).max()))
            err = lambda a: float(np.mean(np.abs((a[:, :2] + a[:, 2:] / 2) - (truth[:, :2] + truth[:, 2:] / 2)) / cv_))
            rec[f"{m}_err_alone"], rec[f"{m}_err_true_texts"] = err(base), err(true_ctx)
            rec[f"{m}_move_true_texts"] = move(base, true_ctx, cv_)
            rec[f"{m}_move_noimg"] = move(base, noimg, cv_)
            rec[f"{m}_occ_orig"], rec[f"{m}_rea_orig"] = under_boxes(sal_o, base, cv_), under_boxes(grad_o, base, cv_)
            preds[m] = {"base": base, "noimg": noimg}
            if bg_swap:
                pb = S.predict(p, [(t, others(t), {bg_swap[0]: bg_swap[1]}) for t in T], boxes=True, patches=pt.get("bg"))
                preds[m]["bg"] = pb
                rec[f"{m}_move_bg"] = move(base, pb, cv_)
                rec[f"{m}_occ_bg_adapted"], rec[f"{m}_occ_bg_stale"] = under_boxes(sal_b, pb, cv_), under_boxes(sal_b, base, cv_)
                rec[f"{m}_rea_bg_adapted"], rec[f"{m}_rea_bg_stale"] = under_boxes(grad_b, pb, cv_), under_boxes(grad_b, base, cv_)
            if deco_swap:
                pdc = S.predict(p, [(t, others(t), {deco_swap[0]: deco_swap[1]}) for t in T], boxes=True,
                                patches=pt.get("deco"))
                preds[m]["deco"] = pdc
                rec[f"{m}_move_deco"] = move(base, pdc, cv_)
                rec[f"{m}_on_deco_adapted"], rec[f"{m}_on_deco_stale"] = share_on(pdc, deco_swap[3]), share_on(base, deco_swap[3])
                rec[f"{m}_occ_deco_adapted"], rec[f"{m}_occ_deco_stale"] = under_boxes(sal_d, pdc, cv_), under_boxes(sal_d, base, cv_)
        if deco_swap:
            rec["truth_on_new_deco"] = share_on(truth, deco_swap[3])
        records.append(rec)
        if bg_swap and deco_swap and len(examples) < 400:
            examples.append((p, rows, bg_swap, deco_swap, preds[render_model], (sal_b, img_b)))
        if count % 200 == 0:
            print(f"[{count}/{len(posters)}]", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "per_poster.csv", index=False)
    crng = np.random.default_rng(0)
    summary = {"posters": len(df), "with_bg_swap": int(df.bg_donor.notna().sum()), "with_deco_swap": int(df.deco_donor.notna().sum()),
               "sanity_original_images": {
                   "occlusion": {"designer": ci(df.occ_truth, crng), "random positions": ci(df.occ_random, crng),
                                 **{f"{m} model": ci(df[f"{m}_occ_orig"], crng) for m in setups}},
                   "edge strength": {"designer": ci(df.rea_truth, crng), "random positions": ci(df.rea_random, crng),
                                     **{f"{m} model": ci(df[f"{m}_rea_orig"], crng) for m in setups}}},
               "truth_share_on_new_deco_box": ci(df.truth_on_new_deco, crng)}
    if enc_check:
        summary["patch_reencode_check_max_abs_diff"] = round(max(enc_check), 4)
    for m in setups:
        summary[m] = {
            "error placed alone": ci(df[f"{m}_err_alone"], crng),
            "error with the true other texts": ci(df[f"{m}_err_true_texts"], crng),
            "movement (center, canvas fraction)": {k: ci(df[f"{m}_move_{k}"], crng) for k in ("true_texts", "bg", "deco", "noimg")},
            "bg swap: occlusion adapted - stale": ci(df[f"{m}_occ_bg_adapted"] - df[f"{m}_occ_bg_stale"], crng),
            "bg swap: edge strength adapted - stale": ci(df[f"{m}_rea_bg_adapted"] - df[f"{m}_rea_bg_stale"], crng),
            "bg swap: occlusion adapted / stale (means)": [ci(df[f"{m}_occ_bg_adapted"], crng), ci(df[f"{m}_occ_bg_stale"], crng)],
            "deco swap: text share on new element adapted - stale": ci(df[f"{m}_on_deco_adapted"] - df[f"{m}_on_deco_stale"], crng),
            "deco swap: text share on new element adapted / stale (means)": [ci(df[f"{m}_on_deco_adapted"], crng), ci(df[f"{m}_on_deco_stale"], crng)],
            "deco swap: occlusion adapted - stale": ci(df[f"{m}_occ_deco_adapted"] - df[f"{m}_occ_deco_stale"], crng),
        }

    dup = duplicates(df.poster_id.tolist(), args.dup_threshold)
    dup.to_csv(out_dir / "layout_duplicates.csv", index=False)
    j = dup.merge(df, on="poster_id")
    summary["layout_duplicates"] = {
        "threshold": args.dup_threshold, "share_with_train_duplicate": round(float(j.layout_duplicate.mean()), 3),
        "median_nearest_distance": round(float(j.nearest_train_layout_distance.replace(np.inf, np.nan).median()), 4),
        **{f"{m}: error alone, duplicates / rest": [ci(j[j.layout_duplicate][f"{m}_err_alone"], crng),
                                                   ci(j[~j.layout_duplicate][f"{m}_err_alone"], crng)] for m in setups},
        **{f"{m}: occlusion on original, rest only": ci(j[~j.layout_duplicate][f"{m}_occ_orig"], crng) for m in setups}}
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))

    # --- qualitative sheets (new model), random posters with both swaps ---
    pick = rng.choice(len(examples), min(args.n_render, len(examples)), replace=False) if examples else []
    for i in pick:
        p, rows, bg_swap, deco_swap, pr, (sal_b, _) = examples[i]
        T = S0.texts(p)
        W, H = (canvas[p] * 1000).round().astype(int)
        sc = PANEL_H / H
        cv_ = canvas[p]
        bg0, bgb, bgd = background(rows, W, H), background(bg_swap[2], W, H), background(deco_swap[2], W, H)
        salimg = Image.fromarray((255 * sal_b / max(sal_b.max(), 1e-9)).astype(np.uint8)).resize((W, H)).convert("RGBA")
        blank = Image.new("RGBA", (W, H), (255, 255, 255, 255))
        box = lambda a: {t: a[k] for k, t in enumerate(T)}
        o = lambda m, a: under_boxes(m, a, cv_)
        sal_o, grad_o = maps(composite(rows, (W, H)))
        sal_d, _ = maps(composite(deco_swap[2], (W, H)))
        panels = [
            panel(bg0, rows, T, box(pr["base"]), None, f"original\nocclusion {o(sal_o, pr['base']):.2f}", sc),
            panel(bgb, bg_swap[2], T, box(pr["bg"]), None, f"background swapped: re-placed\nocclusion {o(sal_b, pr['bg']):.2f}", sc),
            panel(bgb, bg_swap[2], T, box(pr["base"]), None, f"background swapped: old spots\nocclusion {o(sal_b, pr['base']):.2f}", sc),
            panel(salimg, bg_swap[2], T, box(pr["bg"]), None, "saliency of swapped image\n(bright = important)", sc),
            panel(bgd, deco_swap[2], T, box(pr["deco"]), None,
                  f"element swapped: re-placed\non new element {share_on(pr['deco'], deco_swap[3]):.0%}", sc),
            panel(bgd, deco_swap[2], T, box(pr["base"]), None,
                  f"element swapped: old spots\non new element {share_on(pr['base'], deco_swap[3]):.0%}", sc),
            panel(blank, rows, T, box(pr["noimg"]), None, "all images removed", sc),
        ]
        cols, pw, ph = 4, panels[0].width, panels[0].height
        n_rows = (len(panels) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * pw + 8 * (cols - 1), n_rows * (ph + 8) + 30), "white")
        for k, pn in enumerate(panels):
            sheet.paste(pn, ((k % cols) * (pw + 8), (k // cols) * (ph + 8)))
        from PIL import ImageDraw
        ImageDraw.Draw(sheet).text((4, n_rows * (ph + 8) + 6), f"{LABELS[render_model]}; each text placed "
                                   "alone. Occlusion = saliency under the texts / image mean (lower = calmer spot).",
                                   fill=(90, 90, 90), font=font(13))
        sheet.save(out_dir / "examples" / f"swap_poster{p}_{render_model}.png")
    print("saved", len(pick), "example sheets to", out_dir / "examples")


if __name__ == "__main__":
    main()

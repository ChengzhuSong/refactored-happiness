#!/usr/bin/env python3
"""Evaluate text-text collision quality for masked-position predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-csv", required=True, help="Prediction CSV from plot_scatter_eval.py")
    parser.add_argument("--elements-parquet", required=True, help="crello_<split>_elements_per_image*.parquet")
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--coord-scale", type=float, default=1000.0)
    parser.add_argument(
        "--thresholds",
        default="0,0.01,0.05,0.10",
        help="Comma-separated target-area overlap-ratio thresholds for summary rates",
    )
    return parser.parse_args()


def fnum(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def overlap_areas(box, others):
    """Return per-other overlap areas for [left, top, width, height] boxes."""
    if others.size == 0:
        return np.zeros((0,), dtype=np.float64)
    x1, y1, w, h = box
    x2 = x1 + w
    y2 = y1 + h
    ox1 = others[:, 0]
    oy1 = others[:, 1]
    ox2 = ox1 + others[:, 2]
    oy2 = oy1 + others[:, 3]
    iw = np.maximum(0.0, np.minimum(x2, ox2) - np.maximum(x1, ox1))
    ih = np.maximum(0.0, np.minimum(y2, oy2) - np.maximum(y1, oy1))
    return iw * ih


def region_name(gt_top_norm):
    if gt_top_norm < 0.25:
        return "top"
    if gt_top_norm < 0.50:
        return "upper-mid"
    if gt_top_norm < 0.75:
        return "lower-mid"
    return "bottom"


def text_count_bucket(n):
    n = int(n)
    if n <= 3:
        return str(n)
    if n <= 5:
        return "4-5"
    if n <= 8:
        return "6-8"
    if n <= 12:
        return "9-12"
    return "13+"


def summarize(df, group_cols, thresholds):
    rows = []
    groups = [((), df)] if not group_cols else df.groupby(group_cols, dropna=False)
    for key, group in groups:
        if group.empty:
            continue
        if not isinstance(key, tuple):
            key = (key,)
        row = {col: value for col, value in zip(group_cols, key)}
        row.update(
            {
                "n": int(len(group)),
                "mae_top_px": float(group["abs_top_error_px"].mean()),
                "median_top_error_px": float(group["abs_top_error_px"].median()),
                "bias_top_px": float(group["signed_top_error_px"].mean()),
                "gt_overlap_ratio_mean": float(group["gt_overlap_ratio"].mean()),
                "pred_overlap_ratio_mean": float(group["pred_overlap_ratio"].mean()),
                "extra_overlap_ratio_mean": float(group["extra_overlap_ratio"].mean()),
            }
        )
        for threshold in thresholds:
            label = f"thr_{threshold:g}"
            row[f"gt_overlap_rate_{label}"] = float((group["gt_overlap_ratio"] > threshold).mean())
            row[f"pred_overlap_rate_{label}"] = float((group["pred_overlap_ratio"] > threshold).mean())
            row[f"extra_overlap_rate_{label}"] = float((group["extra_overlap_ratio"] > threshold).mean())
            clean = group[group["gt_overlap_ratio"] <= threshold]
            row[f"extra_on_gt_clean_rate_{label}"] = (
                float((clean["pred_overlap_ratio"] > threshold).mean()) if len(clean) else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
    pred = pd.read_csv(args.eval_csv)
    use_cols = [
        "poster_id",
        "element_index",
        "image_pos",
        "font",
        "left",
        "top",
        "width",
        "height",
        "canvas_width",
        "canvas_height",
    ]
    elems = pd.read_parquet(args.elements_parquet, columns=use_cols)
    elems["font"] = pd.to_numeric(elems["font"], errors="coerce").fillna(0).astype(int)
    for col in ["left", "top", "width", "height", "canvas_width", "canvas_height"]:
        elems[col] = pd.to_numeric(elems[col], errors="coerce")
    elems = elems.sort_values(["poster_id", "element_index", "image_pos"]).reset_index(drop=True)

    grouped = {
        poster_id: group.reset_index(drop=True)
        for poster_id, group in elems.groupby("poster_id", sort=False)
    }

    rows = []
    skipped = 0
    for rec in pred.itertuples(index=False):
        poster_id = str(rec.poster_id)
        slot_idx = int(rec.slot_idx)
        group = grouped.get(poster_id)
        if group is None or slot_idx < 0 or slot_idx >= len(group):
            skipped += 1
            continue
        target = group.iloc[slot_idx]
        if int(target["font"]) == 0:
            skipped += 1
            continue
        text_group = group[group["font"] != 0]
        text_slots = set(text_group.index.tolist())
        if slot_idx not in text_slots:
            skipped += 1
            continue
        others = text_group.drop(index=slot_idx, errors="ignore")
        other_boxes = others[["left", "top", "width", "height"]].to_numpy(dtype=np.float64)

        gt_box = np.array(
            [
                fnum(target["left"]),
                fnum(target["top"]),
                fnum(target["width"]),
                fnum(target["height"]),
            ],
            dtype=np.float64,
        )
        pred_top = fnum(rec.pred_1) * args.coord_scale
        pred_box = gt_box.copy()
        pred_box[1] = pred_top

        area = max(1e-9, gt_box[2] * gt_box[3])
        gt_pair_areas = overlap_areas(gt_box, other_boxes)
        pred_pair_areas = overlap_areas(pred_box, other_boxes)
        extra_pair_areas = np.maximum(0.0, pred_pair_areas - gt_pair_areas)

        gt_overlap_area = float(gt_pair_areas.sum())
        pred_overlap_area = float(pred_pair_areas.sum())
        extra_overlap_area = float(extra_pair_areas.sum())
        gt_top = fnum(target["top"])
        signed_error = pred_top - gt_top

        rows.append(
            {
                "poster_idx": int(rec.poster_idx),
                "poster_id": poster_id,
                "slot_idx": slot_idx,
                "n_text_elements": int(rec.n_text_elements),
                "text_count_bucket": text_count_bucket(rec.n_text_elements),
                "region": region_name(fnum(rec.gt_1)),
                "target_left": gt_box[0],
                "gt_top": gt_top,
                "pred_top": pred_top,
                "target_width": gt_box[2],
                "target_height": gt_box[3],
                "signed_top_error_px": signed_error,
                "abs_top_error_px": abs(signed_error),
                "gt_overlap_area": gt_overlap_area,
                "pred_overlap_area": pred_overlap_area,
                "extra_overlap_area": extra_overlap_area,
                "gt_overlap_ratio": gt_overlap_area / area,
                "pred_overlap_ratio": pred_overlap_area / area,
                "extra_overlap_ratio": extra_overlap_area / area,
                "gt_overlap_pairs": int((gt_pair_areas > 0).sum()),
                "pred_overlap_pairs": int((pred_pair_areas > 0).sum()),
                "extra_overlap_pairs": int(((pred_pair_areas > 0) & (gt_pair_areas <= 0)).sum()),
            }
        )

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(rows)
    detail.to_csv(f"{out_prefix}_target_overlap.csv", index=False)
    summarize(detail, [], thresholds).to_csv(f"{out_prefix}_summary.csv", index=False)
    summarize(detail, ["text_count_bucket"], thresholds).to_csv(
        f"{out_prefix}_by_text_count.csv", index=False
    )
    summarize(detail, ["region"], thresholds).to_csv(f"{out_prefix}_by_region.csv", index=False)

    print(f"Wrote {len(detail)} target records to {out_prefix}_target_overlap.csv")
    if skipped:
        print(f"Skipped {skipped} records that could not be matched to a text slot")
    print(f"Wrote summaries with thresholds: {thresholds}")


if __name__ == "__main__":
    main()

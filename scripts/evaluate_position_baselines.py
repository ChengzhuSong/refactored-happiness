#!/usr/bin/env python3
"""Evaluate non-neural baselines for text position prediction.

The baselines predict a text element's canvas-normalized center position:

    center_x = (left + width / 2) / canvas_width
    center_y = (top + height / 2) / canvas_height

They are meant as prior/context baselines for full-position masking, not as
replacement training code for the Transformer.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


BASELINES = (
    "global_mean",
    "bucket_prior",
    "local_text_mean",
    "similar_text_mean",
    "neighbor_interp",
)


def normalize_poster_id(value):
    if value is None:
        return ""
    value = str(value)
    for ch in ('"', "'", "(", ")", ","):
        value = value.replace(ch, "")
    return value.strip()


def source_split_name(split):
    if not split:
        return None
    return split.split("_", 1)[0]


def load_poster_ids(index_path):
    poster_ids = []
    with open(index_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            next(reader)
        except StopIteration:
            return poster_ids
        for row in reader:
            poster_ids.append(normalize_poster_id(row[0]) if row else "")
    return poster_ids


def load_canvas_sizes(base_dir, split, expected_count, coord_scale=1000.0):
    if not split:
        raise ValueError("A named split is required so poster ids can be mapped")
    index_path = os.path.join(base_dir, f"poster_input_{split}_index.csv")
    poster_ids = load_poster_ids(index_path)
    if len(poster_ids) != expected_count:
        raise ValueError(
            f"Poster index count mismatch for {split}: {len(poster_ids)} ids vs {expected_count} inputs"
        )

    csv_path = os.path.join(base_dir, f"crello_{source_split_name(split)}.csv")
    canvas_by_id = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = normalize_poster_id(row.get("id") or row.get("poster_id"))
            if not pid:
                continue
            try:
                canvas_by_id[pid] = (
                    float(row["canvas_width"]) / float(coord_scale),
                    float(row["canvas_height"]) / float(coord_scale),
                )
            except (KeyError, TypeError, ValueError):
                continue
    missing = [pid for pid in poster_ids if pid not in canvas_by_id]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"Missing canvas sizes for {len(missing)} posters in {split}; first: {preview}")
    return poster_ids, np.asarray([canvas_by_id[pid] for pid in poster_ids], dtype=np.float32)


def load_split(base_dir, split, coord_scale=1000.0):
    prefix = os.path.join(base_dir, f"poster_input_{split}")
    X = np.load(f"{prefix}_X.npy", mmap_mode="r")
    mask = np.load(f"{prefix}_mask.npy", mmap_mode="r")
    font = np.load(f"{prefix}_font_idx.npy", mmap_mode="r")
    typ = np.load(f"{prefix}_type_idx.npy", mmap_mode="r")
    with open(f"{prefix}_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    fields = {field["name"]: field for field in schema["fields"]}
    poster_ids, canvas = load_canvas_sizes(base_dir, split, X.shape[0], coord_scale=coord_scale)
    return {
        "split": split,
        "X": X,
        "mask": mask,
        "font": font,
        "type": typ,
        "fields": fields,
        "poster_ids": poster_ids,
        "canvas": canvas,
    }


def field_slice(fields, name):
    start, end = fields[name]["offset"]
    return slice(start, end)


def text_count_bucket(count):
    count = int(count)
    if count <= 1:
        return "1"
    if count == 2:
        return "2"
    if count == 3:
        return "3"
    if count <= 5:
        return "4-5"
    if count <= 10:
        return "6-10"
    return "11+"


def rank_bucket(rank):
    rank = int(rank)
    if rank <= 1:
        return "1"
    if rank == 2:
        return "2"
    if rank == 3:
        return "3"
    if rank <= 5:
        return "4-5"
    if rank <= 10:
        return "6-10"
    return "11+"


def quantile_bucket(value, edges):
    index = int(np.searchsorted(edges, float(value), side="right"))
    return f"q{index + 1}"


def band(value):
    value = min(max(float(value), 0.0), 0.999999)
    return int(value * 3)


def region_label(center):
    x_names = ["left", "middle", "right"]
    y_names = ["upper", "middle", "lower"]
    return f"{y_names[band(center[1])]}-{x_names[band(center[0])]}"


def vector_key(name, *parts):
    return (name,) + tuple(parts)


class MeanTable:
    def __init__(self):
        self.sums = defaultdict(lambda: np.zeros(2, dtype=np.float64))
        self.counts = defaultdict(int)

    def add(self, key, value):
        self.sums[key] += np.asarray(value, dtype=np.float64)
        self.counts[key] += 1

    def mean(self, key, exclude_value=None):
        count = self.counts.get(key, 0)
        if count <= 0:
            return None
        total = self.sums[key]
        if exclude_value is not None and count > 1:
            total = total - np.asarray(exclude_value, dtype=np.float64)
            count = count - 1
        elif exclude_value is not None and count <= 1:
            return None
        return total / count


def collect_records(data, area_edges=None, target_mode="all-text", seed=714):
    fields = data["fields"]
    pos_sl = field_slice(fields, "pos")
    size_sl = field_slice(fields, "size")
    rng = np.random.default_rng(int(seed))
    records = []

    for poster_idx in range(data["X"].shape[0]):
        valid_text = np.flatnonzero((data["mask"][poster_idx] == 1) & (data["font"][poster_idx] != 0))
        if valid_text.size == 0:
            continue
        if target_mode == "one-text-per-poster":
            target_slots = [int(rng.choice(valid_text))]
        elif target_mode == "all-text":
            target_slots = [int(slot) for slot in valid_text]
        else:
            raise ValueError(f"Unknown target mode: {target_mode}")

        pos = np.asarray(data["X"][poster_idx, :, pos_sl], dtype=np.float64)
        size = np.asarray(data["X"][poster_idx, :, size_sl], dtype=np.float64)
        canvas = np.asarray(data["canvas"][poster_idx], dtype=np.float64)
        canvas = np.maximum(canvas, 1e-9)
        center = (pos + 0.5 * size) / canvas
        size_canvas = size / canvas
        area = np.clip(size_canvas[:, 0], 0.0, None) * np.clip(size_canvas[:, 1], 0.0, None)

        rank_order = valid_text[np.argsort(-area[valid_text], kind="mergesort")]
        ranks = {int(slot): rank + 1 for rank, slot in enumerate(rank_order)}
        n_text = int(valid_text.size)

        for slot in target_slots:
            rb = rank_bucket(ranks[slot])
            cb = text_count_bucket(n_text)
            sb = quantile_bucket(area[slot], area_edges) if area_edges is not None else "q?"
            role = int(data["type"][poster_idx, slot])
            rec = {
                "poster_idx": poster_idx,
                "poster_id": data["poster_ids"][poster_idx],
                "slot_idx": slot,
                "slot_pos": pos[slot].copy(),
                "slot_size": size[slot].copy(),
                "canvas": canvas.copy(),
                "center": np.clip(center[slot], -10.0, 10.0),
                "area": float(area[slot]),
                "size_canvas": size_canvas[slot].copy(),
                "n_text_elements": n_text,
                "target_rank": ranks[slot],
                "rank_bucket": rb,
                "text_count_bucket": cb,
                "size_bucket": sb,
                "role_idx": role,
                "all_text_slots": valid_text.copy(),
                "all_centers": center.copy(),
                "all_areas": area.copy(),
                "all_roles": np.asarray(data["type"][poster_idx], dtype=np.int64),
            }
            records.append(rec)
    return records


def fit_area_edges(train_data, n_bins=5):
    fields = train_data["fields"]
    size_sl = field_slice(fields, "size")
    areas = []
    for poster_idx in range(train_data["X"].shape[0]):
        valid_text = np.flatnonzero((train_data["mask"][poster_idx] == 1) & (train_data["font"][poster_idx] != 0))
        if valid_text.size == 0:
            continue
        size = np.asarray(train_data["X"][poster_idx, :, size_sl], dtype=np.float64)
        canvas = np.asarray(train_data["canvas"][poster_idx], dtype=np.float64)
        canvas = np.maximum(canvas, 1e-9)
        size_canvas = size / canvas
        area = np.clip(size_canvas[:, 0], 0.0, None) * np.clip(size_canvas[:, 1], 0.0, None)
        areas.extend(area[valid_text].tolist())
    if not areas:
        raise ValueError("No train text records found for area buckets")
    quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
    edges = np.quantile(np.asarray(areas, dtype=np.float64), quantiles)
    return np.unique(edges)


def fit_prior_table(records):
    table = MeanTable()
    for rec in records:
        value = rec["center"]
        rb = rec["rank_bucket"]
        sb = rec["size_bucket"]
        cb = rec["text_count_bucket"]
        role = rec["role_idx"]
        table.add(vector_key("global"), value)
        table.add(vector_key("rank_size_count_role", rb, sb, cb, role), value)
        table.add(vector_key("rank_size_count", rb, sb, cb), value)
        table.add(vector_key("rank_size", rb, sb), value)
        table.add(vector_key("rank_count", rb, cb), value)
        table.add(vector_key("rank", rb), value)
        table.add(vector_key("size", sb), value)
        table.add(vector_key("count", cb), value)
    return table


def predict_bucket_prior(rec, table, exclude_self=False):
    rb = rec["rank_bucket"]
    sb = rec["size_bucket"]
    cb = rec["text_count_bucket"]
    role = rec["role_idx"]
    exclude = rec["center"] if exclude_self else None
    keys = [
        vector_key("rank_size_count_role", rb, sb, cb, role),
        vector_key("rank_size_count", rb, sb, cb),
        vector_key("rank_size", rb, sb),
        vector_key("rank_count", rb, cb),
        vector_key("rank", rb),
        vector_key("size", sb),
        vector_key("count", cb),
        vector_key("global"),
    ]
    for key in keys:
        pred = table.mean(key, exclude_value=exclude)
        if pred is not None:
            return pred
    raise RuntimeError("Prior table is empty")


def predict_global(rec, table, exclude_self=False):
    return table.mean(vector_key("global"), exclude_value=rec["center"] if exclude_self else None)


def other_text_slots(rec):
    return np.asarray([slot for slot in rec["all_text_slots"] if int(slot) != int(rec["slot_idx"])], dtype=np.int64)


def predict_local_text_mean(rec, fallback):
    others = other_text_slots(rec)
    if others.size == 0:
        return fallback
    return np.mean(rec["all_centers"][others], axis=0)


def predict_similar_text_mean(rec, fallback):
    others = other_text_slots(rec)
    if others.size == 0:
        return fallback
    target_area = max(float(rec["area"]), 1e-9)
    other_area = np.maximum(rec["all_areas"][others], 1e-9)
    log_area_distance = np.abs(np.log(other_area / target_area))
    same_role_bonus = (rec["all_roles"][others] == int(rec["role_idx"])).astype(np.float64) * 0.5
    weights = np.exp(-2.0 * log_area_distance) + same_role_bonus
    if float(weights.sum()) <= 1e-12:
        return fallback
    return np.average(rec["all_centers"][others], axis=0, weights=weights)


def predict_neighbor_interp(rec, fallback):
    others = other_text_slots(rec)
    if others.size == 0:
        return fallback
    slot = int(rec["slot_idx"])
    prev_slots = others[others < slot]
    next_slots = others[others > slot]
    picked = []
    if prev_slots.size:
        picked.append(int(prev_slots.max()))
    if next_slots.size:
        picked.append(int(next_slots.min()))
    if not picked:
        return fallback
    return np.mean(rec["all_centers"][picked], axis=0)


def predict_all(rec, table, exclude_self=False):
    bucket = predict_bucket_prior(rec, table, exclude_self=exclude_self)
    return {
        "global_mean": predict_global(rec, table, exclude_self=exclude_self),
        "bucket_prior": bucket,
        "local_text_mean": predict_local_text_mean(rec, bucket),
        "similar_text_mean": predict_similar_text_mean(rec, bucket),
        "neighbor_interp": predict_neighbor_interp(rec, bucket),
    }


def metric_summary(rows):
    if not rows:
        return {}
    err_x = np.asarray([abs(row["pred_0"] - row["gt_0"]) for row in rows], dtype=np.float64)
    err_y = np.asarray([abs(row["pred_1"] - row["gt_1"]) for row in rows], dtype=np.float64)
    diff_x = np.asarray([row["pred_0"] - row["gt_0"] for row in rows], dtype=np.float64)
    diff_y = np.asarray([row["pred_1"] - row["gt_1"] for row in rows], dtype=np.float64)
    canvas_w = np.asarray([row["canvas_width"] for row in rows], dtype=np.float64)
    canvas_h = np.asarray([row["canvas_height"] for row in rows], dtype=np.float64)
    dist_norm = np.sqrt(diff_x**2 + diff_y**2)
    dist_px = np.sqrt((diff_x * canvas_w) ** 2 + (diff_y * canvas_h) ** 2)
    return {
        "n": len(rows),
        "mae_x": float(err_x.mean()),
        "mae_y": float(err_y.mean()),
        "rmse_x": float(np.sqrt(np.mean(diff_x**2))),
        "rmse_y": float(np.sqrt(np.mean(diff_y**2))),
        "median_abs_x": float(np.median(err_x)),
        "median_abs_y": float(np.median(err_y)),
        "center_dist_mean": float(dist_norm.mean()),
        "center_dist_rmse": float(np.sqrt(np.mean(dist_norm**2))),
        "center_dist_median": float(np.median(dist_norm)),
        "center_dist_px_mean": float(dist_px.mean()),
        "center_dist_px_median": float(np.median(dist_px)),
        "region_acc": float(np.mean([row["region_correct"] for row in rows])),
        "x_band_acc": float(np.mean([row["x_band_correct"] for row in rows])),
        "y_band_acc": float(np.mean([row["y_band_correct"] for row in rows])),
        "bias_x": float(diff_x.mean()),
        "bias_y": float(diff_y.mean()),
    }


def materialize_rows(records, table, eval_split, train_split):
    rows_by_baseline = {name: [] for name in BASELINES}
    exclude_self = eval_split == train_split
    for rec in records:
        gt = np.asarray(rec["center"], dtype=np.float64)
        preds = predict_all(rec, table, exclude_self=exclude_self)
        canvas_w = float(rec["canvas"][0] * 1000.0)
        canvas_h = float(rec["canvas"][1] * 1000.0)
        midpoint_x = float(gt[0] * canvas_w)
        midpoint_y = float(gt[1] * canvas_h)
        gt_region = region_label(gt)
        for name, pred in preds.items():
            pred = np.asarray(pred, dtype=np.float64)
            pred_region = region_label(pred)
            row = {
                "baseline": name,
                "poster_idx": int(rec["poster_idx"]),
                "poster_id": rec["poster_id"],
                "slot_idx": int(rec["slot_idx"]),
                "slot_pos_0": float(rec["slot_pos"][0]),
                "slot_pos_1": float(rec["slot_pos"][1]),
                "slot_size_0": float(rec["slot_size"][0]),
                "slot_size_1": float(rec["slot_size"][1]),
                "midpoint_x": midpoint_x,
                "midpoint_y": midpoint_y,
                "canvas_width": canvas_w,
                "canvas_height": canvas_h,
                "n_text_elements": int(rec["n_text_elements"]),
                "target_rank": int(rec["target_rank"]),
                "rank_bucket": rec["rank_bucket"],
                "size_bucket": rec["size_bucket"],
                "text_count_bucket": rec["text_count_bucket"],
                "role_idx": int(rec["role_idx"]),
                "gt_0": float(gt[0]),
                "gt_1": float(gt[1]),
                "pred_0": float(pred[0]),
                "pred_1": float(pred[1]),
                "abs_err_0": float(abs(pred[0] - gt[0])),
                "abs_err_1": float(abs(pred[1] - gt[1])),
                "gt_region": gt_region,
                "pred_region": pred_region,
                "region_correct": int(pred_region == gt_region),
                "x_band_correct": int(band(pred[0]) == band(gt[0])),
                "y_band_correct": int(band(pred[1]) == band(gt[1])),
            }
            rows_by_baseline[name].append(row)
    return rows_by_baseline


def write_rows(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_metrics(path, split_label, target_mode, rows_by_baseline):
    metric_rows = []
    for baseline, rows in rows_by_baseline.items():
        metrics = metric_summary(rows)
        metrics.update({
            "split": split_label,
            "target_mode": target_mode,
            "baseline": baseline,
        })
        metric_rows.append(metrics)
    metric_rows.sort(key=lambda row: row.get("center_dist_mean", math.inf))
    write_rows(path, metric_rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default="data/crello")
    parser.add_argument("--train-split", default="train_textae")
    parser.add_argument("--eval-split", default="test_textae")
    parser.add_argument(
        "--target-mode",
        choices=["all-text", "one-text-per-poster"],
        default="all-text",
    )
    parser.add_argument("--seed", type=int, default=714)
    parser.add_argument("--coord-scale", type=float, default=1000.0)
    parser.add_argument("--out-dir", default="evaluations/position_baselines")
    parser.add_argument("--prefix", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    train = load_split(args.base_dir, args.train_split, coord_scale=args.coord_scale)
    eval_data = train if args.eval_split == args.train_split else load_split(
        args.base_dir,
        args.eval_split,
        coord_scale=args.coord_scale,
    )
    area_edges = fit_area_edges(train)
    train_records = collect_records(train, area_edges=area_edges, target_mode="all-text", seed=args.seed)
    table = fit_prior_table(train_records)
    eval_records = collect_records(
        eval_data,
        area_edges=area_edges,
        target_mode=args.target_mode,
        seed=args.seed,
    )
    rows_by_baseline = materialize_rows(
        eval_records,
        table,
        eval_split=args.eval_split,
        train_split=args.train_split,
    )

    prefix = args.prefix
    if prefix is None:
        split_name = source_split_name(args.eval_split) or args.eval_split
        suffix = "1text" if args.target_mode == "one-text-per-poster" else "alltext"
        prefix = f"{split_name}_{suffix}_seed{args.seed}"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / f"{prefix}_metrics.csv"
    write_metrics(metrics_path, args.eval_split, args.target_mode, rows_by_baseline)
    print(f"Wrote metrics to {metrics_path}")
    for baseline, rows in rows_by_baseline.items():
        csv_path = out_dir / f"{prefix}_{baseline}.csv"
        write_rows(csv_path, rows)
        print(f"Wrote {len(rows)} rows to {csv_path}")


if __name__ == "__main__":
    main()

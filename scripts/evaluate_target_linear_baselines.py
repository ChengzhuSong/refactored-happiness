#!/usr/bin/env python3
"""Evaluate target-only linear baselines for masked text size/position tasks.

The goal is a deliberately simple baseline:

* target_geometry: interpretable visible geometry/count features only
* target_geometry_font: same features plus one-hot font id

For size prediction, target width/height are never used as input.
For position prediction, target left/top are never used as input.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np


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


def load_canvas_sizes(base_dir, split, expected_count, coord_scale):
    index_path = Path(base_dir) / f"poster_input_{split}_index.csv"
    poster_ids = load_poster_ids(index_path)
    if len(poster_ids) != expected_count:
        raise ValueError(
            f"Poster index count mismatch for {split}: "
            f"{len(poster_ids)} ids vs {expected_count} inputs"
        )

    csv_path = Path(base_dir) / f"crello_{source_split_name(split)}.csv"
    canvas_by_id = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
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
        raise ValueError(
            f"Missing canvas sizes for {len(missing)} posters in {split}; first: {preview}"
        )
    canvas = np.asarray([canvas_by_id[pid] for pid in poster_ids], dtype=np.float64)
    return poster_ids, canvas


def load_split(base_dir, split, coord_scale):
    prefix = Path(base_dir) / f"poster_input_{split}"
    X = np.load(f"{prefix}_X.npy", mmap_mode="r")
    mask = np.load(f"{prefix}_mask.npy", mmap_mode="r")
    font = np.load(f"{prefix}_font_idx.npy", mmap_mode="r")
    typ = np.load(f"{prefix}_type_idx.npy", mmap_mode="r")
    with open(f"{prefix}_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    fields = {field["name"]: field for field in schema["fields"]}
    poster_ids, canvas = load_canvas_sizes(base_dir, split, X.shape[0], coord_scale)
    return {
        "split": split,
        "X": X,
        "mask": mask,
        "font": font,
        "type": typ,
        "schema": schema,
        "fields": fields,
        "poster_ids": poster_ids,
        "canvas": canvas,
    }


def field_slice(fields, name):
    start, end = fields[name]["offset"]
    return slice(start, end)


def safe_div(a, b, eps=1e-9):
    return a / np.maximum(b, eps)


def one_hot(index, count):
    vec = np.zeros(count, dtype=np.float64)
    index = int(index)
    if 0 <= index < count:
        vec[index] = 1.0
    return vec


def add_size_context_features(add, pos, size, valid, text, slot, canvas, role, types):
    """Context features for size prediction.

    Size is hidden, so target width/height/center are not used. Context is
    described relative to the target's visible left/top anchor.
    """
    others = np.flatnonzero(text)
    others = others[others != int(slot)]
    valid_others = np.flatnonzero(valid)
    valid_others = valid_others[valid_others != int(slot)]
    nontext_others = valid_others[~text[valid_others]]
    target_left_top = pos[int(slot)]
    canvas = np.maximum(canvas, 1e-9)

    add("ctx_other_text_count", len(others))
    add("ctx_other_valid_count", len(valid_others))
    add("ctx_other_nontext_count", len(nontext_others))
    add("ctx_same_role_text_count", int(np.sum(types[others] == int(role))) if len(others) else 0)

    centers = pos[others] + 0.5 * size[others] if len(others) else np.empty((0, 2))
    delta_canvas = (centers - target_left_top) / canvas if len(others) else np.empty((0, 2))
    dist_canvas = np.sqrt(np.sum(delta_canvas * delta_canvas, axis=1)) if len(others) else np.empty(0)
    area_canvas = (
        np.clip(size[others, 0] / canvas[0], 0.0, None)
        * np.clip(size[others, 1] / canvas[1], 0.0, None)
        if len(others)
        else np.empty(0)
    )

    add("ctx_text_above_count", int(np.sum(centers[:, 1] < target_left_top[1])) if len(others) else 0)
    add("ctx_text_below_count", int(np.sum(centers[:, 1] >= target_left_top[1])) if len(others) else 0)
    add("ctx_text_left_count", int(np.sum(centers[:, 0] < target_left_top[0])) if len(others) else 0)
    add("ctx_text_right_count", int(np.sum(centers[:, 0] >= target_left_top[0])) if len(others) else 0)
    add("ctx_aligned_top_count", int(np.sum(np.abs(pos[others, 1] - target_left_top[1]) <= 0.03)) if len(others) else 0)
    add("ctx_aligned_left_count", int(np.sum(np.abs(pos[others, 0] - target_left_top[0]) <= 0.03)) if len(others) else 0)
    add("ctx_near_text_count_010", int(np.sum(dist_canvas <= 0.10)) if len(others) else 0)
    add("ctx_near_text_count_020", int(np.sum(dist_canvas <= 0.20)) if len(others) else 0)

    def add_relative_anchor(prefix, index):
        exists = index is not None
        add(f"{prefix}_exists", int(exists))
        if not exists:
            values = {
                "dx_canvas": 0.0,
                "dy_canvas": 0.0,
                "dist_canvas": 0.0,
                "width": 0.0,
                "height": 0.0,
                "width_canvas": 0.0,
                "height_canvas": 0.0,
                "area_canvas": 0.0,
            }
        else:
            source = int(index)
            center = pos[source] + 0.5 * size[source]
            delta = (center - target_left_top) / canvas
            values = {
                "dx_canvas": delta[0],
                "dy_canvas": delta[1],
                "dist_canvas": float(np.sqrt(np.sum(delta * delta))),
                "width": size[source, 0],
                "height": size[source, 1],
                "width_canvas": size[source, 0] / canvas[0],
                "height_canvas": size[source, 1] / canvas[1],
                "area_canvas": max(size[source, 0], 0.0) * max(size[source, 1], 0.0) / (canvas[0] * canvas[1]),
            }
        for name, value in values.items():
            add(f"{prefix}_{name}", value)

    nearest = int(others[int(np.argmin(dist_canvas))]) if len(others) else None
    largest = int(others[int(np.argmax(area_canvas))]) if len(others) else None
    add_relative_anchor("ctx_nearest_text", nearest)
    add_relative_anchor("ctx_largest_text", largest)


def add_pos_context_features(add, pos, size, valid, text, slot, canvas, role, types):
    """Context features for position prediction.

    Position is hidden, so features cannot use the target's true left/top.
    Anchors are absolute context elements or elements chosen by target-visible
    size/role.
    """
    others = np.flatnonzero(text)
    others = others[others != int(slot)]
    valid_others = np.flatnonzero(valid)
    valid_others = valid_others[valid_others != int(slot)]
    nontext_others = valid_others[~text[valid_others]]
    canvas = np.maximum(canvas, 1e-9)
    target_area = max(float(size[int(slot), 0] * size[int(slot), 1]), 1e-9)

    add("ctx_other_text_count", len(others))
    add("ctx_other_valid_count", len(valid_others))
    add("ctx_other_nontext_count", len(nontext_others))
    add("ctx_same_role_text_count", int(np.sum(types[others] == int(role))) if len(others) else 0)

    if len(others):
        other_area = np.maximum(size[others, 0] * size[others, 1], 1e-9)
        log_area_diff = np.abs(np.log(other_area / target_area))
        add("ctx_larger_text_count", int(np.sum(other_area > target_area)))
        add("ctx_smaller_text_count", int(np.sum(other_area < target_area)))
        add("ctx_similar_size_text_count", int(np.sum(log_area_diff <= math.log(1.5))))
    else:
        other_area = np.empty(0)
        log_area_diff = np.empty(0)
        add("ctx_larger_text_count", 0)
        add("ctx_smaller_text_count", 0)
        add("ctx_similar_size_text_count", 0)

    def add_absolute_anchor(prefix, index, extra_log_area_diff=None):
        exists = index is not None
        add(f"{prefix}_exists", int(exists))
        if not exists:
            values = {
                "left_canvas": 0.0,
                "top_canvas": 0.0,
                "center_x_canvas": 0.0,
                "center_y_canvas": 0.0,
                "width_canvas": 0.0,
                "height_canvas": 0.0,
                "area_canvas": 0.0,
            }
        else:
            source = int(index)
            center = pos[source] + 0.5 * size[source]
            values = {
                "left_canvas": pos[source, 0] / canvas[0],
                "top_canvas": pos[source, 1] / canvas[1],
                "center_x_canvas": center[0] / canvas[0],
                "center_y_canvas": center[1] / canvas[1],
                "width_canvas": size[source, 0] / canvas[0],
                "height_canvas": size[source, 1] / canvas[1],
                "area_canvas": max(size[source, 0], 0.0) * max(size[source, 1], 0.0) / (canvas[0] * canvas[1]),
            }
        for name, value in values.items():
            add(f"{prefix}_{name}", value)
        if prefix == "ctx_similar_size_text" or extra_log_area_diff is not None:
            add(f"{prefix}_log_area_diff", 0.0 if not exists else float(extra_log_area_diff))

    if len(others):
        largest = int(others[int(np.argmax(other_area))])
        similar_local = int(np.argmin(log_area_diff))
        similar = int(others[similar_local])
        topmost = int(others[int(np.argmin(pos[others, 1]))])
        bottommost = int(others[int(np.argmax(pos[others, 1] + size[others, 1]))])
        leftmost = int(others[int(np.argmin(pos[others, 0]))])
        rightmost = int(others[int(np.argmax(pos[others, 0] + size[others, 0]))])
        similar_diff = float(log_area_diff[similar_local])
    else:
        largest = similar = topmost = bottommost = leftmost = rightmost = None
        similar_diff = None

    add_absolute_anchor("ctx_largest_text", largest)
    add_absolute_anchor("ctx_similar_size_text", similar, extra_log_area_diff=similar_diff)
    add_absolute_anchor("ctx_topmost_text", topmost)
    add_absolute_anchor("ctx_bottommost_text", bottommost)
    add_absolute_anchor("ctx_leftmost_text", leftmost)
    add_absolute_anchor("ctx_rightmost_text", rightmost)


def collect_targets(
    data,
    task,
    include_font=False,
    include_context=False,
    include_slot_index=False,
    num_types=None,
    num_fonts=None,
):
    fields = data["fields"]
    pos_sl = field_slice(fields, "pos")
    size_sl = field_slice(fields, "size")
    if num_types is None:
        num_types = int(data["schema"].get("type", {}).get("num_types", int(data["type"].max() + 1)))
    if num_fonts is None:
        num_fonts = int(data["schema"].get("font", {}).get("num_fonts", int(data["font"].max() + 1)))
    max_slots = int(data["X"].shape[1])

    rows = []
    features = []
    targets = []
    feature_names = None

    for poster_idx in range(data["X"].shape[0]):
        valid = np.asarray(data["mask"][poster_idx] == 1)
        text = valid & np.asarray(data["font"][poster_idx] != 0)
        text_slots = np.flatnonzero(text)
        if text_slots.size == 0:
            continue

        pos = np.asarray(data["X"][poster_idx, :, pos_sl], dtype=np.float64)
        size = np.asarray(data["X"][poster_idx, :, size_sl], dtype=np.float64)
        canvas = np.asarray(data["canvas"][poster_idx], dtype=np.float64)
        n_valid = int(valid.sum())
        n_text = int(text_slots.size)
        canvas_area = max(float(canvas[0] * canvas[1]), 1e-9)

        for slot in text_slots:
            slot = int(slot)
            role = int(data["type"][poster_idx, slot])
            font = int(data["font"][poster_idx, slot])
            p = pos[slot]
            s = size[slot]
            wh = np.maximum(s, 1e-9)
            aspect = math.log(float(wh[0] / wh[1]))
            area = float(max(s[0], 0.0) * max(s[1], 0.0))

            base_values = []
            base_names = []

            def add(name, value):
                base_names.append(name)
                base_values.append(float(value))

            add("canvas_w", canvas[0])
            add("canvas_h", canvas[1])
            add("canvas_aspect_log", math.log(float(max(canvas[0], 1e-9) / max(canvas[1], 1e-9))))
            add("n_text_elements", n_text)
            add("n_valid_elements", n_valid)
            if include_slot_index:
                add("slot_index_norm", slot / max(max_slots - 1, 1))
            add("angle", data["X"][poster_idx, slot, fields["angle"]["offset"][0]])
            add("opacity", data["X"][poster_idx, slot, fields["opacity"]["offset"][0]])

            if task == "size":
                # No target width/height, area, rank, or aspect here.
                add("left", p[0])
                add("top", p[1])
                add("left_canvas_norm", safe_div(p[0], canvas[0]))
                add("top_canvas_norm", safe_div(p[1], canvas[1]))
                target = s.copy()
                dim_names = ("width", "height")
            elif task == "pos":
                # No target left/top here.
                add("width", s[0])
                add("height", s[1])
                add("width_canvas_norm", safe_div(s[0], canvas[0]))
                add("height_canvas_norm", safe_div(s[1], canvas[1]))
                add("aspect_log", aspect)
                add("area", area)
                add("area_canvas_norm", area / canvas_area)
                target = p.copy()
                dim_names = ("x", "y")
            else:
                raise ValueError(f"Unknown task: {task}")

            role_features = one_hot(role, num_types)
            role_names = [f"role_{i}" for i in range(num_types)]
            values = base_values + role_features.tolist()
            names = base_names + role_names
            if include_font:
                font_features = one_hot(font, num_fonts)
                values.extend(font_features.tolist())
                names.extend([f"font_{i}" for i in range(num_fonts)])

            if include_context:
                context_values = []
                context_names = []

                def add_context(name, value):
                    context_names.append(name)
                    context_values.append(float(value))

                if task == "size":
                    add_size_context_features(
                        add_context,
                        pos,
                        size,
                        valid,
                        text,
                        slot,
                        canvas,
                        role,
                        np.asarray(data["type"][poster_idx], dtype=np.int64),
                    )
                else:
                    add_pos_context_features(
                        add_context,
                        pos,
                        size,
                        valid,
                        text,
                        slot,
                        canvas,
                        role,
                        np.asarray(data["type"][poster_idx], dtype=np.int64),
                    )
                values.extend(context_values)
                names.extend(context_names)

            if feature_names is None:
                feature_names = names
            features.append(values)
            targets.append(target)
            rows.append(
                {
                    "poster_idx": poster_idx,
                    "poster_id": data["poster_ids"][poster_idx],
                    "slot_idx": slot,
                    "font_idx": font,
                    "role_idx": role,
                    "n_text_elements": n_text,
                    "n_valid_elements": n_valid,
                    "canvas_width": float(canvas[0] * 1000.0),
                    "canvas_height": float(canvas[1] * 1000.0),
                    "dim0_name": dim_names[0],
                    "dim1_name": dim_names[1],
                }
            )

    if not features:
        raise ValueError(f"No text targets found in split {data['split']}")
    return (
        np.asarray(features, dtype=np.float64),
        np.asarray(targets, dtype=np.float64),
        rows,
        feature_names or [],
    )


def fit_ridge(X, y, alpha):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-12] = 1.0
    Xs = (X - mean) / std
    Xb = np.concatenate([np.ones((Xs.shape[0], 1), dtype=np.float64), Xs], axis=1)
    reg = np.eye(Xb.shape[1], dtype=np.float64) * float(alpha)
    reg[0, 0] = 0.0
    lhs = Xb.T @ Xb + reg
    rhs = Xb.T @ y
    try:
        coef = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return {"mean": mean, "std": std, "coef": coef}


def predict_ridge(model, X):
    Xs = (X - model["mean"]) / model["std"]
    Xb = np.concatenate([np.ones((Xs.shape[0], 1), dtype=np.float64), Xs], axis=1)
    return Xb @ model["coef"]


def r2_score(gt, pred, dim):
    y = gt[:, dim]
    p = pred[:, dim]
    ss_res = float(np.sum((p - y) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return float("nan") if ss_tot <= 0 else 1.0 - ss_res / ss_tot


def summarize(task, split, baseline, gt, pred, coord_scale):
    diff = pred - gt
    abs_diff = np.abs(diff)
    dim0 = "width" if task == "size" else "x"
    dim1 = "height" if task == "size" else "y"
    return {
        "task": task,
        "split": split,
        "baseline": baseline,
        "n": int(gt.shape[0]),
        f"mae_{dim0}": float(abs_diff[:, 0].mean()),
        f"mae_{dim1}": float(abs_diff[:, 1].mean()),
        "avg_mae": float(abs_diff.mean()),
        f"rmse_{dim0}": float(np.sqrt(np.mean(diff[:, 0] ** 2))),
        f"rmse_{dim1}": float(np.sqrt(np.mean(diff[:, 1] ** 2))),
        "avg_rmse": float(np.sqrt(np.mean(diff ** 2))),
        f"bias_{dim0}": float(diff[:, 0].mean()),
        f"bias_{dim1}": float(diff[:, 1].mean()),
        f"r2_{dim0}": r2_score(gt, pred, 0),
        f"r2_{dim1}": r2_score(gt, pred, 1),
        f"mae_{dim0}_px": float(abs_diff[:, 0].mean() * coord_scale),
        f"mae_{dim1}_px": float(abs_diff[:, 1].mean() * coord_scale),
        f"bias_{dim0}_px": float(diff[:, 0].mean() * coord_scale),
        f"bias_{dim1}_px": float(diff[:, 1].mean() * coord_scale),
    }


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prediction_rows(base_rows, gt, pred, task, baseline):
    rows = []
    dim0 = "width" if task == "size" else "x"
    dim1 = "height" if task == "size" else "y"
    for meta, g, p in zip(base_rows, gt, pred):
        row = dict(meta)
        row.update(
            {
                "task": task,
                "baseline": baseline,
                f"gt_{dim0}": float(g[0]),
                f"gt_{dim1}": float(g[1]),
                f"pred_{dim0}": float(p[0]),
                f"pred_{dim1}": float(p[1]),
                f"abs_err_{dim0}": float(abs(p[0] - g[0])),
                f"abs_err_{dim1}": float(abs(p[1] - g[1])),
                f"signed_err_{dim0}": float(p[0] - g[0]),
                f"signed_err_{dim1}": float(p[1] - g[1]),
            }
        )
        rows.append(row)
    return rows


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["size", "pos"], required=True)
    parser.add_argument("--base-dir", default="data/crello")
    parser.add_argument("--train-split", default="train_textae_tighttext")
    parser.add_argument("--eval-split", default="test_textae_tighttext")
    parser.add_argument("--coord-scale", type=float, default=1000.0)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--out-dir", default="evaluations/target_linear_baselines_tightbbox")
    parser.add_argument("--prefix", default=None)
    parser.add_argument(
        "--include-slot-index",
        action="store_true",
        help="Include normalized element slot index as a feature. Off by default because slot order is not semantic.",
    )
    parser.add_argument(
        "--context-baselines",
        action="store_true",
        help="Also evaluate target_geometry_context and target_geometry_font_context.",
    )
    parser.add_argument(
        "--no-predictions",
        action="store_true",
        help="Only write metrics, not per-target prediction CSVs.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    train = load_split(args.base_dir, args.train_split, args.coord_scale)
    eval_data = (
        train
        if args.eval_split == args.train_split
        else load_split(args.base_dir, args.eval_split, args.coord_scale)
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix = args.prefix
    if suffix is None:
        suffix = f"{args.task}_{source_split_name(args.eval_split) or args.eval_split}"

    metric_rows = []
    num_types = int(train["schema"].get("type", {}).get("num_types", int(train["type"].max() + 1)))
    num_fonts = int(train["schema"].get("font", {}).get("num_fonts", int(train["font"].max() + 1)))
    baseline_specs = [
        ("target_geometry", False, False),
        ("target_geometry_font", True, False),
    ]
    if args.context_baselines:
        baseline_specs.extend(
            [
                ("target_geometry_context", False, True),
                ("target_geometry_font_context", True, True),
            ]
        )

    for baseline, include_font, include_context in baseline_specs:
        X_train, y_train, _train_rows, feature_names = collect_targets(
            train,
            args.task,
            include_font=include_font,
            include_context=include_context,
            include_slot_index=args.include_slot_index,
            num_types=num_types,
            num_fonts=num_fonts,
        )
        X_eval, y_eval, eval_rows, _ = collect_targets(
            eval_data,
            args.task,
            include_font=include_font,
            include_context=include_context,
            include_slot_index=args.include_slot_index,
            num_types=num_types,
            num_fonts=num_fonts,
        )
        model = fit_ridge(X_train, y_train, alpha=args.ridge_alpha)
        pred = predict_ridge(model, X_eval)
        metrics = summarize(
            args.task,
            args.eval_split,
            baseline,
            y_eval,
            pred,
            coord_scale=args.coord_scale,
        )
        metrics.update(
            {
                "train_split": args.train_split,
                "ridge_alpha": float(args.ridge_alpha),
                "include_slot_index": bool(args.include_slot_index),
                "include_context": bool(include_context),
                "n_features": len(feature_names),
                "feature_set": ",".join(feature_names),
            }
        )
        metric_rows.append(metrics)
        if not args.no_predictions:
            pred_path = out_dir / f"{suffix}_{baseline}_predictions.csv"
            write_csv(pred_path, prediction_rows(eval_rows, y_eval, pred, args.task, baseline))
            print(f"Wrote predictions to {pred_path}")

    metrics_path = out_dir / f"{suffix}_metrics.csv"
    write_csv(metrics_path, metric_rows)
    print(f"Wrote metrics to {metrics_path}")


if __name__ == "__main__":
    main()

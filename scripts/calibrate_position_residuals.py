#!/usr/bin/env python3
"""Calibrate systematic position residuals using a validation prediction CSV.

This is a post-processing experiment. It learns average residuals from a
validation CSV produced by plot_scatter_eval.py and subtracts those residuals
from another prediction CSV. It does not change model weights.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd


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


def band_x(value):
    value = min(max(float(value), 0.0), 0.999999)
    if value < 1 / 3:
        return "left"
    if value < 2 / 3:
        return "middle"
    return "right"


def band_y(value):
    value = min(max(float(value), 0.0), 0.999999)
    if value < 1 / 3:
        return "upper"
    if value < 2 / 3:
        return "middle"
    return "lower"


def add_group_columns(df):
    df = df.copy()
    if not {"midpoint_x", "midpoint_y", "canvas_width", "canvas_height"}.issubset(df.columns):
        raise ValueError("CSV must contain midpoint_x/midpoint_y/canvas_width/canvas_height columns")
    df["center_x_rel"] = (df["midpoint_x"] / df["canvas_width"]).replace([np.inf, -np.inf], np.nan)
    df["center_y_rel"] = (df["midpoint_y"] / df["canvas_height"]).replace([np.inf, -np.inf], np.nan)
    df["x_band"] = df["center_x_rel"].fillna(df["gt_0"]).map(band_x)
    df["y_band"] = df["center_y_rel"].fillna(df["gt_1"]).map(band_y)
    df["text_count_bucket"] = df["n_text_elements"].map(text_count_bucket)
    df["canvas_w_model"] = (df["canvas_width"] / 1000.0).replace(0, np.nan)
    df["canvas_h_model"] = (df["canvas_height"] / 1000.0).replace(0, np.nan)
    return df


def build_key(row, columns):
    return tuple(row[column] for column in columns)


def fit_tables(val_df, group_levels, min_count):
    val_df = val_df.copy()
    val_df["resid_x_rel"] = (val_df["pred_0"] - val_df["gt_0"]) / val_df["canvas_w_model"]
    val_df["resid_y_rel"] = (val_df["pred_1"] - val_df["gt_1"]) / val_df["canvas_h_model"]
    val_df = val_df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["resid_x_rel", "resid_y_rel"]
    )

    tables = []
    rows = []
    for level_index, columns in enumerate(group_levels):
        if columns == []:
            grouped = pd.DataFrame([{
                "n": int(len(val_df)),
                "resid_x_rel": float(val_df["resid_x_rel"].mean()),
                "resid_y_rel": float(val_df["resid_y_rel"].mean()),
                "resid_x_rel_median": float(val_df["resid_x_rel"].median()),
                "resid_y_rel_median": float(val_df["resid_y_rel"].median()),
            }])
        else:
            grouped = (
                val_df.groupby(columns, observed=True)
                .agg(
                    n=("resid_x_rel", "size"),
                    resid_x_rel=("resid_x_rel", "mean"),
                    resid_y_rel=("resid_y_rel", "mean"),
                    resid_x_rel_median=("resid_x_rel", "median"),
                    resid_y_rel_median=("resid_y_rel", "median"),
                )
                .reset_index()
            )
        grouped = grouped[grouped["n"] >= (1 if columns == [] else min_count)].copy()
        table = {}
        for _, row in grouped.iterrows():
            key = () if columns == [] else tuple(row[column] for column in columns)
            table[key] = (float(row["resid_x_rel"]), float(row["resid_y_rel"]), int(row["n"]))
            out_row = {
                "level": level_index,
                "columns": "+".join(columns) if columns else "global",
                "key": "|".join(map(str, key)) if key else "global",
                "n": int(row["n"]),
                "resid_x_rel": float(row["resid_x_rel"]),
                "resid_y_rel": float(row["resid_y_rel"]),
                "resid_x_rel_median": float(row["resid_x_rel_median"]),
                "resid_y_rel_median": float(row["resid_y_rel_median"]),
            }
            rows.append(out_row)
        tables.append((columns, table))
    return tables, pd.DataFrame(rows)


def apply_calibration(eval_df, tables):
    eval_df = eval_df.copy()
    applied_levels = []
    applied_counts = []
    correction_x = []
    correction_y = []

    for _, row in eval_df.iterrows():
        found = None
        for level_index, (columns, table) in enumerate(tables):
            key = () if columns == [] else build_key(row, columns)
            if key in table:
                rx, ry, n = table[key]
                found = (level_index, rx, ry, n)
                break
        if found is None:
            # This should not happen if a global table exists.
            found = (len(tables), 0.0, 0.0, 0)
        level_index, rx, ry, n = found
        applied_levels.append(level_index)
        applied_counts.append(n)
        correction_x.append(rx * row["canvas_w_model"])
        correction_y.append(ry * row["canvas_h_model"])

    eval_df["calib_correction_x"] = correction_x
    eval_df["calib_correction_y"] = correction_y
    eval_df["calib_level"] = applied_levels
    eval_df["calib_group_n"] = applied_counts
    eval_df["pred_0_raw"] = eval_df["pred_0"]
    eval_df["pred_1_raw"] = eval_df["pred_1"]
    eval_df["pred_0"] = eval_df["pred_0"] - eval_df["calib_correction_x"]
    eval_df["pred_1"] = eval_df["pred_1"] - eval_df["calib_correction_y"]
    eval_df["abs_err_0"] = (eval_df["pred_0"] - eval_df["gt_0"]).abs()
    eval_df["abs_err_1"] = (eval_df["pred_1"] - eval_df["gt_1"]).abs()
    return eval_df


def region_tuple(x, y):
    return band_x(x), band_y(y)


def metrics(df):
    dx = (df["pred_0"] - df["gt_0"]).to_numpy(float)
    dy = (df["pred_1"] - df["gt_1"]).to_numpy(float)
    ex = np.abs(dx)
    ey = np.abs(dy)
    dist = np.sqrt(dx * dx + dy * dy)
    cw = df["canvas_width"].to_numpy(float)
    ch = df["canvas_height"].to_numpy(float)
    dist_px = np.sqrt((dx * cw) ** 2 + (dy * ch) ** 2)
    gt_region = [region_tuple(x, y) for x, y in zip(df["center_x_rel"], df["center_y_rel"])]
    pred_center_x_rel = ((df["pred_0"] + (df["midpoint_x"] / 1000.0 - df["gt_0"])) * 1000.0) / df["canvas_width"]
    pred_center_y_rel = ((df["pred_1"] + (df["midpoint_y"] / 1000.0 - df["gt_1"])) * 1000.0) / df["canvas_height"]
    pred_region = [region_tuple(x, y) for x, y in zip(pred_center_x_rel, pred_center_y_rel)]
    return {
        "n": int(len(df)),
        "mae_x": float(ex.mean()),
        "mae_y": float(ey.mean()),
        "rmse_x": float(np.sqrt(np.mean(dx * dx))),
        "rmse_y": float(np.sqrt(np.mean(dy * dy))),
        "median_abs_x": float(np.median(ex)),
        "median_abs_y": float(np.median(ey)),
        "p90_abs_x": float(np.quantile(ex, 0.9)),
        "p90_abs_y": float(np.quantile(ey, 0.9)),
        "center_dist_mean": float(dist.mean()),
        "center_dist_median": float(np.median(dist)),
        "center_dist_p90": float(np.quantile(dist, 0.9)),
        "center_dist_px_mean": float(dist_px.mean()),
        "center_dist_px_median": float(np.median(dist_px)),
        "bias_x": float(dx.mean()),
        "bias_y": float(dy.mean()),
        "right_rate": float(np.mean(dx > 0)),
        "down_rate": float(np.mean(dy > 0)),
        "lower_right_rate": float(np.mean((dx > 0) & (dy > 0))),
        "region_acc": float(np.mean([a == b for a, b in zip(gt_region, pred_region)])),
        "x_band_acc": float(np.mean([a[0] == b[0] for a, b in zip(gt_region, pred_region)])),
        "y_band_acc": float(np.mean([a[1] == b[1] for a, b in zip(gt_region, pred_region)])),
    }


def parse_group_levels(value):
    levels = []
    for raw_level in value.split(";"):
        raw_level = raw_level.strip()
        if not raw_level:
            continue
        if raw_level == "global":
            levels.append([])
        else:
            levels.append([part.strip() for part in raw_level.split(",") if part.strip()])
    if not levels or levels[-1] != []:
        levels.append([])
    return levels


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--eval-csv", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-metrics", required=True)
    parser.add_argument("--out-calibration-table", default=None)
    parser.add_argument("--min-count", type=int, default=30)
    parser.add_argument(
        "--group-levels",
        default=(
            "text_count_bucket,x_band,y_band;"
            "x_band,y_band;"
            "text_count_bucket;"
            "global"
        ),
        help="Fallback group levels separated by semicolons; columns separated by commas",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    val_df = add_group_columns(pd.read_csv(args.val_csv))
    eval_raw = add_group_columns(pd.read_csv(args.eval_csv))
    group_levels = parse_group_levels(args.group_levels)
    tables, table_df = fit_tables(val_df, group_levels, args.min_count)
    calibrated = apply_calibration(eval_raw, tables)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    calibrated.to_csv(out_csv, index=False)

    before = metrics(eval_raw)
    before["version"] = "raw"
    after = metrics(calibrated)
    after["version"] = "calibrated"
    metric_df = pd.DataFrame([before, after])
    metric_df.to_csv(args.out_metrics, index=False)

    if args.out_calibration_table:
        table_df.to_csv(args.out_calibration_table, index=False)

    print(f"Wrote calibrated CSV to {out_csv}")
    print(f"Wrote metrics to {args.out_metrics}")
    if args.out_calibration_table:
        print(f"Wrote calibration table to {args.out_calibration_table}")
    print(metric_df.to_string(index=False))


if __name__ == "__main__":
    main()

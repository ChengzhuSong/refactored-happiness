#!/usr/bin/env python3
"""Tighten text element boxes using the visible alpha mask of rendered text.

The Crello element tables store a layout box (left/top/width/height) and a
rendered element image. Some text images contain large transparent margins, so
the layout box can describe the editable text container rather than the visible
glyph region. This script creates a corrected table where text rows use the
tight bounding box of non-transparent pixels, and optionally writes cropped text
images that match the corrected box.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except Exception:  # pragma: no cover - handled at runtime
    pa = None
    pq = None


GEOMETRY_COLUMNS = ("left", "top", "width", "height")
STALE_TEXT_RENDER_COLUMNS = (
    "text_render_embedding",
    "text_render_embedding_idx",
    "text_render_embedding_idxs",
)
STALE_TEXT_IMAGE_COLUMNS = (
    "image_embedding",
    "image_embedding_idx",
    "image_embedding_idxs",
)


@dataclass
class SplitStats:
    split: str
    rows: int = 0
    text_rows: int = 0
    updated_rows: int = 0
    unchanged_rows: int = 0
    missing_image_rows: int = 0
    empty_alpha_rows: int = 0
    invalid_geometry_rows: int = 0
    skipped_rotated_rows: int = 0
    crop_written_rows: int = 0
    width_ratio_sum: float = 0.0
    height_ratio_sum: float = 0.0
    area_ratio_sum: float = 0.0
    dx_sum: float = 0.0
    dy_sum: float = 0.0

    def summary(self) -> dict:
        data = asdict(self)
        denom = max(self.updated_rows, 1)
        data.update(
            {
                "mean_width_ratio_updated": self.width_ratio_sum / denom,
                "mean_height_ratio_updated": self.height_ratio_sum / denom,
                "mean_area_ratio_updated": self.area_ratio_sum / denom,
                "mean_left_shift_updated": self.dx_sum / denom,
                "mean_top_shift_updated": self.dy_sum / denom,
            }
        )
        return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create corrected Crello element tables by replacing text element "
            "boxes with alpha-tight visible-text boxes."
        )
    )
    parser.add_argument("--base-dir", type=Path, default=Path("data/crello"))
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument(
        "--source-suffix",
        default=None,
        help=(
            "Read crello_<split>_elements_per_image_<suffix>.parquet/csv. "
            "If omitted, read the canonical crello_<split>_elements_per_image parquet/csv."
        ),
    )
    parser.add_argument(
        "--output-suffix",
        default="tighttext",
        help="Write crello_<split>_elements_per_image_<suffix>.<format>",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=["parquet", "csv"],
        default=["parquet"],
        help="Output table formats.",
    )
    parser.add_argument(
        "--image-out-dir",
        default=None,
        help=(
            "Relative or absolute directory for cropped text images. Default: "
            "<base-dir>/elements_<output-suffix>."
        ),
    )
    parser.add_argument("--alpha-threshold", type=int, default=5)
    parser.add_argument("--padding-px", type=int, default=2)
    parser.add_argument(
        "--text-detector",
        choices=["font", "type", "font-or-type"],
        default="font",
        help="How to decide whether an element row is text.",
    )
    parser.add_argument(
        "--text-type-value",
        type=int,
        default=1,
        help="Type code used when --text-detector includes type.",
    )
    parser.add_argument(
        "--skip-rotated-deg",
        type=float,
        default=None,
        help=(
            "If set, leave text rows with absolute rotation greater than this "
            "many degrees unchanged. By default rotated text is adjusted in the "
            "same local x/y coordinate system as non-rotated text."
        ),
    )
    parser.add_argument("--parquet-batch-size", type=int, default=8192)
    parser.add_argument("--csv-chunksize", type=int, default=50000)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N rows per split; useful for smoke tests.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-crop-images",
        action="store_true",
        help="Only update bbox columns; keep original image paths.",
    )
    parser.add_argument(
        "--keep-stale-text-render",
        action="store_true",
        help="Keep existing text_render embedding columns. Default drops them because crops changed.",
    )
    parser.add_argument(
        "--keep-text-image-embedding",
        action="store_true",
        help=(
            "Keep existing CLIP image embedding fields for text rows. Default "
            "clears them because cropped text image paths changed."
        ),
    )
    parser.add_argument(
        "--no-audit-columns",
        action="store_true",
        help="Do not add original bbox / alpha crop audit columns.",
    )
    return parser.parse_args()


def source_path(base_dir: Path, split: str, suffix: str | None) -> Path:
    stem = f"crello_{split}_elements_per_image"
    if suffix:
        stem = f"{stem}_{suffix}"
    candidates = [base_dir / f"{stem}.parquet", base_dir / f"{stem}.csv"]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "No source table found; tried: " + ", ".join(str(path) for path in candidates)
    )


def output_paths(base_dir: Path, split: str, suffix: str, formats: Iterable[str]) -> dict[str, Path]:
    stem = f"crello_{split}_elements_per_image_{suffix}"
    return {fmt: base_dir / f"{stem}.{fmt}" for fmt in formats}


def resolve_image_path(base_dir: Path, value) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    return base_dir / path


def relative_to_base(path: Path, base_dir: Path) -> str:
    try:
        return str(path.relative_to(base_dir))
    except ValueError:
        return str(path)


def is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or str(value) == ""


def text_mask_for_chunk(df: pd.DataFrame, detector: str, text_type_value: int) -> pd.Series:
    masks = []
    if detector in {"font", "font-or-type"}:
        if "font" not in df.columns:
            masks.append(pd.Series(False, index=df.index))
        else:
            masks.append(pd.to_numeric(df["font"], errors="coerce").fillna(0) != 0)
    if detector in {"type", "font-or-type"}:
        if "type" not in df.columns:
            masks.append(pd.Series(False, index=df.index))
        else:
            masks.append(pd.to_numeric(df["type"], errors="coerce").fillna(-1).astype(int) == text_type_value)
    if not masks:
        return pd.Series(False, index=df.index)
    out = masks[0].copy()
    for mask in masks[1:]:
        out = out | mask
    return out


def rotation_delta_degrees(value) -> float:
    try:
        angle = float(value) % 360.0
    except (TypeError, ValueError):
        return 0.0
    return min(abs(angle), abs(angle - 360.0))


def alpha_bbox(path: Path, threshold: int, padding: int) -> tuple[tuple[int, int, int, int] | None, tuple[int, int]]:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        width, height = image.size
        alpha = np.asarray(image.getchannel("A"))
        ys, xs = np.where(alpha > threshold)
        if xs.size == 0:
            return None, (width, height)
        x0 = max(int(xs.min()) - padding, 0)
        y0 = max(int(ys.min()) - padding, 0)
        x1 = min(int(xs.max()) + 1 + padding, width)
        y1 = min(int(ys.max()) + 1 + padding, height)
        return (x0, y0, x1, y1), (width, height)


def crop_image(source_path: Path, dest_path: Path, box: tuple[int, int, int, int], overwrite: bool) -> None:
    if dest_path.exists() and not overwrite:
        return
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        image.crop(box).save(dest_path)


def add_audit_columns(df: pd.DataFrame) -> None:
    for col in GEOMETRY_COLUMNS:
        if col in df.columns:
            df[f"original_{col}"] = df[col]
    defaults = {
        "tight_bbox_applied": False,
        "tight_bbox_alpha_x0": -1,
        "tight_bbox_alpha_y0": -1,
        "tight_bbox_alpha_x1": -1,
        "tight_bbox_alpha_y1": -1,
        "tight_bbox_source_image_width": -1,
        "tight_bbox_source_image_height": -1,
        "tight_bbox_width_ratio": np.nan,
        "tight_bbox_height_ratio": np.nan,
        "tight_bbox_area_ratio": np.nan,
        "tight_bbox_note": "",
    }
    for col, value in defaults.items():
        df[col] = value


def clear_stale_text_fields(
    df: pd.DataFrame,
    row_index,
    clear_image_embedding: bool,
    drop_text_render: bool,
    empty_image_embedding_idxs,
) -> None:
    if clear_image_embedding:
        if "image_embedding" in df.columns:
            df.loc[row_index, "image_embedding"] = None
        if "image_embedding_idx" in df.columns:
            df.loc[row_index, "image_embedding_idx"] = -1
        if "image_embedding_idxs" in df.columns:
            df.at[row_index, "image_embedding_idxs"] = empty_image_embedding_idxs
    if drop_text_render:
        # The column is dropped chunk-wide before writing; this branch only
        # covers unusual alternate names that may appear in experiments.
        for col in df.columns:
            if col.startswith("text_render") and col not in STALE_TEXT_RENDER_COLUMNS:
                df.loc[row_index, col] = None


def process_chunk(
    df: pd.DataFrame,
    split: str,
    args: argparse.Namespace,
    base_dir: Path,
    image_out_dir: Path,
    stats: SplitStats,
) -> pd.DataFrame:
    df = df.copy()
    if not args.no_audit_columns:
        add_audit_columns(df)
    if not args.keep_stale_text_render:
        df = df.drop(columns=[col for col in STALE_TEXT_RENDER_COLUMNS if col in df.columns])
    empty_image_embedding_idxs = "[]"
    if "image_embedding_idxs" in df.columns:
        sample = next(
            (
                value
                for value in df["image_embedding_idxs"].tolist()
                if value is not None and not (isinstance(value, float) and math.isnan(value))
            ),
            None,
        )
        empty_image_embedding_idxs = [] if isinstance(sample, (list, tuple, np.ndarray)) else "[]"

    required = set(GEOMETRY_COLUMNS + ("image",))
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Source table is missing required columns: {missing}")

    text_mask = text_mask_for_chunk(df, args.text_detector, args.text_type_value)
    stats.rows += int(len(df))
    stats.text_rows += int(text_mask.sum())

    for idx in df.index[text_mask]:
        row = df.loc[idx]
        if args.skip_rotated_deg is not None and "angle" in df.columns:
            if rotation_delta_degrees(row.get("angle")) > float(args.skip_rotated_deg):
                stats.skipped_rotated_rows += 1
                stats.unchanged_rows += 1
                if not args.no_audit_columns:
                    df.at[idx, "tight_bbox_note"] = "skipped_rotated"
                continue

        image_value = row.get("image")
        if is_missing(image_value):
            stats.missing_image_rows += 1
            stats.unchanged_rows += 1
            if not args.no_audit_columns:
                df.at[idx, "tight_bbox_note"] = "missing_image_path"
            continue
        image_path = resolve_image_path(base_dir, image_value)
        if not image_path.exists():
            stats.missing_image_rows += 1
            stats.unchanged_rows += 1
            if not args.no_audit_columns:
                df.at[idx, "tight_bbox_note"] = "missing_image_file"
            continue

        try:
            old_left = float(row["left"])
            old_top = float(row["top"])
            old_width = float(row["width"])
            old_height = float(row["height"])
        except (TypeError, ValueError):
            stats.invalid_geometry_rows += 1
            stats.unchanged_rows += 1
            if not args.no_audit_columns:
                df.at[idx, "tight_bbox_note"] = "invalid_geometry"
            continue
        if old_width <= 0 or old_height <= 0:
            stats.invalid_geometry_rows += 1
            stats.unchanged_rows += 1
            if not args.no_audit_columns:
                df.at[idx, "tight_bbox_note"] = "nonpositive_geometry"
            continue

        try:
            box, image_size = alpha_bbox(image_path, args.alpha_threshold, args.padding_px)
        except Exception as exc:
            stats.missing_image_rows += 1
            stats.unchanged_rows += 1
            if not args.no_audit_columns:
                df.at[idx, "tight_bbox_note"] = f"image_error:{type(exc).__name__}"
            continue

        image_width, image_height = image_size
        if box is None:
            stats.empty_alpha_rows += 1
            stats.unchanged_rows += 1
            if not args.no_audit_columns:
                df.at[idx, "tight_bbox_note"] = "empty_alpha"
                df.at[idx, "tight_bbox_source_image_width"] = image_width
                df.at[idx, "tight_bbox_source_image_height"] = image_height
            continue
        if image_width <= 0 or image_height <= 0:
            stats.invalid_geometry_rows += 1
            stats.unchanged_rows += 1
            continue

        x0, y0, x1, y1 = box
        new_width = old_width * (x1 - x0) / image_width
        new_height = old_height * (y1 - y0) / image_height
        new_left = old_left + old_width * x0 / image_width
        new_top = old_top + old_height * y0 / image_height

        width_ratio = new_width / old_width
        height_ratio = new_height / old_height
        area_ratio = width_ratio * height_ratio
        changed = (
            abs(new_left - old_left) > 1e-9
            or abs(new_top - old_top) > 1e-9
            or abs(new_width - old_width) > 1e-9
            or abs(new_height - old_height) > 1e-9
        )
        if not changed:
            stats.unchanged_rows += 1
            if not args.no_audit_columns:
                df.at[idx, "tight_bbox_note"] = "already_tight"
            continue

        df.at[idx, "left"] = new_left
        df.at[idx, "top"] = new_top
        df.at[idx, "width"] = new_width
        df.at[idx, "height"] = new_height
        clear_stale_text_fields(
            df,
            idx,
            clear_image_embedding=not args.keep_text_image_embedding,
            drop_text_render=not args.keep_stale_text_render,
            empty_image_embedding_idxs=empty_image_embedding_idxs,
        )

        if not args.no_crop_images:
            dest = image_out_dir / Path(str(image_value)).name
            crop_image(image_path, dest, box, args.overwrite)
            df.at[idx, "image"] = relative_to_base(dest, base_dir)
            stats.crop_written_rows += 1

        if not args.no_audit_columns:
            df.at[idx, "tight_bbox_applied"] = True
            df.at[idx, "tight_bbox_alpha_x0"] = x0
            df.at[idx, "tight_bbox_alpha_y0"] = y0
            df.at[idx, "tight_bbox_alpha_x1"] = x1
            df.at[idx, "tight_bbox_alpha_y1"] = y1
            df.at[idx, "tight_bbox_source_image_width"] = image_width
            df.at[idx, "tight_bbox_source_image_height"] = image_height
            df.at[idx, "tight_bbox_width_ratio"] = width_ratio
            df.at[idx, "tight_bbox_height_ratio"] = height_ratio
            df.at[idx, "tight_bbox_area_ratio"] = area_ratio
            df.at[idx, "tight_bbox_note"] = "updated"

        stats.updated_rows += 1
        stats.width_ratio_sum += width_ratio
        stats.height_ratio_sum += height_ratio
        stats.area_ratio_sum += area_ratio
        stats.dx_sum += new_left - old_left
        stats.dy_sum += new_top - old_top

    return df


def table_batches(path: Path, args: argparse.Namespace):
    if path.suffix == ".parquet":
        if pq is None:
            raise RuntimeError("pyarrow is required to stream parquet files")
        parquet = pq.ParquetFile(path)
        seen = 0
        for batch in parquet.iter_batches(batch_size=args.parquet_batch_size):
            df = batch.to_pandas()
            if args.limit is not None:
                remaining = args.limit - seen
                if remaining <= 0:
                    break
                df = df.iloc[:remaining].copy()
            seen += len(df)
            if len(df):
                yield df
            if args.limit is not None and seen >= args.limit:
                break
    elif path.suffix == ".csv":
        seen = 0
        for df in pd.read_csv(path, chunksize=args.csv_chunksize):
            if args.limit is not None:
                remaining = args.limit - seen
                if remaining <= 0:
                    break
                df = df.iloc[:remaining].copy()
            seen += len(df)
            if len(df):
                yield df
            if args.limit is not None and seen >= args.limit:
                break
    else:
        raise ValueError(f"Unsupported source table type: {path}")


def write_split(split: str, args: argparse.Namespace) -> SplitStats:
    base_dir = args.base_dir.resolve()
    src = source_path(base_dir, split, args.source_suffix)
    outs = output_paths(base_dir, split, args.output_suffix, args.formats)
    image_out_dir = (
        Path(args.image_out_dir)
        if args.image_out_dir is not None
        else base_dir / f"elements_{args.output_suffix}"
    )
    if not image_out_dir.is_absolute():
        image_out_dir = base_dir / image_out_dir

    for path in outs.values():
        if path.exists():
            if not args.overwrite:
                raise FileExistsError(f"Output exists: {path}. Use --overwrite.")
            path.unlink()

    stats = SplitStats(split=split)
    parquet_writer = None
    csv_header = True
    print(f"{split}: reading {src}")
    print(f"{split}: cropped text images -> {image_out_dir}")
    try:
        for batch_idx, chunk in enumerate(table_batches(src, args), start=1):
            processed = process_chunk(chunk, split, args, base_dir, image_out_dir, stats)
            if "csv" in outs:
                processed.to_csv(
                    outs["csv"],
                    mode="w" if csv_header else "a",
                    index=False,
                    header=csv_header,
                )
                csv_header = False
            if "parquet" in outs:
                if pa is None:
                    raise RuntimeError("pyarrow is required to write parquet output")
                table = pa.Table.from_pandas(processed, preserve_index=False)
                if parquet_writer is None:
                    parquet_writer = pq.ParquetWriter(outs["parquet"], table.schema)
                else:
                    table = table.cast(parquet_writer.schema)
                parquet_writer.write_table(table)
            print(
                f"  {split}: batch {batch_idx} rows={stats.rows} text={stats.text_rows} "
                f"updated={stats.updated_rows} missing={stats.missing_image_rows} "
                f"empty_alpha={stats.empty_alpha_rows}",
                flush=True,
            )
    finally:
        if parquet_writer is not None:
            parquet_writer.close()

    summary_path = base_dir / f"crello_{split}_elements_per_image_{args.output_suffix}_tight_bbox_summary.json"
    summary_path.write_text(json.dumps(stats.summary(), indent=2) + "\n", encoding="utf-8")
    print(f"{split}: wrote summary {summary_path}")
    for fmt, path in outs.items():
        print(f"{split}: wrote {fmt} {path}")
    return stats


def main() -> None:
    args = parse_args()
    if args.alpha_threshold < 0 or args.alpha_threshold > 255:
        raise ValueError("--alpha-threshold must be in [0, 255]")
    if args.padding_px < 0:
        raise ValueError("--padding-px must be non-negative")
    if args.parquet_batch_size <= 0 or args.csv_chunksize <= 0:
        raise ValueError("batch sizes must be positive")
    if not args.base_dir.exists():
        raise FileNotFoundError(args.base_dir)

    all_stats = []
    for split in args.splits:
        all_stats.append(write_split(split, args).summary())

    combined_path = args.base_dir / f"tight_text_bbox_{args.output_suffix}_summary.json"
    combined_path.write_text(json.dumps(all_stats, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote combined summary {combined_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create poster-id aliases for Crello preview images.

The raw preview files are named like images/test_preview_165.png, while model
evaluation uses poster_input row indices and poster_id. This script preserves
the original files and creates a second directory of symlinks or copies named
with both the preview stem and poster_id.
"""

import argparse
import csv
import os
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default="data/crello")
    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="test",
        help="Crello split whose elements_per_image CSV should be used",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory. Defaults to <base-dir>/images_by_poster_id/<split>",
    )
    parser.add_argument(
        "--mode",
        choices=["symlink", "copy", "hardlink"],
        default="symlink",
        help="How to create poster-id image aliases",
    )
    parser.add_argument(
        "--name",
        choices=["preview-poster", "poster"],
        default="preview-poster",
        help="Filename style: preview-poster keeps the original preview stem before poster_id",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing alias files in the output directory",
    )
    return parser.parse_args()


def safe_part(value):
    value = "" if value is None else str(value)
    keep = []
    for ch in value:
        if ch.isalnum() or ch in ("-", "_"):
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip("_") or "unknown"


def collect_preview_rows(csv_path):
    by_poster = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"poster_id", "preview"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")
        for row in reader:
            poster_id = row.get("poster_id") or ""
            preview = row.get("preview") or ""
            if not poster_id or not preview:
                continue
            by_poster.setdefault(poster_id, preview)
    return by_poster


def alias_name(poster_id, preview_path, style):
    preview = Path(preview_path)
    suffix = preview.suffix or ".png"
    poster_part = safe_part(poster_id)
    if style == "poster":
        return f"{poster_part}{suffix}"
    return f"{safe_part(preview.stem)}_{poster_part}{suffix}"


def make_alias(src, dst, mode, overwrite=False):
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return "exists"
        dst.unlink()
    if mode == "symlink":
        rel_src = os.path.relpath(src, start=dst.parent)
        os.symlink(rel_src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return "created"


def main():
    args = parse_args()
    base_dir = Path(args.base_dir)
    csv_path = base_dir / f"crello_{args.split}_elements_per_image.csv"
    out_dir = Path(args.out_dir) if args.out_dir else base_dir / "images_by_poster_id" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    preview_by_poster = collect_preview_rows(csv_path)
    created = 0
    existed = 0
    missing = 0
    examples = []

    for poster_id, preview in preview_by_poster.items():
        src = base_dir / preview
        if not src.exists():
            missing += 1
            continue
        dst = out_dir / alias_name(poster_id, preview, args.name)
        status = make_alias(src, dst, args.mode, overwrite=args.overwrite)
        if status == "created":
            created += 1
            if len(examples) < 5:
                examples.append(dst)
        else:
            existed += 1

    print(f"Split: {args.split}")
    print(f"Source CSV: {csv_path}")
    print(f"Output directory: {out_dir}")
    print(f"Mode: {args.mode}")
    print(f"Created: {created}")
    print(f"Already existed: {existed}")
    print(f"Missing source previews: {missing}")
    if examples:
        print("Examples:")
        for path in examples:
            print(f"  {path}")


if __name__ == "__main__":
    main()

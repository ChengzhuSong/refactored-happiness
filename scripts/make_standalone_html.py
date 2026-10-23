#!/usr/bin/env python3
"""Make an HTML viewer self-contained by embedding its local images.

Finds image paths in `"img": "..."` JSON values and `src="..."` attributes,
downscales each image and inlines it as a JPEG data URI, so the page can be
copied to another computer and opened offline. Small element thumbnails under
`"thumb": "..."` are flattened onto grey instead, so white text stays visible.
Element layers under `"layer": "..."` keep their transparency (WebP).
"""
import argparse
import base64
import io
import re
from pathlib import Path

from PIL import Image


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("html", nargs="+")
    p.add_argument("--max-side", type=int, default=720)
    p.add_argument("--quality", type=int, default=80)
    p.add_argument("--suffix", default="_standalone")
    p.add_argument("--thumb-max-side", type=int, default=160)
    p.add_argument("--thumb-bg", type=int, default=200, help="Grey level behind thumbnails")
    p.add_argument("--layer-max-side", type=int, default=400)
    return p.parse_args()


def data_uri(path, max_side, quality, bg=255):
    with Image.open(path) as im:
        im = im.convert("RGBA")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        flat = Image.new("RGB", im.size, (bg, bg, bg))
        flat.paste(im, mask=im.split()[3])
        buf = io.BytesIO()
        flat.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def layer_uri(path, max_side, quality):
    with Image.open(path) as im:
        im = im.convert("RGBA")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="WEBP", quality=quality, method=4)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    args = parse_args()
    pattern = re.compile(r'("img":\s*"|"thumb":\s*"|"layer":\s*"|src=")([^"]+\.(?:png|jpe?g|webp))(")', re.IGNORECASE)
    for html_path in map(Path, args.html):
        text = html_path.read_text(encoding="utf-8")
        cache, missing = {}, set()

        def replace(m):
            rel = m.group(2)
            kind = "thumb" if m.group(1).startswith('"thumb"') else "layer" if m.group(1).startswith('"layer"') else "img"
            key = (rel, kind)
            target = (html_path.parent / rel).resolve()
            if key not in cache:
                if target.exists():
                    cache[key] = (data_uri(target, args.thumb_max_side, args.quality, args.thumb_bg) if kind == "thumb"
                                  else layer_uri(target, args.layer_max_side, args.quality) if kind == "layer"
                                  else data_uri(target, args.max_side, args.quality))
                else:
                    missing.add(rel)
                    return m.group(0)
            return m.group(1) + cache[key] + m.group(3)

        out_text = pattern.sub(replace, text)
        out = html_path.with_name(html_path.stem + args.suffix + html_path.suffix)
        out.write_text(out_text, encoding="utf-8")
        size_mb = out.stat().st_size / 1e6
        print(f"{out}: {len(cache)} images embedded, {len(missing)} missing, {size_mb:.1f} MB")


if __name__ == "__main__":
    main()

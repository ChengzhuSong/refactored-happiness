#!/usr/bin/env python3
"""Spatial image features for the position model (2026-11-16): 8x8 patch tokens of each poster's BASE LAYERS.

Base layers = non-text elements covering >= 30% of the canvas (the background, large photos, large panels), drawn in
layer order on a plain white canvas that is stretched to 224x224, so a patch cell is always a fixed fraction of the
canvas (cell (r, c) = rows r/8..(r+1)/8, columns c/8..(c+1)/8 of the canvas). Texts and small elements are never drawn
(texts are what is predicted; small elements stay ordinary element tokens).
Encoder: DINOv2-small (facebook/dinov2-small, frozen) -> 16x16 patch features (384-d) -> 2x2 average -> 8x8; plus one
saliency value per cell (OpenCV spectral residual on the render, cell mean / image mean) -> 385 numbers per cell.
Outputs (rows aligned with poster_input_<split>_<suffix>):
  data/crello/base_layers_<split>_224.npy          uint8 renders (N, 224, 224, 3)
  data/crello/patches_<split>_baselayers_dinov2s.npy   float16 (N, 64, 385)
  data/crello/patches_<split>_baselayers_dinov2s.json  metadata
Usage: python scripts/build_base_layer_patches.py [validation test train] [--workers 10]
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_attribute_influence_maskedattr import load_canvas_sizes, load_poster_ids  # noqa: E402
from scripts.analyze_element_group_influence import element_groups  # noqa: E402

BASE = ROOT / "data/crello"
SUFFIX = "textae_tighttext"
OUT_NAME = "baselayers_dinov2s"
SIDE, GRID, MIN_COVERAGE = 224, 8, 0.3
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="*", default=["validation", "test", "train"])
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--batch", type=int, default=64)
    return p.parse_args()


def key(pid):
    s = str(pid)
    return s.split("'")[1] if "'" in s else s


def render(job):
    """job = (canvas_px (W, H), [(image, left, top, width, height, angle, opacity), ...] in layer order)"""
    (W, H), layers = job
    sx, sy = SIDE / max(W, 1), SIDE / max(H, 1)
    img = Image.new("RGBA", (SIDE, SIDE), (255, 255, 255, 255))
    for path, left, top, width, height, angle, opacity in layers:
        try:
            el = Image.open(BASE / path).convert("RGBA")
        except (FileNotFoundError, OSError):
            continue
        bw, bh = max(1, round(width * sx)), max(1, round(height * sy))
        el = el.resize((bw, bh), Image.Resampling.BILINEAR)
        if angle:
            el = el.rotate(-angle, expand=True)
        if opacity is not None and opacity < 1:
            el.putalpha(el.getchannel("A").point(lambda v: int(v * opacity)))
        img.paste(el, (round(left * sx + (bw - el.width) / 2), round(top * sy + (bh - el.height) / 2)), el)
    arr = np.asarray(img.convert("RGB"))
    return arr, saliency_grid(arr)


def saliency_grid(img):
    sal = cv2.saliency.StaticSaliencySpectralResidual_create()
    ok, m = sal.computeSaliency(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not ok or m.mean() <= 1e-9:
        return np.ones(GRID * GRID, np.float32)
    cells = m.reshape(GRID, SIDE // GRID, GRID, SIDE // GRID).mean((1, 3))
    return (cells / m.mean()).reshape(-1).astype(np.float32)


def main():
    args = parse_args()
    from transformers import AutoModel
    torch.set_num_threads(12)
    model = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    for split in args.splits:
        t0 = time.time()
        prefix = BASE / f"poster_input_{split}_{SUFFIX}"
        x_all = np.load(f"{prefix}_X.npy", mmap_mode="r")
        mask_all = np.asarray(np.load(f"{prefix}_mask.npy"))
        font_all = np.asarray(np.load(f"{prefix}_font_idx.npy"))
        type_all = np.asarray(np.load(f"{prefix}_type_idx.npy"))
        fields = {f["name"]: f for f in json.load(open(f"{prefix}_schema.json"))["fields"]}
        canvas = load_canvas_sizes(str(BASE), f"{split}_{SUFFIX}", x_all.shape[0], coord_scale=1000.0)
        _, coverage = element_groups(x_all, mask_all, font_all, type_all, canvas, fields)
        base = (mask_all == 1) & (font_all == 0) & (coverage >= MIN_COVERAGE)
        ids = [key(p) for p in load_poster_ids(f"{prefix}_index.csv")]
        el = pd.read_parquet(BASE / f"crello_{split}_elements_per_image_{SUFFIX}.parquet",
                             columns=["poster_id", "element_index", "left", "top", "width", "height", "angle",
                                      "opacity", "image"])
        rows_by = {pid: g.sort_values("element_index") for pid, g in el.groupby("poster_id")}
        jobs, n_layers = [], np.zeros(len(ids), np.int16)
        for i, pid in enumerate(ids):
            g = rows_by.get(pid)
            slots = [s for s in np.flatnonzero(base[i]) if g is not None and s < len(g)]
            n_layers[i] = len(slots)
            layers = [tuple(g.iloc[s][["image", "left", "top", "width", "height", "angle", "opacity"]]) for s in slots]
            jobs.append(((float(canvas[i, 0] * 1000), float(canvas[i, 1] * 1000)), layers))
        with Pool(args.workers) as pool:
            out = pool.map(render, jobs, chunksize=32)
        renders = np.stack([o[0] for o in out])
        sal = np.stack([o[1] for o in out])
        del out
        np.save(BASE / f"base_layers_{split}_224.npy", renders)
        print(f"{split}: {len(ids)} posters rendered in {time.time() - t0:.0f}s; posters with >= 1 base layer "
              f"{(n_layers > 0).mean():.1%}", flush=True)

        feats = np.zeros((len(ids), GRID * GRID, 385), np.float16)
        with torch.no_grad():
            for a in range(0, len(ids), args.batch):
                x = (renders[a:a + args.batch].astype(np.float32) / 255 - MEAN) / STD
                x = torch.from_numpy(x.transpose(0, 3, 1, 2)).float()
                h = model(pixel_values=x).last_hidden_state[:, 1:, :]  # (B, 256, 384)
                h = h.reshape(-1, 16, 16, 384).permute(0, 3, 1, 2)
                h = torch.nn.functional.avg_pool2d(h, 2).permute(0, 2, 3, 1).reshape(-1, GRID * GRID, 384)
                feats[a:a + args.batch, :, :384] = h.numpy().astype(np.float16)
                if a % (args.batch * 50) == 0:
                    print(f"  {split}: encoded {a + len(x)}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
        feats[:, :, 384] = sal.astype(np.float16)
        np.save(BASE / f"patches_{split}_{OUT_NAME}.npy", feats)
        json.dump({"split": split, "rows_aligned_with": str(prefix), "encoder": "facebook/dinov2-small (frozen)",
                   "render": f"non-text elements covering >= {MIN_COVERAGE:.0%} of the canvas, layer order, white "
                             f"canvas stretched to {SIDE}x{SIDE}",
                   "grid": f"{GRID}x{GRID}, row-major from top-left; 2x2 average of the 16x16 DINOv2 patch grid",
                   "dims": "0..383 DINOv2 feature, 384 = cell saliency / image mean (spectral residual)",
                   "posters": len(ids), "posters_with_base_layer": int((n_layers > 0).sum()),
                   "created": time.strftime("%Y-%m-%d %H:%M")},
                  open(BASE / f"patches_{split}_{OUT_NAME}.json", "w"), indent=1)
        print(f"{split}: done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

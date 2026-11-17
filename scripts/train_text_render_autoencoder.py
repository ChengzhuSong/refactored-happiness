#!/usr/bin/env python3
"""Train and apply a rendered-text autoencoder.

This is intentionally separate from CLIP. The script learns an encoder for
transparent rendered text images and writes its latent vector into a new
``text_render_embedding`` column. Downstream poster inputs can then keep CLIP
image features for non-text elements while using a separate text-render token for
text elements.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/encode rendered text images with an autoencoder")
    parser.add_argument("--base-dir", type=Path, default=Path("data/crello"))
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--source-suffix", default="letterbox", help="Prefer crello_<split>_elements_per_image_<suffix>.parquet")
    parser.add_argument("--output-suffix", default="textae")
    parser.add_argument("--column", default="text_render_embedding")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/text_render_autoencoder/best_epoch.pth"))
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument(
        "--resize",
        choices=["thumbnail", "fit"],
        default="thumbnail",
        help="thumbnail: only shrink (images smaller than image-size keep their real pixel size, which leaks text size); "
        "fit: scale up or down so the longer side equals image-size (2026-11-09)",
    )
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for quick smoke runs")
    parser.add_argument("--encode-only", action="store_true")
    parser.add_argument("--no-encode", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def source_path(base_dir: Path, split: str, suffix: str | None) -> Path:
    if suffix:
        candidate = base_dir / f"crello_{split}_elements_per_image_{suffix}.parquet"
        if candidate.exists():
            return candidate
    parquet = base_dir / f"crello_{split}_elements_per_image.parquet"
    if parquet.exists():
        return parquet
    csv = base_dir / f"crello_{split}_elements_per_image.csv"
    if csv.exists():
        return csv
    raise FileNotFoundError(f"No per-image table found for split {split!r}")


def read_table(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path, columns=columns)
    return pd.read_csv(path, usecols=columns)


def write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def resolve_image_path(base_dir: Path, value: str) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    return base_dir / path


def load_rgba_letterbox(path: Path, image_size: int, resize: str = "thumbnail") -> torch.Tensor:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        if resize == "fit":  # same scale for every text: the longer side becomes image_size, aspect ratio kept
            scale = image_size / max(image.width, image.height, 1)
            size = (min(image_size, max(1, round(image.width * scale))), min(image_size, max(1, round(image.height * scale))))
            image = image.resize(size, Image.Resampling.BICUBIC)
        else:
            image.thumbnail((image_size, image_size), Image.Resampling.BICUBIC)
        canvas = Image.new("RGBA", (image_size, image_size), (0, 0, 0, 0))
        left = (image_size - image.width) // 2
        top = (image_size - image.height) // 2
        canvas.alpha_composite(image, (left, top))
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(arr)


class TextImageDataset(Dataset):
    def __init__(
        self, table: pd.DataFrame, base_dir: Path, image_size: int, limit: int | None = None, resize: str = "thumbnail"
    ):
        font = pd.to_numeric(table["font"], errors="coerce").fillna(0).to_numpy()
        mask = font != 0
        rows = table.loc[mask, ["image"]].reset_index(drop=True)
        if limit is not None:
            rows = rows.iloc[:limit].reset_index(drop=True)
        self.paths = [resolve_image_path(base_dir, value) for value in rows["image"].tolist()]
        self.image_size = image_size
        self.resize = resize

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        return load_rgba_letterbox(self.paths[index], self.image_size, self.resize)


class TextRenderAutoencoder(nn.Module):
    def __init__(self, image_size: int = 128, latent_dim: int = 128):
        super().__init__()
        if image_size % 16 != 0:
            raise ValueError("image_size must be divisible by 16")
        self.image_size = image_size
        self.latent_dim = latent_dim
        self.spatial = image_size // 16
        self.encoder_cnn = nn.Sequential(
            nn.Conv2d(4, 32, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.GELU(),
        )
        flat_dim = 256 * self.spatial * self.spatial
        self.to_latent = nn.Linear(flat_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, flat_dim)
        self.decoder_cnn = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(32, 4, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder_cnn(x)
        h = h.flatten(1)
        return self.to_latent(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        h = self.from_latent(z).view(x.shape[0], 256, self.spatial, self.spatial)
        return self.decoder_cnn(h), z


def save_checkpoint(path: Path, model: TextRenderAutoencoder, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            **payload,
            "model_state": model.state_dict(),
            "image_size": model.image_size,
            "latent_dim": model.latent_dim,
            "model": "TextRenderAutoencoder",
        },
        path,
    )


def load_model(path: Path, device: torch.device) -> TextRenderAutoencoder:
    ckpt = torch.load(path, map_location="cpu")
    model = TextRenderAutoencoder(
        image_size=int(ckpt["image_size"]),
        latent_dim=int(ckpt["latent_dim"]),
    )
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval()


def train(args: argparse.Namespace, device: torch.device) -> None:
    table_path = source_path(args.base_dir, args.train_split, args.source_suffix)
    table = read_table(table_path, columns=["image", "font"])
    dataset = TextImageDataset(table, args.base_dir, args.image_size, args.limit, args.resize)
    if len(dataset) == 0:
        raise RuntimeError("No text images found for autoencoder training")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = TextRenderAutoencoder(args.image_size, args.latent_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        count = 0
        started = time.perf_counter()
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            recon, _ = model(batch)
            loss = torch.nn.functional.mse_loss(recon, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * batch.shape[0]
            count += int(batch.shape[0])
        avg = total / max(count, 1)
        print(f"epoch {epoch} train_mse={avg:.6e} images={count} time={time.perf_counter() - started:.1f}s")
        if avg < best:
            best = avg
            save_checkpoint(
                args.checkpoint,
                model,
                {
                    "epoch": epoch,
                    "best_train_mse": best,
                    "train_split": args.train_split,
                    "source_path": str(table_path),
                    "resize": args.resize,
                },
            )
            print("saved", args.checkpoint)


def encode_split(args: argparse.Namespace, split: str, model: TextRenderAutoencoder, device: torch.device) -> None:
    in_path = source_path(args.base_dir, split, args.source_suffix)
    out_path = args.base_dir / f"crello_{split}_elements_per_image_{args.output_suffix}.parquet"
    npy_path = args.base_dir / f"crello_{split}_text_render_embeddings_{args.output_suffix}.npy"
    json_path = args.base_dir / f"crello_{split}_text_render_embeddings_{args.output_suffix}.json"
    if out_path.exists() and not args.overwrite:
        print("Output exists, skipping:", out_path)
        return

    df = read_table(in_path)
    font = pd.to_numeric(df["font"], errors="coerce").fillna(0).to_numpy()
    text_rows = np.flatnonzero(font != 0)
    if args.limit is not None:
        text_rows = text_rows[: args.limit]

    embeddings = np.zeros((len(df), model.latent_dim), dtype=np.float32)
    model.eval()
    started = time.perf_counter()
    for start in range(0, len(text_rows), args.batch_size):
        rows = text_rows[start : start + args.batch_size]
        images = torch.stack(
            [
                load_rgba_letterbox(resolve_image_path(args.base_dir, df.iloc[int(i)]["image"]), model.image_size, args.resize)
                for i in rows
            ],
            dim=0,
        ).to(device)
        with torch.inference_mode():
            z = model.encode(images)
            z = torch.nn.functional.normalize(z, dim=-1)
        embeddings[rows] = z.cpu().numpy().astype(np.float32, copy=False)
        done = start + len(rows)
        rate = done / max(time.perf_counter() - started, 1e-9)
        print(f"  {split}: {done:>7}/{len(text_rows)} text images | {rate:5.2f}/s", flush=True)

    df[args.column] = embeddings.tolist()
    write_table(df, out_path)
    np.save(npy_path, embeddings)
    json_path.write_text(
        json.dumps(
            {
                "split": split,
                "source_path": str(in_path),
                "output_path": str(out_path),
                "embedding_file": str(npy_path),
                "column": args.column,
                "checkpoint": str(args.checkpoint),
                "image_size": model.image_size,
                "latent_dim": model.latent_dim,
                "resize": args.resize,
                "text_rows_encoded": int(len(text_rows)),
                "rows": int(len(df)),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("wrote", out_path)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print("device", device)
    if not args.encode_only:
        train(args, device)
    if args.no_encode:
        return
    model = load_model(args.checkpoint, device)
    for split in args.splits:
        encode_split(args, split, model, device)


if __name__ == "__main__":
    main()

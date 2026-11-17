#!/usr/bin/env python3
"""Build poster_input_<split>_textae_tightfit from poster_input_<split>_textae_tighttext (2026-11-13).

Same posters, slots and features; only the 128-d text-render embedding of each text is replaced by the tightfit
embedding (scripts/run_tightfit_textae.sh: tight crops scaled to fit 128 px, so the embedding no longer carries the
text's pixel size). The mapping (poster row from the index csv, slot = k-th element by element_index) is first
checked by reproducing the tighttext embeddings already stored in the tighttext X.
Usage: python scripts/build_tightfit_inputs.py [train validation test]
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("data/crello")
SRC, DST = "textae_tighttext", "textae_tightfit"


def pid_key(value):
    s = str(value)
    return s.split("'")[1] if "'" in s else s


def embeddings(split, suffix):
    df = pd.read_parquet(BASE / f"crello_{split}_elements_per_image_{suffix}.parquet",
                         columns=["poster_id", "element_index", "text_render_embedding"])
    return df


def main(splits):
    for split in splits:
        src, dst = BASE / f"poster_input_{split}_{SRC}", BASE / f"poster_input_{split}_{DST}"
        schema = json.loads(Path(f"{src}_schema.json").read_text())
        a, b = next(f["offset"] for f in schema["fields"] if f["name"] == "text_render")
        max_elems = schema["max_elems"]
        row_of = {pid_key(p): i for i, p in enumerate(pd.read_csv(f"{src}_index.csv").poster_id)}
        old, new = embeddings(split, SRC), embeddings(split, DST)
        assert len(old) == len(new) and (old.poster_id.values == new.poster_id.values).all() \
            and (old.element_index.values == new.element_index.values).all(), "element tables differ"
        slot = old.groupby("poster_id").element_index.rank(method="first").astype(int).to_numpy() - 1
        row = old.poster_id.map(lambda p: row_of.get(pid_key(p), -1)).to_numpy()
        has = old.text_render_embedding.notna().to_numpy() & new.text_render_embedding.notna().to_numpy()
        use = has & (row >= 0) & (slot < max_elems)
        rows, slots = row[use], slot[use]
        old_emb = np.stack(old.text_render_embedding[use].to_numpy()).astype(np.float32)
        new_emb = np.stack(new.text_render_embedding[use].to_numpy()).astype(np.float32)

        X = np.load(f"{src}_X.npy", mmap_mode="r")
        stored = np.asarray(X[rows, slots, a:b])
        err = float(np.abs(stored - old_emb).max())
        print(f"{split}: {use.sum()} text embeddings, {(row < 0).sum()} rows without poster, "
              f"{(slot >= max_elems).sum()} beyond {max_elems} slots; mapping check max |diff| = {err:.2e}", flush=True)
        assert err < 1e-4, "mapping check failed: stored tighttext embeddings not reproduced"
        nonzero_render_slots = int((np.abs(np.asarray(X[:, :, a:b])).sum(-1) > 0).sum())
        mapped_texts = int((np.abs(old_emb).sum(-1) > 0).sum())  # non-text elements carry a zero embedding
        assert nonzero_render_slots == mapped_texts, f"X has {nonzero_render_slots} render slots, mapped {mapped_texts}"
        del X

        shutil.copyfile(f"{src}_X.npy", f"{dst}_X.npy")
        Xw = np.load(f"{dst}_X.npy", mmap_mode="r+")
        Xw[rows, slots, a:b] = new_emb
        Xw.flush()
        del Xw
        for tail in ("_mask.npy", "_font_idx.npy", "_type_idx.npy", "_index.csv"):
            shutil.copyfile(f"{src}{tail}", f"{dst}{tail}")
        schema_text = Path(f"{src}_schema.json").read_text().replace(SRC, DST)
        Path(f"{dst}_schema.json").write_text(schema_text)
        Xc = np.load(f"{dst}_X.npy", mmap_mode="r")
        assert np.allclose(np.asarray(Xc[rows, slots, a:b]), new_emb)
        print(f"{split}: wrote {dst}_X.npy (changed only columns {a}:{b})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["validation", "test", "train"])

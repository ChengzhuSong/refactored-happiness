#!/usr/bin/env python3
"""Train the 2-stage model to predict the stacking (layer) order of poster elements.

In Crello the element index is the drawing order (0 = bottom), and the poster
inputs store elements in that order. To keep the answer out of the input, every
poster's elements are randomly shuffled and the element stage's slot embedding
is switched off. The model outputs one score per element (higher = closer to
the top) and is trained with a pairwise logistic ranking loss.

--hide-geometry replaces every element's position and size with the learned
mask token, so the order must be inferred from content alone (the blank-canvas
setting). After training, the best checkpoint is evaluated on the test split
together with simple rule baselines, using the same metrics.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.two_stage_transformer import AttributeStage, ElementStage

# Lower value = drawn lower. Codes: 0 vector shape, 1 text, 2 image, 3 solid colour, 4 masked image.
TYPE_LAYER_PRIOR = {3: 0, 2: 1, 4: 2, 0: 3, 1: 4}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", default="data/crello")
    p.add_argument("--train-split", default="train_textae_tighttext")
    p.add_argument("--val-split", default="validation_textae_tighttext")
    p.add_argument("--test-split", default="test_textae_tighttext")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=30, help="Early stopping on validation pairwise accuracy")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hide-geometry", action="store_true", help="Mask every element's position and size")
    p.add_argument("--save-dir", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--max-train-posters", type=int, default=None, help="Use only the first N training posters (smoke tests)")
    p.add_argument("--eval-only", action="store_true", help="Skip training; evaluate <save-dir>/best_epoch.pth on the test split")
    return p.parse_args()


def load_split(base_dir, split):
    prefix = os.path.join(base_dir, f"poster_input_{split}")
    with open(f"{prefix}_schema.json", encoding="utf-8") as f:
        schema = json.load(f)
    return {
        "X": np.load(f"{prefix}_X.npy", mmap_mode="r"),
        "mask": np.load(f"{prefix}_mask.npy", mmap_mode="r"),
        "font": np.load(f"{prefix}_font_idx.npy", mmap_mode="r"),
        "type": np.load(f"{prefix}_type_idx.npy", mmap_mode="r"),
        "schema": schema,
        "fields": {fl["name"]: fl for fl in schema["fields"]},
    }


def rankable_posters(data):
    return np.flatnonzero((np.asarray(data["mask"]) == 1).sum(axis=1) >= 2)


def fetch_batch(data, idx, device, generator):
    """Load posters and shuffle each poster's slots. Returns tensors in shuffled order
    plus `order`, the original slot index of every shuffled slot (0 = bottom layer)."""
    idx = np.sort(idx)
    X = torch.from_numpy(np.array(data["X"][idx])).float().to(device)
    valid = torch.from_numpy(np.array(data["mask"][idx])).to(device) == 1
    font = torch.from_numpy(np.array(data["font"][idx])).long().to(device)
    typ = torch.from_numpy(np.array(data["type"][idx])).long().to(device)
    B, S = valid.shape
    perm = torch.argsort(torch.rand((B, S), device=device, generator=generator), dim=1)
    rows = torch.arange(B, device=device).unsqueeze(1)
    return X[rows, perm], valid[rows, perm], font[rows, perm], typ[rows, perm], perm


def build_models(fields, num_fonts, num_roles, max_slots):
    attr_stage = AttributeStage(
        img_dim=fields["image"]["dim"],
        text_render_dim=fields.get("text_render", {}).get("dim", 0),
        txt_dim=fields["text"]["dim"],
        aspect_dim=0,
        d_attr=128,
        D_elem=256,
        num_fonts=num_fonts,
    )
    elem_stage = ElementStage(D_elem=256, num_roles=num_roles, max_slots=max_slots, num_attributes=0, use_slot_pos_emb=False)
    head = nn.Linear(256, 1)
    return attr_stage, elem_stage, head


def score_elements(models, fields, X, valid, font, typ, hide_geometry):
    attr_stage, elem_stage, head = models
    sl = lambda name: X[:, :, fields[name]["offset"][0]: fields[name]["offset"][1]]
    attr_names = attr_stage.tokenizer.attr_names
    slot_attr_mask = None
    if hide_geometry:
        slot_attr_mask = torch.zeros((*valid.shape, len(attr_names)), dtype=torch.bool, device=X.device)
        for name in ("pos", "size"):
            slot_attr_mask[:, :, attr_names.index(name)] = valid
    elem = attr_stage(
        sl("image"), sl("text"), sl("pos"), sl("size"), sl("angle"), sl("opacity"), font,
        text_render=sl("text_render") if "text_render" in fields else None,
        slot_attr_mask=slot_attr_mask,
    )
    ctx = elem_stage(elem, role_idx=typ, mask=valid.long())
    return head(ctx).squeeze(-1)


def pair_stats(scores, order, valid):
    """Per-poster pairwise ranking loss and accuracy. Pair (i, j) counts when both are
    valid and i is above j; it is correct when score_i > score_j."""
    above = (order.unsqueeze(2) > order.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
    diff = scores.unsqueeze(2) - scores.unsqueeze(1)
    n_pairs = above.sum(dim=(1, 2)).clamp(min=1)
    loss = (F.softplus(-diff) * above).sum(dim=(1, 2)) / n_pairs
    correct = ((diff > 0) & above).sum(dim=(1, 2))
    return loss, correct, above.sum(dim=(1, 2))


def evaluate(models, data, args, device, posters, seed):
    for m in models:
        m.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    loss_sum, correct_sum, pair_sum, taus = 0.0, 0, 0, []
    with torch.no_grad():
        for start in range(0, len(posters), args.batch_size):
            X, valid, font, typ, order = fetch_batch(data, posters[start:start + args.batch_size], device, gen)
            scores = score_elements(models, data["fields"], X, valid, font, typ, args.hide_geometry)
            loss, correct, pairs = pair_stats(scores, order, valid)
            loss_sum += float(loss.sum())
            correct_sum += int(correct.sum())
            pair_sum += int(pairs.sum())
            taus.extend((2 * correct.float() / pairs.clamp(min=1).float() - 1).cpu().tolist())
    for m in models:
        m.train()
    return {
        "loss": loss_sum / len(posters),
        "pairwise_accuracy": correct_sum / max(pair_sum, 1),
        "kendall_tau": float(np.mean(taus)),
        "n_posters": int(len(posters)),
    }


def rule_scores(data, posters):
    """Scores from simple rules, in the same convention (higher = closer to the top)."""
    size_off = data["fields"]["size"]["offset"]
    out = {}
    size = np.asarray(data["X"][posters, :, size_off[0]:size_off[1]], dtype=np.float64)
    area = size[..., 0].clip(0) * size[..., 1].clip(0)
    area_norm = area / np.maximum(area.max(axis=1, keepdims=True), 1e-12)
    prior = np.vectorize(lambda t: TYPE_LAYER_PRIOR.get(int(t), 3))(np.asarray(data["type"][posters]))
    rng = np.random.default_rng(0)
    out["random"] = rng.random(area.shape)
    out["type"] = prior + rng.random(area.shape) * 1e-3
    out["area (bigger = lower)"] = -area_norm
    out["type, then area"] = prior * 10 - area_norm
    return out


def rule_metrics(data, posters, scores):
    order = torch.arange(scores.shape[1]).expand(len(posters), -1)
    valid = torch.from_numpy(np.asarray(data["mask"][posters]) == 1)
    _, correct, pairs = pair_stats(torch.from_numpy(scores).float(), order, valid)
    return {
        "pairwise_accuracy": int(correct.sum()) / max(int(pairs.sum()), 1),
        "kendall_tau": float((2 * correct.float() / pairs.clamp(min=1).float() - 1).mean()),
        "n_posters": int(len(posters)),
    }


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, "best_epoch.pth")

    train = load_split(args.base_dir, args.train_split)
    val = load_split(args.base_dir, args.val_split)
    num_fonts = int(train["schema"]["font"]["num_fonts"])
    num_roles = int(train["schema"]["type"]["num_types"])
    S = int(train["X"].shape[1])
    models = build_models(train["fields"], num_fonts, num_roles, S)
    for m in models:
        m.to(device)
    n_params = sum(p.numel() for m in models for p in m.parameters())
    print(f"stacking-order model, hide_geometry={args.hide_geometry}, params {n_params}, device {device}")

    if not args.eval_only:
        train_posters = rankable_posters(train)
        if args.max_train_posters:
            train_posters = train_posters[: args.max_train_posters]
        val_posters = rankable_posters(val)
        print(f"train posters {len(train_posters)}, validation posters {len(val_posters)}")
        params = [p for m in models for p in m.parameters()]
        opt = torch.optim.Adam(params, lr=args.lr)
        gen = torch.Generator(device=device)
        gen.manual_seed(args.seed + 1)
        rng = np.random.default_rng(args.seed)
        best, best_epoch, history = -1.0, -1, []
        for epoch in range(args.epochs):
            t0 = time.time()
            order_idx = rng.permutation(train_posters)
            loss_sum, n = 0.0, 0
            for start in range(0, len(order_idx), args.batch_size):
                X, valid, font, typ, order = fetch_batch(train, order_idx[start:start + args.batch_size], device, gen)
                scores = score_elements(models, train["fields"], X, valid, font, typ, args.hide_geometry)
                loss = pair_stats(scores, order, valid)[0].mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_sum += loss.item() * len(X)
                n += len(X)
            vm = evaluate(models, val, args, device, val_posters, seed=args.seed + 2)
            history.append({"epoch": epoch, "train_loss": loss_sum / n, **{f"val_{k}": v for k, v in vm.items()}})
            print(f"epoch {epoch} train loss {loss_sum / n:.4f} | val loss {vm['loss']:.4f} "
                  f"pairwise acc {vm['pairwise_accuracy']:.4f} tau {vm['kendall_tau']:.4f} ({time.time() - t0:.0f}s)")
            if vm["pairwise_accuracy"] > best:
                best, best_epoch = vm["pairwise_accuracy"], epoch
                torch.save({
                    "epoch": epoch,
                    "val_metrics": vm,
                    "args": vars(args),
                    "model_config": {"num_fonts": num_fonts, "num_roles": num_roles, "max_slots": S,
                                     "d_attr": 128, "D_elem": 256, "use_slot_pos_emb": False},
                    "attr_stage": models[0].state_dict(),
                    "elem_stage": models[1].state_dict(),
                    "head": models[2].state_dict(),
                }, ckpt_path)
                print(f"Saved new best checkpoint to {ckpt_path}")
            elif epoch - best_epoch >= args.patience:
                print(f"Early stopping: best val pairwise accuracy {best:.4f} at epoch {best_epoch}")
                break
            with open(os.path.join(args.save_dir, "history.json"), "w", encoding="utf-8") as f:
                json.dump(history, f, indent=1)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for m, key in zip(models, ("attr_stage", "elem_stage", "head")):
        m.load_state_dict(ckpt[key])
    test = load_split(args.base_dir, args.test_split)
    test_posters = rankable_posters(test)
    results = {"model": evaluate(models, test, args, device, test_posters, seed=args.seed + 3),
               "best_epoch": ckpt["epoch"], "hide_geometry": args.hide_geometry}
    results["rules"] = {name: rule_metrics(test, test_posters, sc) for name, sc in rule_scores(test, test_posters).items()}
    with open(os.path.join(args.save_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    lines = [f"Stacking-order prediction on {args.test_split} ({len(test_posters)} posters with 2+ elements)", "",
             "| Method | Pairwise accuracy | Kendall tau |", "|---|---:|---:|"]
    for name, r in results["rules"].items():
        lines.append(f"| Rule: {name} | {r['pairwise_accuracy']:.1%} | {r['kendall_tau']:.3f} |")
    m = results["model"]
    label = "Model (content only, geometry hidden)" if args.hide_geometry else "Model (content + geometry)"
    lines.append(f"| **{label}** | **{m['pairwise_accuracy']:.1%}** | **{m['kendall_tau']:.3f}** |")
    with open(os.path.join(args.save_dir, "test_metrics.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

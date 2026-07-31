#!/usr/bin/env python3
"""
Compute attention rollout for ElementStage, with option to zero the
masked-attribute embedding before running. Writes per-poster JSONL where each
line is a list of dicts like:
{"slot": masked_slot_idx, "mask_attr": "size", "top": [[idx, score], ...]}

By default this masks the size attribute only on text slots (FONT != 0) and
hides the masked slot from the element-stage key/value mask, matching train.py.
Pass `--allow-non-text-size` to sample size from any valid element. Pass
`--keep-masked-slot-visible` to reproduce the old rollout script behavior.
"""
import argparse
import csv
import json
import os
from pathlib import Path
from typing import List

import numpy as np
import torch

# When this script is run as `python scripts/...` sys.path[0] is the scripts/ dir,
# which means sibling packages (like `models/`) are not importable. Prepend the
# repository root to sys.path so `from models...` works regardless of invocation.
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.two_stage_transformer import AttributeStage, ElementStage
from models.heads import (
    apply_size_output_activation,
    make_decoder,
    load_decoder_state,
    size_output_config_from_checkpoint,
)


def compute_aspect_ratio(size, transform='log', eps=1e-6):
    width = size[..., 0:1].clamp_min(eps)
    height = size[..., 1:2].clamp_min(eps)
    ratio = width / height
    if transform == 'raw':
        return ratio
    if transform != 'log':
        raise ValueError(f'Unknown aspect-ratio transform: {transform}')
    return torch.log(ratio)


def convert_pos_prediction_for_display(
    pred_vec,
    size_vec,
    pos_dim_index,
    transform,
    normalization='fixed',
    canvas_size_vec=None,
    eps=1e-9,
):
    pred_vec = pred_vec.copy()
    if pos_dim_index is None:
        coord_pred = pred_vec.copy()
    else:
        coord_pred = float(pred_vec[pos_dim_index])
    if normalization == 'canvas':
        if canvas_size_vec is None:
            raise ValueError('Canvas-normalized position prediction requires canvas_size_vec')
        if pos_dim_index is None:
            coord_pred = coord_pred * np.maximum(canvas_size_vec, eps)
        else:
            coord_pred *= max(float(canvas_size_vec[pos_dim_index]), eps)
    elif normalization != 'fixed':
        raise ValueError(f'Unknown position target normalization: {normalization}')

    if transform == 'coordinate':
        if normalization == 'fixed':
            return pred_vec
        if pos_dim_index is None:
            pred_vec = coord_pred
        else:
            pred_vec[pos_dim_index] = coord_pred
        return pred_vec
    if transform == 'center':
        if pos_dim_index is not None:
            raise ValueError('center position transform expects full position prediction')
        pred_vec = coord_pred - 0.5 * size_vec
        return pred_vec
    if transform == 'vertical-center':
        if pos_dim_index != 1:
            raise ValueError('vertical-center position transform expects top prediction')
        pred_vec[pos_dim_index] = coord_pred - 0.5 * size_vec[1]
        return pred_vec
    raise ValueError(f'Unknown position target transform: {transform}')


def parse_context_mask_attrs(value, ckpt_args, mask_attr, tokenizer_order):
    if value == 'auto':
        raw = ckpt_args.get('mask_attrs')
        if isinstance(raw, str) and raw not in ('random', 'all'):
            attrs = [part.strip() for part in raw.split(',') if part.strip()]
            attrs = [name for name in attrs if name in tokenizer_order and name != 'aspect']
            if mask_attr in attrs:
                return attrs
        return [mask_attr]
    attrs = [part.strip() for part in value.split(',') if part.strip()]
    if not attrs:
        return [mask_attr]
    for name in attrs:
        if name == 'aspect':
            raise ValueError('aspect is a visible condition token and cannot be context-masked')
        if name not in tokenizer_order:
            raise ValueError(f'Unknown context mask attr {name!r}; valid: {tokenizer_order}')
    if mask_attr not in attrs:
        attrs.append(mask_attr)
    return attrs


def normalize_poster_id(value):
    if value is None:
        return ""
    value = str(value)
    for ch in ('"', "'", "(", ")", ","):
        value = value.replace(ch, "")
    return value.strip()


def load_poster_ids(index_path: str):
    poster_ids = []
    if not os.path.exists(index_path):
        return poster_ids
    with open(index_path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        try:
            next(reader)
        except StopIteration:
            return poster_ids
        for row in reader:
            poster_ids.append(normalize_poster_id(row[0]) if row else "")
    return poster_ids


def source_split_name(split):
    if not split:
        return None
    return split.split('_', 1)[0]


def load_canvas_sizes(base_dir, split, expected_count, coord_scale=1000.0):
    if not split:
        raise ValueError('Canvas-normalized position rollout requires a named --split')
    index_path = os.path.join(base_dir, f'poster_input_{split}_index.csv')
    if not os.path.exists(index_path):
        raise FileNotFoundError(f'Canvas-normalized position rollout requires poster index file: {index_path}')
    poster_ids = load_poster_ids(index_path)
    if len(poster_ids) != expected_count:
        raise ValueError(
            f'Poster index count mismatch for {split}: {len(poster_ids)} ids vs {expected_count} inputs'
        )
    csv_path = os.path.join(base_dir, f'crello_{source_split_name(split)}.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'Canvas-normalized position rollout requires poster metadata file: {csv_path}')
    canvas_by_id = {}
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = normalize_poster_id(row.get('id') or row.get('poster_id'))
            if not pid:
                continue
            try:
                canvas_by_id[pid] = (
                    float(row['canvas_width']) / float(coord_scale),
                    float(row['canvas_height']) / float(coord_scale),
                )
            except (KeyError, TypeError, ValueError):
                continue
    missing = [pid for pid in poster_ids if pid not in canvas_by_id]
    if missing:
        preview = ', '.join(missing[:5])
        raise ValueError(f'Missing canvas sizes for {len(missing)} posters in {split}; first: {preview}')
    return np.asarray([canvas_by_id[pid] for pid in poster_ids], dtype=np.float32)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model-ckpt', required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--base-dir', default='data/crello')
    p.add_argument('--out', required=True)
    p.add_argument('--max-posters', type=int, default=200)
    p.add_argument(
        '--random-posters',
        type=int,
        default=0,
        help='Randomly sample this many eligible posters, using --seed. Overrides --max-posters unless --poster-indices is set.',
    )
    p.add_argument(
        '--poster-indices',
        type=int,
        nargs='*',
        default=None,
        help='Optional poster indices to process instead of the first --max-posters posters',
    )
    p.add_argument('--mask-count', type=int, default=1)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--top-k', type=int, default=6)
    p.add_argument('--device', default='cpu')
    p.add_argument('--mask-attr', default='size', help='Attribute to mask for rollout, e.g. size or text')
    p.add_argument(
        '--mask-size-dim',
        choices=['auto', 'both', 'width', 'height'],
        default='auto',
        help='For size checkpoints, optionally mask only one size dimension; auto reads checkpoint metadata',
    )
    p.add_argument(
        '--size-mask-value',
        type=float,
        default=None,
        help='Sentinel for partial size masking; default reads checkpoint metadata or uses -1.0',
    )
    p.add_argument(
        '--mask-pos-dim',
        choices=['auto', 'both', 'left', 'top'],
        default='auto',
        help='For position checkpoints, optionally mask only one position dimension; auto reads checkpoint metadata',
    )
    p.add_argument(
        '--pos-mask-value',
        type=float,
        default=None,
        help='Sentinel for partial position masking; default reads checkpoint metadata or uses -1.0',
    )
    p.add_argument('--mask-gate-font', action='store_true', help='Deprecated compatibility flag; size masking is text-only by default')
    p.add_argument('--allow-non-text-size', action='store_true', help='Allow size masking on non-text elements too')
    p.add_argument(
        '--context-mask-attrs',
        default='auto',
        help='Comma-separated attributes to hide for the sampled target slot; auto uses checkpoint --mask-attrs when possible',
    )
    p.add_argument('--all-text-targets', action='store_true', help='Run one separate forward pass for every text target in each poster')
    p.add_argument('--keep-masked-slot-visible', action='store_true', help='Keep the masked slot as an attention key/value, matching the old script instead of train.py')
    p.add_argument('--include-self', action='store_true', help='Allow the masked slot itself to appear in top-k rollout sources')
    p.add_argument('--zero-masked-attr', action='store_true', help='zero masked_attr_emb before running')
    return p.parse_args()


def register_attention_hooks(elem_stage: ElementStage, store: List):
    """Wrap each TransformerEncoderLayer's self_attn.forward so we capture
    attention weights (attn_output_weights) per forward call.
    Appends a list of attn matrices per layer to `store` on each forward.
    """
    # elem_stage.transformer is nn.TransformerEncoder -> has .layers list
    for layer in elem_stage.transformer.layers:
        mha = layer.self_attn
        orig_forward = mha.forward

        def make_forward(orig):
            def wrapped_forward(query, key, value, *args, **kwargs):
                # force need_weights=True to get attn weights
                kwargs['need_weights'] = True
                kwargs['average_attn_weights'] = False
                out = orig(query, key, value, *args, **kwargs)
                # out is (attn_output, attn_output_weights)
                if isinstance(out, tuple) and len(out) >= 2:
                    attn_w = out[1]
                    # detach and store (we'll process later)
                    store.append(attn_w.detach().cpu())
                return out

            return wrapped_forward

        mha.forward = make_forward(orig_forward)


def compute_rollout(attns: List[torch.Tensor], n_head: int, S: int) -> np.ndarray:
    """Compute attention rollout from a list of attention weight tensors.
    attns: list of tensors captured in order of forward calls. Each attn
    may have shape (B*num_heads, S, S) or (B, S, S) depending on PyTorch.

    We'll first reshape/average heads to (B, S, S) per layer then for each
    sample multiply (A + I) cumulatively to get final attribution matrix.
    Returns a (B, S, S) numpy array of rollout matrices.
    """
    # Determine number of layers: we'll assume attns are grouped per layer
    # and were appended sequentially for each forward. For TransformerEncoder
    # each layer's self_attn called once per forward, so attns list length == L
    L = len(attns)
    # convert each to (B, S, S)
    mats = []
    for a in attns:
        # a may be shape (B, H, S, S), (B, S, S), or (B*num_heads, S, S)
        if a.dim() == 4:
            mats.append(a.mean(dim=1).numpy())
        elif a.dim() == 3:
            Bx, M, N = a.shape
            if n_head > 1 and (Bx % n_head == 0):
                B = Bx // n_head
                a = a.view(B, n_head, M, N)
                mats.append(a.mean(dim=1).numpy())
            else:
                mats.append(a.numpy())
        else:
            mats.append(a.numpy())

    # mats: list of (B, S, S)
    mats = np.stack(mats, axis=0)  # (L, B, S, S)
    L, B, S, _ = mats.shape
    # add identity and normalize rows
    for l in range(L):
        mats[l] = mats[l] + np.eye(S)[None, :, :]
        # row-normalize
        row_sums = mats[l].sum(axis=-1, keepdims=True) + 1e-12
        mats[l] = mats[l] / row_sums

    # cumulative multiplication: R = mats[0] @ mats[1] @ ... @ mats[L-1]
    # We'll compute per sample
    R = np.eye(S)[None, :, :].repeat(B, axis=0)
    for l in range(L):
        R = np.matmul(R, mats[l])

    return R  # (B, S, S)


def main():
    args = parse_args()
    device = torch.device(args.device)

    ckpt = torch.load(args.model_ckpt, map_location='cpu')
    tokenizer_order = ckpt.get('tokenizer_order', ['image','text','pos','size','angle','opacity','font'])
    if args.mask_attr not in tokenizer_order:
        raise ValueError(f"--mask-attr '{args.mask_attr}' not in tokenizer_order {tokenizer_order}")
    ckpt_args = ckpt.get('args') or {}
    ckpt_task = ckpt.get('task') or {}
    if args.mask_size_dim == 'auto':
        mask_size_dim = ckpt_args.get('mask_size_dim') or ckpt_task.get('size_mask_dim') or 'both'
    else:
        mask_size_dim = args.mask_size_dim
    if mask_size_dim not in ('both', 'width', 'height'):
        mask_size_dim = 'both'
    size_mask_value = (
        args.size_mask_value
        if args.size_mask_value is not None
        else ckpt_args.get('size_mask_value', ckpt_task.get('size_mask_value', -1.0))
    )
    partial_size_mask = mask_size_dim != 'both'
    size_mask_dim_index = {'width': 0, 'height': 1}.get(mask_size_dim)
    if partial_size_mask and args.mask_attr != 'size':
        raise ValueError('--mask-size-dim width/height only applies when --mask-attr size')
    if args.mask_pos_dim == 'auto':
        mask_pos_dim = ckpt_args.get('mask_pos_dim') or ckpt_task.get('pos_mask_dim') or 'both'
    else:
        mask_pos_dim = args.mask_pos_dim
    if mask_pos_dim not in ('both', 'left', 'top'):
        mask_pos_dim = 'both'
    pos_mask_value = (
        args.pos_mask_value
        if args.pos_mask_value is not None
        else ckpt_args.get('pos_mask_value', ckpt_task.get('pos_mask_value', -1.0))
    )
    partial_pos_mask = mask_pos_dim != 'both'
    pos_mask_dim_index = {'left': 0, 'top': 1}.get(mask_pos_dim)
    if partial_pos_mask and args.mask_attr != 'pos':
        raise ValueError('--mask-pos-dim left/top only applies when --mask-attr pos')
    pos_target_transform = (
        ckpt_args.get('pos_target_transform')
        or ckpt_task.get('pos_target_transform')
        or 'coordinate'
    )
    if pos_target_transform not in ('coordinate', 'vertical-center', 'center'):
        pos_target_transform = 'coordinate'
    pos_target_normalization = (
        ckpt_args.get('pos_target_normalization')
        or ckpt_task.get('pos_target_normalization')
        or 'fixed'
    )
    if pos_target_normalization not in ('fixed', 'canvas'):
        pos_target_normalization = 'fixed'
    if partial_size_mask and partial_pos_mask:
        raise ValueError('Use only one partial-mask mode at a time: --mask-size-dim or --mask-pos-dim')
    use_aspect_ratio = bool(ckpt_args.get('use_aspect_ratio') or 'aspect' in tokenizer_order)
    aspect_ratio_transform = ckpt_args.get('aspect_ratio_transform') or ckpt_task.get('aspect_ratio_transform') or 'log'
    context_mask_attrs = parse_context_mask_attrs(
        args.context_mask_attrs,
        ckpt_args,
        args.mask_attr,
        tokenizer_order,
    )
    mask_gate_font = bool(args.mask_gate_font or ckpt_args.get('mask_gate_font'))
    size_output_config = size_output_config_from_checkpoint(ckpt)

    # data paths
    prefix = f"poster_input_{args.split}"
    base = args.base_dir
    Xp = os.path.join(base, f"{prefix}_X.npy")
    Mp = os.path.join(base, f"{prefix}_mask.npy")
    Fp = os.path.join(base, f"{prefix}_font_idx.npy")
    Tp = os.path.join(base, f"{prefix}_type_idx.npy")
    Sp = os.path.join(base, f"{prefix}_schema.json")
    Ip = os.path.join(base, f"{prefix}_index.csv")

    X_all = np.load(Xp, mmap_mode='r')
    M_all = np.load(Mp, mmap_mode='r')
    FONT_all = np.load(Fp, mmap_mode='r')
    TYPE_all = np.load(Tp, mmap_mode='r')
    with open(Sp, 'r') as f:
        schema = json.load(f)
    fields = {f['name']: f for f in schema['fields']}
    S = X_all.shape[1]
    poster_ids = load_poster_ids(Ip)
    canvas_sizes_all = None
    if pos_target_normalization == 'canvas':
        coord_scale = float(ckpt_args.get('coord_scale') or ckpt_task.get('coord_scale') or 1000.0)
        canvas_sizes_all = load_canvas_sizes(
            base,
            args.split,
            X_all.shape[0],
            coord_scale=coord_scale,
        )

    num_fonts = schema.get('font', {}).get('num_fonts', int(FONT_all.max() + 1))
    if 'attr_stage' in ckpt and 'tokenizer.font_emb.weight' in ckpt['attr_stage']:
        num_fonts = int(ckpt['attr_stage']['tokenizer.font_emb.weight'].shape[0])

    # build model
    d_attr = 128
    D_elem = 256
    num_roles = schema.get('type', {}).get('num_types', int(TYPE_all.max() + 1))
    attr_stage = AttributeStage(
        img_dim=fields['image']['dim'],
        text_render_dim=fields.get('text_render', {}).get('dim', 0),
        txt_dim=fields['text']['dim'],
        aspect_dim=1 if use_aspect_ratio else 0,
        d_attr=d_attr,
        D_elem=D_elem,
        num_fonts=num_fonts,
    )
    elem_stage = ElementStage(D_elem=D_elem, num_roles=num_roles, max_slots=S, num_attributes=len(tokenizer_order))
    decoder_attrs = []
    for attr_name in list(context_mask_attrs) + [args.mask_attr]:
        if (
            attr_name in fields
            and attr_name not in decoder_attrs
            and 'decoders' in ckpt
            and attr_name in ckpt['decoders']
        ):
            decoder_attrs.append(attr_name)
    decoders = {}
    for attr_name in decoder_attrs:
        dec = make_decoder(D_elem, fields[attr_name]['dim'])
        load_decoder_state(dec, ckpt['decoders'][attr_name])
        decoders[attr_name] = dec

    # load state
    elem_stage.load_state_dict(ckpt['elem_stage'])
    attr_stage.load_state_dict(ckpt['attr_stage'])

    # optionally zero masked_attr_emb
    if args.zero_masked_attr:
        if hasattr(elem_stage, 'masked_attr_emb'):
            with torch.no_grad():
                elem_stage.masked_attr_emb.weight.data.zero_()
        else:
            print('ElementStage has no masked_attr_emb to zero')

    attr_stage.to(device).eval()
    elem_stage.to(device).eval()
    for dec in decoders.values():
        dec.to(device).eval()

    out_path = args.out
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    # process posters sequentially and capture rollout per-poster
    N = X_all.shape[0]
    if args.poster_indices:
        poster_indices = list(dict.fromkeys(args.poster_indices))
        invalid = [index for index in poster_indices if index < 0 or index >= N]
        if invalid:
            raise ValueError(f'Poster indices outside 0..{N - 1}: {invalid}')
    elif args.random_posters > 0:
        valid_all = np.asarray(M_all == 1)
        if args.mask_attr in ('text', 'font'):
            present_all = np.asarray(FONT_all != 0)
        elif args.mask_attr == 'pos' and mask_gate_font:
            present_all = np.asarray(FONT_all != 0)
        elif args.mask_attr == 'size' and not args.allow_non_text_size:
            present_all = np.asarray(FONT_all != 0)
        else:
            present_all = np.ones_like(valid_all, dtype=bool)
        eligible = np.flatnonzero((valid_all & present_all).any(axis=1))
        if eligible.size == 0:
            raise ValueError('No eligible posters found for the requested rollout target')
        rng = np.random.default_rng(int(args.seed))
        sample_count = min(int(args.random_posters), int(eligible.size))
        poster_indices = rng.choice(eligible, size=sample_count, replace=False).tolist()
    else:
        max_posters = min(args.max_posters, N)
        poster_indices = range(max_posters)

    # helper to capture attn weights per forward call
    attn_store = []
    register_attention_hooks(elem_stage, attn_store)

    def evaluate_sampled(i, X, FONT, TYPE, valid_mask, sampled, attributes):
        img, text_render, text_attr, pos, size, angle, opacity = attributes
        slot_attr_mask = torch.zeros(
            (1, S, len(tokenizer_order)), dtype=torch.bool, device=device
        )
        masked_attr_id = torch.zeros((1, S), dtype=torch.long, device=device)
        for attr_name in context_mask_attrs:
            tok_idx = tokenizer_order.index(attr_name)
            if not (
                (partial_size_mask and attr_name == 'size')
                or (partial_pos_mask and attr_name == 'pos')
            ):
                slot_attr_mask[:, :, tok_idx] = sampled
            masked_attr_id[sampled] = tok_idx + 1

        input_mask = valid_mask.clone()
        if not args.keep_masked_slot_visible:
            input_mask[sampled] = 0

        pos_input = pos
        size_input = size
        elem_mask_attr_mask = slot_attr_mask
        if partial_pos_mask and args.mask_attr == 'pos':
            elem_mask_attr_mask = slot_attr_mask.clone()
            pos_input = pos.clone()
            elem_mask_attr_mask[:, :, tokenizer_order.index('pos')] |= sampled
            selected_dim = pos_input[:, :, pos_mask_dim_index]
            pos_input[:, :, pos_mask_dim_index] = torch.where(
                sampled,
                torch.full_like(selected_dim, float(pos_mask_value)),
                selected_dim,
            )
        if partial_size_mask and args.mask_attr == 'size':
            elem_mask_attr_mask = slot_attr_mask.clone()
            size_input = size.clone()
            elem_mask_attr_mask[:, :, tokenizer_order.index('size')] |= sampled
            selected_dim = size_input[:, :, size_mask_dim_index]
            size_input[:, :, size_mask_dim_index] = torch.where(
                sampled,
                torch.full_like(selected_dim, float(size_mask_value)),
                selected_dim,
            )
        aspect = (
            compute_aspect_ratio(size, aspect_ratio_transform)
            if use_aspect_ratio
            else None
        )

        attn_store.clear()
        with torch.no_grad():
            elem_emb = attr_stage(
                img,
                text_attr,
                pos_input,
                size_input,
                angle,
                opacity,
                FONT,
                text_render=text_render,
                aspect=aspect,
                slot_attr_mask=slot_attr_mask,
            )
            ctx = elem_stage(
                elem_emb,
                role_idx=TYPE,
                mask=input_mask,
                masked_attr_id=masked_attr_id,
                masked_attr_mask=elem_mask_attr_mask,
            )
            preds_by_attr = {}
            for attr_name, dec in decoders.items():
                attr_pred = dec(ctx)
                if attr_name == 'size':
                    attr_pred = apply_size_output_activation(attr_pred, size_output_config)
                preds_by_attr[attr_name] = attr_pred
            pred = preds_by_attr.get(args.mask_attr)

        if not attn_store:
            return []
        first = attn_store[0]
        n_head = elem_stage.transformer.layers[0].self_attn.num_heads
        rollout = compute_rollout(attn_store, n_head=n_head, S=first.shape[-1])
        records = []
        canvas_size_vec = (
            canvas_sizes_all[i]
            if canvas_sizes_all is not None
            else None
        )
        for masked_pos in sampled.nonzero(as_tuple=False):
            masked_idx = int(masked_pos[1].item())
            row = rollout[0, masked_idx].copy()
            if not args.include_self:
                row[masked_idx] = -np.inf
            valid_sources = valid_mask[0].detach().cpu().numpy().astype(bool)
            row[~valid_sources] = -np.inf
            idxs = np.argsort(-row)[:int(args.top_k)]
            top = [
                [int(ii), float(row[ii])]
                for ii in idxs
                if np.isfinite(row[ii])
            ]
            rec = {
                "poster_idx": i,
                "poster_id": poster_ids[i] if i < len(poster_ids) else "",
                "slot": masked_idx,
                "font_idx": int(FONT[0, masked_idx].item()),
                "is_text": bool(FONT[0, masked_idx].item() != 0),
                "mask_attr": args.mask_attr,
                "context_mask_attrs": context_mask_attrs,
                "top": top,
            }
            if args.mask_attr == 'size':
                rec["mask_size_dim"] = mask_size_dim
                rec["size_mask_value"] = float(size_mask_value)
                rec["size_visible_dims"] = (
                    [name for name in ["width", "height"] if name != mask_size_dim]
                    if partial_size_mask
                    else []
                )
            if args.mask_attr == 'pos':
                rec["mask_pos_dim"] = mask_pos_dim
                rec["pos_mask_value"] = float(pos_mask_value)
                rec["pos_target_transform"] = pos_target_transform
                rec["pos_target_normalization"] = pos_target_normalization
                rec["pos_visible_dims"] = (
                    [name for name in ["left", "top"] if name != mask_pos_dim]
                    if partial_pos_mask
                    else []
                )
            gt_attrs = {}
            pred_attrs = {}
            abs_err_attrs = {}
            for attr_name, attr_pred in preds_by_attr.items():
                if fields[attr_name]['dim'] > 8:
                    continue
                astart, aend = fields[attr_name]['offset']
                attr_gt_vec = X[0, masked_idx, astart:aend].detach().cpu().numpy().astype(float)
                attr_pred_vec = attr_pred[0, masked_idx].detach().cpu().numpy().astype(float)
                if (
                    attr_name == 'pos'
                    and (
                        partial_pos_mask
                        or pos_target_transform != 'coordinate'
                        or pos_target_normalization != 'fixed'
                    )
                ):
                    size_vec = size[0, masked_idx].detach().cpu().numpy().astype(float)
                    attr_pred_vec = convert_pos_prediction_for_display(
                        attr_pred_vec,
                        size_vec,
                        pos_mask_dim_index if partial_pos_mask else None,
                        pos_target_transform,
                        pos_target_normalization,
                        canvas_size_vec,
                    )
                gt_attrs[attr_name] = attr_gt_vec.tolist()
                pred_attrs[attr_name] = attr_pred_vec.tolist()
                abs_err_attrs[attr_name] = np.abs(attr_pred_vec - attr_gt_vec).tolist()
            if gt_attrs:
                rec["gt_attrs"] = gt_attrs
                rec["pred_attrs"] = pred_attrs
                rec["abs_err_attrs"] = abs_err_attrs

            if pred is not None and fields[args.mask_attr]['dim'] <= 8:
                astart, aend = fields[args.mask_attr]['offset']
                gt_vec = X[0, masked_idx, astart:aend].detach().cpu().numpy().astype(float)
                pred_vec = pred[0, masked_idx].detach().cpu().numpy().astype(float)
                display_pred_for_error = pred_vec
                if (
                    args.mask_attr == 'pos'
                    and (
                        partial_pos_mask
                        or pos_target_transform != 'coordinate'
                        or pos_target_normalization != 'fixed'
                    )
                ):
                    size_vec = size[0, masked_idx].detach().cpu().numpy().astype(float)
                    display_pred_for_error = convert_pos_prediction_for_display(
                        pred_vec,
                        size_vec,
                        pos_mask_dim_index if partial_pos_mask else None,
                        pos_target_transform,
                        pos_target_normalization,
                        canvas_size_vec,
                    )
                rec["gt"] = gt_vec.tolist()
                rec["pred"] = display_pred_for_error.tolist()
                if (
                    args.mask_attr == 'pos'
                    and (
                        pos_target_transform != 'coordinate'
                        or pos_target_normalization != 'fixed'
                    )
                ):
                    rec["pred_raw"] = pred_vec.tolist()
                if (
                    args.mask_attr == 'pos'
                    and (
                        partial_pos_mask
                        or pos_target_transform != 'coordinate'
                        or pos_target_normalization != 'fixed'
                    )
                ):
                    display_pred = display_pred_for_error.copy()
                    if partial_pos_mask:
                        visible_index = 1 - pos_mask_dim_index
                        display_pred[visible_index] = gt_vec[visible_index]
                    rec["pred_display"] = display_pred.tolist()
                    abs_err = np.zeros_like(display_pred_for_error)
                    if partial_pos_mask:
                        abs_err[pos_mask_dim_index] = abs(
                            display_pred_for_error[pos_mask_dim_index]
                            - gt_vec[pos_mask_dim_index]
                        )
                    else:
                        abs_err = np.abs(display_pred_for_error - gt_vec)
                    rec["abs_err"] = abs_err.tolist()
                elif partial_size_mask and args.mask_attr == 'size':
                    display_pred = pred_vec.copy()
                    visible_index = 1 - size_mask_dim_index
                    display_pred[visible_index] = gt_vec[visible_index]
                    rec["pred_display"] = display_pred.tolist()
                    abs_err = np.zeros_like(pred_vec)
                    abs_err[size_mask_dim_index] = abs(pred_vec[size_mask_dim_index] - gt_vec[size_mask_dim_index])
                    rec["abs_err"] = abs_err.tolist()
                else:
                    rec["abs_err"] = np.abs(pred_vec - gt_vec).tolist()
            records.append(rec)
        return records

    with open(out_path, 'w', encoding='utf-8') as fout:
        for i in poster_indices:
            # load single poster
            X = torch.from_numpy(np.array(X_all[i : i + 1])).float().to(device)  # (1, S, F)
            M = torch.from_numpy(np.array(M_all[i : i + 1])).to(device)
            FONT = torch.from_numpy(np.array(FONT_all[i : i + 1])).long().to(device)
            TYPE = torch.from_numpy(np.array(TYPE_all[i : i + 1])).long().to(device)

            img = X[:, :, fields['image']['offset'][0] : fields['image']['offset'][1]]
            text_render = (
                X[:, :, fields['text_render']['offset'][0] : fields['text_render']['offset'][1]]
                if 'text_render' in fields
                else None
            )
            text = X[:, :, fields['text']['offset'][0] : fields['text']['offset'][1]]
            pos = X[:, :, fields['pos']['offset'][0] : fields['pos']['offset'][1]]
            size = X[:, :, fields['size']['offset'][0] : fields['size']['offset'][1]]
            angle = X[:, :, fields['angle']['offset'][0] : fields['angle']['offset'][1]]
            opacity = X[:, :, fields['opacity']['offset'][0] : fields['opacity']['offset'][1]]

            valid_mask = (M == 1)
            if args.mask_attr in ('text', 'font'):
                present_mask = (FONT != 0)
            elif args.mask_attr == 'pos' and mask_gate_font:
                present_mask = (FONT != 0)
            elif args.mask_attr == 'size' and not args.allow_non_text_size:
                present_mask = (FONT != 0)
            else:
                present_mask = torch.ones_like(valid_mask)

            valid_idxs = torch.nonzero(valid_mask[0] & present_mask[0], as_tuple=False).view(-1)
            if valid_idxs.numel() == 0:
                fout.write(json.dumps([]) + "\n")
                continue
            records = []
            attributes = (img, text_render, text, pos, size, angle, opacity)
            if args.all_text_targets:
                for target_idx in valid_idxs:
                    sampled = torch.zeros((1, S), dtype=torch.bool, device=device)
                    sampled[0, int(target_idx.item())] = True
                    records.extend(
                        evaluate_sampled(
                            i, X, FONT, TYPE, valid_mask, sampled, attributes
                        )
                    )
            else:
                g = torch.Generator(device=device)
                g.manual_seed(int(args.seed) + i)
                perm = torch.randperm(valid_idxs.numel(), generator=g, device=device)
                k = min(int(args.mask_count), int(valid_idxs.numel()))
                sampled = torch.zeros((1, S), dtype=torch.bool, device=device)
                sampled[0, valid_idxs[perm[:k]]] = True
                records.extend(
                    evaluate_sampled(i, X, FONT, TYPE, valid_mask, sampled, attributes)
                )
            fout.write(json.dumps(records) + "\n")

    print('Wrote attention rollout to', out_path)


if __name__ == '__main__':
    main()

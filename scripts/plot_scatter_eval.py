#!/usr/bin/env python3
"""Plot GT vs predicted scatter for a masked attribute across a split.

This script samples masked slots (exact-K per poster) the same way as
`compute_mse_test.py`, collects ground-truth and predicted vectors for the
requested attribute, and saves a PNG scatter where x=gt and y=pred.

Example:
  conda activate test
  python3 scripts/plot_scatter_eval.py --model-ckpt checkpoints/best_epoch.pth \
      --split test --mask-attr size --mask-count 1 --seed 123 --batch-size 64 \
      --device cpu --out-file eval_size_scatter.png
"""
import argparse
import json
import csv
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import numpy as np
    import torch
except Exception as e:
    print('Missing dependency for plotting:', e)
    print('Run this in the environment used for training (conda activate test)')
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
except Exception:
    print('matplotlib is required for plotting. Install it in your env: pip install matplotlib')
    sys.exit(1)

from models.heads import (
    apply_size_output_activation,
    load_decoder_state,
    make_decoder,
    size_output_config_from_checkpoint,
)
from models.one_stage_transformer import architecture_from_checkpoint, build_stages


def normalize_poster_id(value):
    if value is None:
        return ''
    value = str(value)
    for ch in ('"', "'", '(', ')', ','):
        value = value.replace(ch, '')
    return value.strip()


def load_poster_ids(index_path):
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
            poster_ids.append(normalize_poster_id(row[0]) if row else '')
    return poster_ids


def source_split_name(split):
    if not split:
        return None
    return split.split('_', 1)[0]


def load_canvas_sizes(base_dir, split, expected_count, coord_scale=1000.0):
    if not split:
        raise ValueError('Canvas-normalized position evaluation requires a named --split')
    index_path = os.path.join(base_dir, f'poster_input_{split}_index.csv')
    if not os.path.exists(index_path):
        raise FileNotFoundError(f'Canvas-normalized position evaluation requires poster index file: {index_path}')
    poster_ids = load_poster_ids(index_path)
    if len(poster_ids) != expected_count:
        raise ValueError(
            f'Poster index count mismatch for {split}: {len(poster_ids)} ids vs {expected_count} inputs'
        )
    csv_path = os.path.join(base_dir, f'crello_{source_split_name(split)}.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'Canvas-normalized position evaluation requires poster metadata file: {csv_path}')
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model-ckpt', required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--base-dir', default='data/crello')
    p.add_argument('--mask-count', type=int, default=1)
    p.add_argument('--mask-attr', type=str, default='size')
    p.add_argument(
        '--mask-size-dim',
        choices=['auto', 'both', 'width', 'height'],
        default='auto',
        help='For size models, optionally mask only one size dimension; auto reads the checkpoint args/task metadata',
    )
    p.add_argument(
        '--size-mask-value',
        type=float,
        default=None,
        help='Sentinel for partial size masking; default reads checkpoint args or uses -1.0',
    )
    p.add_argument(
        '--mask-pos-dim',
        choices=['auto', 'both', 'left', 'top'],
        default='auto',
        help='For position models, optionally mask only one position dimension; auto reads the checkpoint args/task metadata',
    )
    p.add_argument(
        '--pos-mask-value',
        type=float,
        default=None,
        help='Sentinel for partial position masking; default reads checkpoint args or uses -1.0',
    )
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--device', default='cpu')
    p.add_argument('--out-file', default='eval_scatter.png')
    p.add_argument('--mask-gate-font', action='store_true', help='Gate masking for font-linked attributes (e.g. size) to slots where FONT != 0')
    p.add_argument(
        '--context-mask-attrs',
        default='auto',
        help='Comma-separated attributes to hide for the sampled target slot; auto uses checkpoint --mask-attrs when possible',
    )
    p.add_argument('--all-text-targets', action='store_true', help='Evaluate every text slot separately, keeping all other slots visible')
    p.add_argument('--plain-out-file', default=None, help='Optional path to save a plain scatter (no metrics)')
    p.add_argument('--save-csv', default=None, help='Path to save GT/Pred CSV (optional)')
    p.add_argument('--max-points', type=int, default=5000, help='Maximum number of points to plot')
    p.add_argument('--no-plot', action='store_true', help='If set, do not generate PNG plots; only write CSV')
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    ckpt = torch.load(args.model_ckpt, map_location='cpu')
    tokenizer_order = ckpt.get('tokenizer_order', ['image','text','pos','size','angle','opacity','font'])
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
    size_dim_index = {'width': 0, 'height': 1}.get(mask_size_dim)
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
    pos_dim_index = {'left': 0, 'top': 1}.get(mask_pos_dim)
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

    X_all = np.load(Xp, mmap_mode='r')
    M_all = np.load(Mp, mmap_mode='r')
    FONT_all = np.load(Fp, mmap_mode='r')
    TYPE_all = np.load(Tp, mmap_mode='r')
    with open(Sp, 'r') as f:
        schema = json.load(f)
    fields = {f['name']: f for f in schema['fields']}
    S = X_all.shape[1]
    canvas_sizes_all = None
    if pos_target_normalization == 'canvas':
        coord_scale = float(ckpt_args.get('coord_scale') or ckpt_task.get('coord_scale') or 1000.0)
        canvas_sizes_all = load_canvas_sizes(
            base,
            args.split,
            X_all.shape[0],
            coord_scale=coord_scale,
        )

    # model components (dims match training defaults)
    d_attr = 128
    D_elem = 256
    num_fonts = schema.get('font', {}).get('num_fonts', int(FONT_all.max() + 1))
    # if checkpoint contains a tokenizer.font_emb.weight, prefer that size
    if 'attr_stage' in ckpt and 'tokenizer.font_emb.weight' in ckpt['attr_stage']:
        try:
            num_fonts = int(ckpt['attr_stage']['tokenizer.font_emb.weight'].shape[0])
        except Exception:
            pass
    num_roles = schema.get('type', {}).get('num_types', int(TYPE_all.max() + 1))
    architecture, one_stage_layers = architecture_from_checkpoint(ckpt)
    attr_stage, elem_stage = build_stages(
        architecture,
        img_dim=fields['image']['dim'],
        text_render_dim=fields.get('text_render', {}).get('dim', 0),
        txt_dim=fields['text']['dim'],
        aspect_dim=1 if use_aspect_ratio else 0,
        d_attr=d_attr,
        D_elem=D_elem,
        num_fonts=num_fonts,
        num_roles=num_roles,
        max_slots=S,
        num_attributes=len(tokenizer_order),
        one_stage_layers=one_stage_layers,
    )

    attr_stage.load_state_dict(ckpt['attr_stage'])
    elem_stage.load_state_dict(ckpt['elem_stage'])
    attr_stage.to(device).eval()
    elem_stage.to(device).eval()

    # create decoder for the one attribute we care about
    name = args.mask_attr
    if name not in fields:
        raise ValueError(f"Unknown attribute '{name}' in schema")
    if partial_size_mask and name != 'size':
        raise ValueError('--mask-size-dim width/height only applies when --mask-attr size')
    if partial_pos_mask and name != 'pos':
        raise ValueError('--mask-pos-dim left/top only applies when --mask-attr pos')
    cont_dim = fields[name]['dim']
    decoder = make_decoder(D_elem, cont_dim)
    if 'decoders' not in ckpt or name not in ckpt['decoders']:
        raise KeyError(f"Checkpoint has no decoder for attribute '{name}'")
    load_decoder_state(decoder, ckpt['decoders'][name])
    decoder.to(device).eval()

    N = X_all.shape[0]
    bs = args.batch_size

    gt_list = []
    pred_list = []
    meta_list = []

    target_pairs = None
    if args.all_text_targets:
        if name not in ('pos', 'size'):
            raise ValueError('--all-text-targets currently supports --mask-attr pos or size')
        target_pairs = np.argwhere((np.asarray(M_all) == 1) & (np.asarray(FONT_all) != 0))
        iteration_count = len(target_pairs)
        print(f'Evaluating all {iteration_count} text targets separately')
    else:
        iteration_count = N

    for i in range(0, iteration_count, bs):
        explicit_target_slots = None
        if target_pairs is not None:
            pair_batch = target_pairs[i : i + bs]
            batch_idx = pair_batch[:, 0].astype(int).tolist()
            explicit_target_slots = pair_batch[:, 1].astype(int)
        else:
            batch_idx = list(range(i, min(i+bs, N)))
        Xb = torch.from_numpy(np.array(X_all[batch_idx])).float().to(device)
        MASKb = torch.from_numpy(np.array(M_all[batch_idx])).to(device)
        FONTb = torch.from_numpy(np.array(FONT_all[batch_idx])).long().to(device)
        TYPEb = torch.from_numpy(np.array(TYPE_all[batch_idx])).long().to(device)

        img = Xb[:, :, fields['image']['offset'][0] : fields['image']['offset'][1]]
        text_render = (
            Xb[:, :, fields['text_render']['offset'][0] : fields['text_render']['offset'][1]]
            if 'text_render' in fields
            else None
        )
        text = Xb[:, :, fields['text']['offset'][0] : fields['text']['offset'][1]]
        pos = Xb[:, :, fields['pos']['offset'][0] : fields['pos']['offset'][1]]
        size = Xb[:, :, fields['size']['offset'][0] : fields['size']['offset'][1]]
        angle = Xb[:, :, fields['angle']['offset'][0] : fields['angle']['offset'][1]]
        opacity = Xb[:, :, fields['opacity']['offset'][0] : fields['opacity']['offset'][1]]

        valid_mask = (MASKb == 1)
        if name in ('text', 'font'):
            present_mask = (FONTb != 0)
        elif mask_gate_font and name in ('pos', 'size'):
            present_mask = (FONTb != 0)
        else:
            present_mask = torch.ones_like(valid_mask)

        # exact-K sampling
        k = int(args.mask_count)
        sampled = torch.zeros((len(batch_idx), S), dtype=torch.bool, device=device)
        if explicit_target_slots is not None:
            sampled[
                torch.arange(len(batch_idx), device=device),
                torch.as_tensor(explicit_target_slots, device=device),
            ] = True
        else:
            for mbi in range(len(batch_idx)):
                valid_idxs = torch.nonzero(valid_mask[mbi] & present_mask[mbi], as_tuple=False).view(-1)
                n_valid = valid_idxs.numel()
                if n_valid == 0:
                    continue
                choose_k = min(k, int(n_valid))
                g = torch.Generator(device=device)
                g.manual_seed(int(args.seed) + i + mbi)
                perm = torch.randperm(n_valid, generator=g, device=device)
                sel = valid_idxs[perm[:choose_k]]
                sampled[mbi, sel] = True

        slot_attr_mask = torch.zeros((len(batch_idx), S, len(tokenizer_order)), dtype=torch.bool, device=device)
        masked_attr_id = torch.zeros((len(batch_idx), S), dtype=torch.long, device=device)
        for attr_name in context_mask_attrs:
            tok_idx = tokenizer_order.index(attr_name)
            if not (
                (partial_size_mask and attr_name == 'size')
                or (partial_pos_mask and attr_name == 'pos')
            ):
                slot_attr_mask[:, :, tok_idx] = sampled
            masked_attr_id[sampled] = tok_idx + 1
        input_mask = valid_mask.clone()
        input_mask[sampled] = 0

        pos_input = pos
        size_input = size
        elem_mask_attr_mask = slot_attr_mask
        if partial_pos_mask and name == 'pos':
            elem_mask_attr_mask = slot_attr_mask.clone()
            pos_input = pos.clone()
            elem_mask_attr_mask[:, :, tokenizer_order.index('pos')] |= sampled
            selected_dim = pos_input[:, :, pos_dim_index]
            pos_input[:, :, pos_dim_index] = torch.where(
                sampled,
                torch.full_like(selected_dim, float(pos_mask_value)),
                selected_dim,
            )
        if partial_size_mask and name == 'size':
            elem_mask_attr_mask = slot_attr_mask.clone()
            size_input = size.clone()
            elem_mask_attr_mask[:, :, tokenizer_order.index('size')] |= sampled
            selected_dim = size_input[:, :, size_dim_index]
            size_input[:, :, size_dim_index] = torch.where(
                sampled,
                torch.full_like(selected_dim, float(size_mask_value)),
                selected_dim,
            )
        aspect = (
            compute_aspect_ratio(size, aspect_ratio_transform)
            if use_aspect_ratio
            else None
        )

        with torch.no_grad():
            elem_emb = attr_stage(
                img,
                text,
                pos_input,
                size_input,
                angle,
                opacity,
                FONTb,
                text_render=text_render,
                aspect=aspect,
                slot_attr_mask=slot_attr_mask,
            )
            ctx = elem_stage(
                elem_emb,
                role_idx=TYPEb,
                mask=input_mask,
                masked_attr_id=masked_attr_id,
                masked_attr_mask=elem_mask_attr_mask,
            )
            preds = decoder(ctx)
            if name == 'size':
                preds = apply_size_output_activation(preds, size_output_config)

        for mbi, bi in enumerate(batch_idx):
            for s in range(S):
                if not sampled[mbi, s]:
                    continue
                astart, aend = fields[name]['offset']
                gt_vec = X_all[bi, s, astart:aend].astype(np.float32)
                if np.all(gt_vec == 0):
                    continue
                pred_vec = preds[mbi, s].cpu().numpy().astype(np.float32)
                if (
                    name == 'pos'
                    and (
                        partial_pos_mask
                        or pos_target_transform != 'coordinate'
                        or pos_target_normalization != 'fixed'
                    )
                ):
                    size_start, size_end = fields['size']['offset']
                    size_vec = X_all[bi, s, size_start:size_end].astype(np.float32)
                    canvas_size_vec = (
                        canvas_sizes_all[bi]
                        if canvas_sizes_all is not None
                        else None
                    )
                    pred_vec = convert_pos_prediction_for_display(
                        pred_vec,
                        size_vec,
                        pos_dim_index if partial_pos_mask else None,
                        pos_target_transform,
                        pos_target_normalization,
                        canvas_size_vec,
                    )
                gt_list.append(gt_vec)
                pred_list.append(pred_vec)
                # store poster index (bi) and slot index (s) to trace back
                meta_list.append((bi, s))

        # cap points to max_points for plotting speed
        if target_pairs is None and args.max_points > 0 and len(gt_list) >= args.max_points:
            break

    if len(gt_list) == 0:
        print('No points collected for plotting (no masked positions matched).')
        return

    gt_arr = np.vstack(gt_list)
    pred_arr = np.vstack(pred_list)
    meta_arr = np.array(meta_list, dtype=int)

    # optionally save CSV with poster_idx, slot_idx, gt_*, pred_*, abs_err_*
    if args.save_csv:
        csv_path = args.save_csv
        # load poster index -> poster_id mapping (poster_input_<split>_index.csv)
        idx_csv = Path(base) / f'poster_input_{args.split}_index.csv'
        def _norm_pid(s):
            if s is None:
                return ''
            s = str(s)
            # remove common wrapper characters anywhere in the string
            for ch in ('"', "'", '(', ')', ','):
                s = s.replace(ch, '')
            return s.strip()

        poster_idx_to_id = {}
        if idx_csv.exists():
            with idx_csv.open() as f:
                r = csv.reader(f)
                try:
                    hdr = next(r)
                except StopIteration:
                    hdr = []
                for i, row in enumerate(r):
                    if len(row) >= 1:
                        pid = _norm_pid(row[0])
                        poster_idx_to_id[i] = pid
        # load crello elements CSV to map poster_id -> canvas sizes (first occurrence)
        source_split = args.split.split('_', 1)[0]
        metadata_candidates = [
            Path(base) / f'crello_{source_split}_elements_per_image.csv',
            Path(base) / f'crello_{source_split}_elements.csv',
        ]
        crello_elements = next((path for path in metadata_candidates if path.exists()), None)
        poster_canvas = {}
        if crello_elements is not None:
            with crello_elements.open() as f:
                r = csv.reader(f)
                hdr = next(r)
                # find columns
                col_idx = {c: j for j,c in enumerate(hdr)}
                w_col = None
                h_col = None
                pid_col = None
                for colname in col_idx:
                    if colname.strip() == 'canvas_width':
                        w_col = col_idx[colname]
                    if colname.strip() == 'canvas_height':
                        h_col = col_idx[colname]
                    if colname.strip() == 'poster_id':
                        pid_col = col_idx[colname]
                if pid_col is not None and w_col is not None and h_col is not None:
                    for row in r:
                        try:
                            pid = _norm_pid(row[pid_col])
                            if pid and pid not in poster_canvas:
                                poster_canvas[pid] = (float(row[w_col]), float(row[h_col]))
                        except Exception:
                            continue
        with open(csv_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            # header
            dim = gt_arr.shape[1]
            # include slot positional attribute dims (pos_*) and number of text elements on the poster
            pos_start, pos_end = fields['pos']['offset']
            pos_dim = pos_end - pos_start
            header = ['poster_idx', 'poster_id', 'slot_idx']
            for p in range(pos_dim):
                header.append(f'slot_pos_{p}')
            # midpoint columns and canvas dims
            header += ['midpoint_x', 'midpoint_y', 'canvas_width', 'canvas_height']
            header.append('n_text_elements')
            for d in range(dim):
                header.append(f'gt_{d}')
            for d in range(dim):
                header.append(f'pred_{d}')
            for d in range(dim):
                header.append(f'abs_err_{d}')
            writer.writerow(header)
            for i in range(len(gt_arr)):
                bi = int(meta_arr[i,0])
                s = int(meta_arr[i,1])
                pid = poster_idx_to_id.get(bi, '')
                row = [bi, pid, s]
                # slot position vector from the full X_all array for this slot
                pos_vec = X_all[bi, s, pos_start:pos_end].astype(np.float32)
                for v in pos_vec.tolist():
                    row.append(float(v))
                # midpoint using GT position and size (scale by 1000).
                size_start, size_end = fields['size']['offset']
                size_vec = X_all[bi, s, size_start:size_end].astype(np.float32)
                if pos_vec.shape[0] >= 2 and size_vec.shape[0] >= 2:
                    left = float(pos_vec[0])
                    top = float(pos_vec[1])
                    width = float(size_vec[0])
                    height = float(size_vec[1])
                    mx = (left + 0.5 * width) * 1000.0
                    my = (top + 0.5 * height) * 1000.0
                else:
                    mx = ''
                    my = ''
                row += [mx, my]
                # canvas sizes
                cw, ch = ('', '')
                if pid and pid in poster_canvas:
                    try:
                        cw, ch = poster_canvas[pid]
                    except Exception:
                        cw, ch = ('', '')
                row += [cw, ch]
                # number of text elements in this poster (FONT != 0)
                n_text = int((FONT_all[bi] != 0).sum())
                row.append(n_text)
                row += [float(x) for x in gt_arr[i].tolist()]
                row += [float(x) for x in pred_arr[i].tolist()]
                abs_err = np.abs(pred_arr[i] - gt_arr[i])
                row += [float(x) for x in abs_err.tolist()]
                writer.writerow(row)
        print('Saved CSV to', csv_path)

    if args.no_plot:
        return

    # if multidimensional, plot first dim and warn
    if gt_arr.shape[1] > 1:
        print('Warning: attribute has multiple dimensions; plotting first dimension only.')

    x = gt_arr[:, 0]
    y = pred_arr[:, 0]

    # prepare simple stats used by plotting
    n = len(x)

    # optionally save a plain scatter (no metrics)
    if args.plain_out_file:
        plt.figure(figsize=(6, 6))
        if n > 2000:
            hb = plt.hexbin(x, y, gridsize=100, cmap='Blues', mincnt=1)
            plt.colorbar(hb, label='counts')
        else:
            plt.scatter(x, y, s=6, alpha=0.7)
        plt.plot([min(x.min(), y.min()) - 0.02, max(x.max(), y.max()) + 0.02], [min(x.min(), y.min()) - 0.02, max(x.max(), y.max()) + 0.02], color='red', linewidth=1)
        plt.xlabel('ground-truth')
        plt.ylabel('predicted')
        plt.title(f"Scatter GT vs Pred — {args.mask_attr} (n={n})")
        plt.tight_layout()
        plt.savefig(args.plain_out_file, dpi=200)
        print('Saved plain scatter to', args.plain_out_file)

    # compute simple metrics
    n = len(x)
    diff = y - x
    mse = float((diff ** 2).mean())
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float((diff ** 2).sum())
    ss_tot = float(((x - x.mean()) ** 2).sum())
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float('nan')

    plt.figure(figsize=(6, 6))
    # prefer hexbin when there are many overlapping points
    if n > 2000:
        hb = plt.hexbin(x, y, gridsize=100, cmap='Blues', mincnt=1)
        plt.colorbar(hb, label='counts')
    else:
        plt.scatter(x, y, s=6, alpha=0.7)

    # identity line
    minv = min(x.min(), y.min())
    maxv = max(x.max(), y.max())
    rng = maxv - minv if maxv > minv else maxv if maxv != 0 else 1.0
    plt.plot([minv - 0.02 * rng, maxv + 0.02 * rng], [minv - 0.02 * rng, maxv + 0.02 * rng], color='red', linewidth=1)

    plt.xlabel('ground-truth')
    plt.ylabel('predicted')
    plt.title(f"Scatter GT vs Pred — {args.mask_attr} (n={n})")

    # annotation box with metrics
    textstr = f"n={n}\nRMSE={rmse:.3f}\nMAE={mae:.3f}\nR^2={r2:.3f}"
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    plt.gca().text(0.02, 0.98, textstr, transform=plt.gca().transAxes, fontsize=9,
                   verticalalignment='top', bbox=props)

    plt.tight_layout()
    plt.savefig(args.out_file, dpi=200)
    print('Saved scatter plot to', args.out_file)


if __name__ == '__main__':
    main()

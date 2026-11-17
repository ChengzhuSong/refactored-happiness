"""Training script for the two-stage transformer.

This script supports running over a named split (e.g. --split test) which expects
files like data/crello/poster_input_test_X.npy, etc. If --split is omitted it will
fall back to legacy poster_inputs_*.npy names.
"""

import argparse
import atexit
import csv
import hashlib
import json
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as torch_F
from models.one_stage_transformer import build_stages
from models.heads import apply_size_output_activation, make_decoder


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def load_preprocessing_metadata(base_dir, split):
    metadata = {'variant': split or 'legacy'}
    if not split or '_' not in split:
        return metadata
    source_split, suffix = split.split('_', 1)
    path = os.path.join(base_dir, f'crello_{source_split}_image_embeddings_{suffix}.json')
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            metadata.update(json.load(f))
        metadata['metadata_path'] = os.path.abspath(path)
    return metadata


def normalize_poster_id(value):
    if value is None:
        return ""
    value = str(value)
    for ch in ('"', "'", "(", ")", ","):
        value = value.replace(ch, "")
    return value.strip()


def load_poster_ids(index_path):
    poster_ids = []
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
    """Return canvas width/height per poster row, in model coordinate units."""
    if not split:
        raise ValueError('Canvas-aware position training requires a named --split so poster ids can be mapped')
    index_path = os.path.join(base_dir, f'poster_input_{split}_index.csv')
    if not os.path.exists(index_path):
        raise FileNotFoundError(f'Canvas-aware position training requires poster index file: {index_path}')
    poster_ids = load_poster_ids(index_path)
    if len(poster_ids) != expected_count:
        raise ValueError(
            f'Poster index count mismatch for {split}: {len(poster_ids)} ids vs {expected_count} inputs'
        )
    source_split = source_split_name(split)
    csv_path = os.path.join(base_dir, f'crello_{source_split}.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'Canvas-aware position training requires poster metadata file: {csv_path}')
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


def make_regression_stats(attr_names, fields):
    stats = {}
    for name in attr_names:
        dim = fields[name]['dim']
        stats[name] = {
            'sse': np.zeros(dim, dtype=np.float64),
            'sae': np.zeros(dim, dtype=np.float64),
            'target_sum': np.zeros(dim, dtype=np.float64),
            'target_sq_sum': np.zeros(dim, dtype=np.float64),
            'negative': np.zeros(dim, dtype=np.int64),
            'count': np.zeros(dim, dtype=np.int64),
        }
    return stats


def update_regression_stats(stats, name, prediction, target, mask_slots, dim_indices=None):
    if not mask_slots.any():
        return
    if dim_indices is not None:
        prediction = prediction[..., dim_indices]
        target = target[..., dim_indices]
    selected_prediction = prediction.detach()[mask_slots]
    selected_target = target.detach()[mask_slots]
    difference = selected_prediction - selected_target
    entry = stats[name]
    if dim_indices is None:
        dim_indices = range(entry['sse'].shape[0])
    else:
        dim_indices = list(dim_indices)
    entry['sse'][dim_indices] += difference.square().sum(dim=0).cpu().double().numpy()
    entry['sae'][dim_indices] += difference.abs().sum(dim=0).cpu().double().numpy()
    entry['target_sum'][dim_indices] += selected_target.sum(dim=0).cpu().double().numpy()
    entry['target_sq_sum'][dim_indices] += selected_target.square().sum(dim=0).cpu().double().numpy()
    entry['negative'][dim_indices] += (selected_prediction < 0).sum(dim=0).cpu().numpy()
    entry['count'][dim_indices] += int(selected_prediction.shape[0])


def dimension_labels(name, dimension):
    known = {
        'pos': ['left', 'top'],
        'size': ['width', 'height'],
        'angle': ['angle'],
        'opacity': ['opacity'],
    }
    labels = known.get(name, [])
    return labels if len(labels) == dimension else []


def regression_metrics(stats, prefix):
    metrics = {}
    for name, entry in stats.items():
        counts = entry['count']
        total_count = int(counts.sum())
        if total_count == 0:
            continue
        dimension = len(entry['sse'])
        metrics[f'{prefix}/{name}/mse'] = float(entry['sse'].sum() / total_count)
        metrics[f'{prefix}/{name}/mae'] = float(entry['sae'].sum() / total_count)
        for index, label in enumerate(dimension_labels(name, dimension)):
            count = int(counts[index])
            if count == 0:
                continue
            mse = entry['sse'][index] / count
            mae = entry['sae'][index] / count
            target_ss = entry['target_sq_sum'][index] - entry['target_sum'][index] ** 2 / count
            r2 = 1.0 - entry['sse'][index] / target_ss if target_ss > 0 else float('nan')
            metrics[f'{prefix}/{name}/{label}_mse'] = float(mse)
            metrics[f'{prefix}/{name}/{label}_mae'] = float(mae)
            metrics[f'{prefix}/{name}/{label}_r2'] = float(r2)
            metrics[f'{prefix}/{name}/{label}_negative_rate'] = float(entry['negative'][index] / count)
    return metrics


def reduce_masked_loss(values, mask_slots, example_weights=None):
    selected = values[mask_slots]
    if example_weights is None:
        return selected.mean()
    if selected.numel() != example_weights.numel():
        raise RuntimeError(
            'Target-pair mode expects exactly one masked target per batch row'
        )
    return (selected * example_weights).mean()


def regression_loss_values(prediction, target, loss_name='mse', smooth_l1_beta=0.02):
    if loss_name == 'mse':
        return (prediction - target).pow(2)
    if loss_name == 'smoothl1':
        return torch_F.smooth_l1_loss(
            prediction,
            target,
            reduction='none',
            beta=float(smooth_l1_beta),
        )
    raise ValueError(f'Unknown regression loss: {loss_name}')


def compute_aspect_ratio(size, transform='log', eps=1e-6):
    width = size[..., 0:1].clamp_min(eps)
    height = size[..., 1:2].clamp_min(eps)
    ratio = width / height
    if transform == 'raw':
        return ratio
    if transform != 'log':
        raise ValueError(f'Unknown aspect-ratio transform: {transform}')
    return torch.log(ratio)


def masked_slots_for_attr(
    name,
    tokenizer_order,
    slot_attr_mask,
    masked_attr_id,
    partial_size_mask=False,
    partial_pos_mask=False,
):
    if name not in tokenizer_order:
        return torch.zeros_like(masked_attr_id, dtype=torch.bool)
    tok_idx = tokenizer_order.index(name)
    mask_slots = slot_attr_mask[:, :, tok_idx]
    if partial_size_mask and name == 'size':
        mask_slots = mask_slots | (masked_attr_id == (tok_idx + 1))
    if partial_pos_mask and name == 'pos':
        mask_slots = mask_slots | (masked_attr_id == (tok_idx + 1))
    return mask_slots


def is_font_gated_attr(name):
    return name in ('pos', 'size')


def drop_unplaced_texts(input_mask, target_mask, has_text, generator):
    """Step-by-step text placement (2026-11-13, order experiment): of the m other text slots of each row, keep a
    random number k ~ U{0..m} (texts already placed) and remove the rest from the input (texts not placed yet).
    k is uniform, not per-text coin flips, so "first text, no other text placed" (k = 0) is common in training."""
    others = input_mask.bool() & has_text.bool() & ~target_mask.bool()
    m = others.sum(dim=1)
    k = torch.floor(
        torch.rand(m.shape, device=others.device, generator=generator) * (m + 1).float()
    ).long()
    scores = torch.rand(others.shape, device=others.device, generator=generator)
    scores = scores.masked_fill(~others, 2.0)
    rank = scores.argsort(dim=1).argsort(dim=1)
    unplaced = others & (rank >= k[:, None])
    return input_mask & ~unplaced


def sample_one_slot_per_row(candidate_mask, generator):
    """Sample exactly one True slot from each row that has any candidates."""
    candidate_mask = candidate_mask.bool()
    target_mask = torch.zeros_like(candidate_mask)
    row_has_candidate = candidate_mask.any(dim=1)
    if not row_has_candidate.any():
        return target_mask
    scores = torch.rand(
        candidate_mask.shape,
        device=candidate_mask.device,
        generator=generator,
    )
    scores = scores.masked_fill(~candidate_mask, -1.0)
    sampled_slots = scores.argmax(dim=1)
    rows = torch.arange(candidate_mask.shape[0], device=candidate_mask.device)
    rows = rows[row_has_candidate]
    target_mask[rows, sampled_slots[row_has_candidate]] = True
    return target_mask


def first_slot_per_row(candidate_mask):
    candidate_mask = candidate_mask.bool()
    target_mask = torch.zeros_like(candidate_mask)
    row_has_candidate = candidate_mask.any(dim=1)
    if not row_has_candidate.any():
        return target_mask
    sampled_slots = candidate_mask.float().argmax(dim=1)
    rows = torch.arange(candidate_mask.shape[0], device=candidate_mask.device)
    rows = rows[row_has_candidate]
    target_mask[rows, sampled_slots[row_has_candidate]] = True
    return target_mask


def hash_slot_per_row(candidate_mask, row_keys, seed=0):
    """Deterministically pick one candidate slot per row using a stable hash."""
    candidate_mask = candidate_mask.bool()
    target_mask = torch.zeros_like(candidate_mask)
    if len(row_keys) != candidate_mask.shape[0]:
        raise ValueError('hash_slot_per_row expects one row key per batch row')
    for row_idx, key in enumerate(row_keys):
        valid_slots = torch.nonzero(candidate_mask[row_idx], as_tuple=False).view(-1)
        if valid_slots.numel() == 0:
            continue
        digest = hashlib.blake2b(f'{seed}:{key}'.encode('utf-8'), digest_size=8).digest()
        choice = int.from_bytes(digest, byteorder='little') % int(valid_slots.numel())
        target_mask[row_idx, valid_slots[choice]] = True
    return target_mask


def text_count_bucket(count):
    count = int(count)
    if count <= 1:
        return '1'
    if count == 2:
        return '2'
    if count == 3:
        return '3'
    if count <= 5:
        return '4-5'
    if count <= 10:
        return '6-10'
    return '11+'


def rank_bucket(rank):
    rank = int(rank)
    if rank <= 1:
        return 'largest'
    if rank == 2:
        return '2'
    if rank == 3:
        return '3'
    return 'other'


def x_anchor_bucket(center_x):
    center_x = float(center_x)
    if center_x < 0.4:
        return 'left'
    if center_x <= 0.6:
        return 'center'
    return 'right'


def y_anchor_bucket(center_y):
    center_y = float(center_y)
    if center_y < 1.0 / 3.0:
        return 'upper'
    if center_y < 2.0 / 3.0:
        return 'middle'
    return 'lower'


def build_balanced_text_targets(
    X_all,
    MASK_all,
    FONT_all,
    fields,
    canvas_sizes_all,
    strength=0.5,
    eps=1e-9,
):
    """Return text target pairs and inverse-frequency sampling probabilities."""
    if canvas_sizes_all is None:
        raise ValueError('Balanced text-slot sampling requires canvas sizes')
    pos_start, pos_end = fields['pos']['offset']
    size_start, size_end = fields['size']['offset']
    text_mask = (np.asarray(MASK_all) == 1) & (np.asarray(FONT_all) != 0)
    text_counts = text_mask.sum(axis=1).astype(np.int64)
    posters_with_text = int((text_counts > 0).sum())
    pairs = []
    keys = []

    for poster_idx in np.flatnonzero(text_counts > 0):
        slots = np.flatnonzero(text_mask[poster_idx])
        pos = np.asarray(X_all[poster_idx, slots, pos_start:pos_end], dtype=np.float64)
        size = np.asarray(X_all[poster_idx, slots, size_start:size_end], dtype=np.float64)
        canvas = np.asarray(canvas_sizes_all[poster_idx], dtype=np.float64)
        canvas = np.maximum(canvas, eps)
        center = (pos + 0.5 * size) / canvas
        size_rel = size / canvas
        area = np.clip(size_rel[:, 0], 0.0, None) * np.clip(size_rel[:, 1], 0.0, None)
        order = np.argsort(-area, kind='mergesort')
        ranks = np.empty(len(slots), dtype=np.int64)
        ranks[order] = np.arange(1, len(slots) + 1, dtype=np.int64)
        count_bucket = text_count_bucket(text_counts[poster_idx])
        for local_idx, slot in enumerate(slots):
            key = (
                count_bucket,
                rank_bucket(ranks[local_idx]),
                x_anchor_bucket(center[local_idx, 0]),
                y_anchor_bucket(center[local_idx, 1]),
            )
            pairs.append((int(poster_idx), int(slot)))
            keys.append(key)

    if not pairs:
        raise ValueError('--target-mode balanced-text-slots found no text targets')
    bucket_counts = {}
    for key in keys:
        bucket_counts[key] = bucket_counts.get(key, 0) + 1
    weights = np.asarray(
        [float(bucket_counts[key]) ** (-float(strength)) for key in keys],
        dtype=np.float64,
    )
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError('Balanced target sampling produced invalid weights')
    probabilities = weights / weights.sum()
    return (
        np.asarray(pairs, dtype=np.int64),
        probabilities,
        keys,
        bucket_counts,
        text_counts,
        posters_with_text,
    )


def pos_loss_target(
    pos,
    size,
    dim_index,
    transform,
    normalization='fixed',
    canvas_size=None,
    eps=1e-9,
):
    if dim_index is None:
        target = pos
    else:
        target = pos[..., dim_index]

    if transform == 'coordinate':
        pass
    elif transform == 'center':
        if dim_index is not None:
            raise ValueError('--pos-target-transform center requires --mask-pos-dim both')
        target = pos + 0.5 * size
    elif transform == 'vertical-center':
        if dim_index != 1:
            raise ValueError('--pos-target-transform vertical-center requires --mask-pos-dim top')
        target = pos[..., 1] + 0.5 * size[..., 1]
    else:
        raise ValueError(f'Unknown position target transform: {transform}')

    if normalization == 'fixed':
        return target
    if normalization == 'canvas':
        if canvas_size is None:
            raise ValueError('--pos-target-normalization canvas requires canvas sizes for the batch')
        if dim_index is None:
            canvas_axis = canvas_size.unsqueeze(1).clamp_min(eps)
        else:
            canvas_axis = canvas_size[:, dim_index].unsqueeze(1).clamp_min(eps)
        return target / canvas_axis
    raise ValueError(f'Unknown position target normalization: {normalization}')


def pos_prediction_for_metrics(
    pred_pos,
    size,
    dim_index,
    transform,
    normalization='fixed',
    canvas_size=None,
    eps=1e-9,
):
    coord_pred = pred_pos if dim_index is None else pred_pos[..., dim_index]
    if normalization == 'canvas':
        if canvas_size is None:
            raise ValueError('--pos-target-normalization canvas requires canvas sizes for the batch')
        if dim_index is None:
            canvas_axis = canvas_size.unsqueeze(1).clamp_min(eps)
        else:
            canvas_axis = canvas_size[:, dim_index].unsqueeze(1).clamp_min(eps)
        coord_pred = coord_pred * canvas_axis
    elif normalization != 'fixed':
        raise ValueError(f'Unknown position target normalization: {normalization}')

    if transform == 'coordinate':
        if normalization == 'fixed':
            return pred_pos
        display = pred_pos.clone()
        if dim_index is None:
            display = coord_pred
        else:
            display[..., dim_index] = coord_pred
        return display
    if transform == 'center':
        if dim_index is not None:
            raise ValueError('--pos-target-transform center requires --mask-pos-dim both')
        display = coord_pred - 0.5 * size
        return display
    if transform == 'vertical-center':
        if dim_index != 1:
            raise ValueError('--pos-target-transform vertical-center requires --mask-pos-dim top')
        display = pred_pos.clone()
        display[..., dim_index] = coord_pred - 0.5 * size[..., 1]
        return display
    raise ValueError(f'Unknown position target transform: {transform}')


def compute_out_of_canvas_penalty(
    pred_pos,
    gt_pos,
    size,
    canvas_size,
    valid_mask,
    font_idx,
    mask_slots,
    masked_dim_index,
    threshold=0.0,
    example_weights=None,
    eps=1e-9,
):
    text_mask = valid_mask.bool() & (font_idx != 0)
    target_mask = mask_slots.bool() & text_mask
    if not target_mask.any():
        zero = pred_pos.sum() * 0.0
        metrics = {
            'penalty': 0.0,
            'pred_overflow_ratio': 0.0,
            'gt_overflow_ratio': 0.0,
            'extra_overflow_ratio': 0.0,
            'target_count': 0,
        }
        return zero, metrics

    width = size[..., 0].clamp_min(0.0)
    height = size[..., 1].clamp_min(0.0)
    canvas_w = canvas_size[:, 0].unsqueeze(1)
    canvas_h = canvas_size[:, 1].unsqueeze(1)

    pred_left = pred_pos[..., 0] if masked_dim_index == 0 else gt_pos[..., 0]
    pred_top = pred_pos[..., 1] if masked_dim_index == 1 else gt_pos[..., 1]

    pred_x_overflow = (-pred_left).clamp_min(0.0) + (pred_left + width - canvas_w).clamp_min(0.0)
    pred_y_overflow = (-pred_top).clamp_min(0.0) + (pred_top + height - canvas_h).clamp_min(0.0)
    gt_x_overflow = (-gt_pos[..., 0]).clamp_min(0.0) + (gt_pos[..., 0] + width - canvas_w).clamp_min(0.0)
    gt_y_overflow = (-gt_pos[..., 1]).clamp_min(0.0) + (gt_pos[..., 1] + height - canvas_h).clamp_min(0.0)

    pred_ratio = pred_x_overflow / canvas_w.clamp_min(eps) + pred_y_overflow / canvas_h.clamp_min(eps)
    gt_ratio = gt_x_overflow / canvas_w.clamp_min(eps) + gt_y_overflow / canvas_h.clamp_min(eps)
    extra_ratio = (pred_ratio - gt_ratio).clamp_min(0.0)
    penalty_values = (extra_ratio - float(threshold)).clamp_min(0.0)
    penalty = reduce_masked_loss(penalty_values, target_mask, example_weights)

    selected = target_mask
    metrics = {
        'penalty': float(penalty.detach().item()),
        'pred_overflow_ratio': float(pred_ratio.detach()[selected].mean().item()),
        'gt_overflow_ratio': float(gt_ratio.detach()[selected].mean().item()),
        'extra_overflow_ratio': float(extra_ratio.detach()[selected].mean().item()),
        'target_count': int(selected.sum().item()),
    }
    return penalty, metrics


def compute_text_overlap_penalty(
    pred_pos,
    gt_pos,
    size,
    valid_mask,
    font_idx,
    mask_slots,
    masked_dim_index,
    threshold=0.0,
    example_weights=None,
    eps=1e-9,
):
    """Penalize predicted text-box overlap that is larger than GT overlap.

    Coordinates use the model's normalized representation, so widths/heights
    are already divided by the same scale as positions. The penalty is a
    target-area ratio, averaged over masked text targets.
    """
    text_mask = valid_mask.bool() & (font_idx != 0)
    target_mask = mask_slots.bool() & text_mask
    if not target_mask.any():
        zero = pred_pos.sum() * 0.0
        metrics = {
            'penalty': 0.0,
            'pred_overlap_ratio': 0.0,
            'gt_overlap_ratio': 0.0,
            'extra_overlap_ratio': 0.0,
            'target_count': 0,
        }
        return zero, metrics

    width = size[..., 0].clamp_min(0.0)
    height = size[..., 1].clamp_min(0.0)

    pred_left = pred_pos[..., 0] if masked_dim_index == 0 else gt_pos[..., 0]
    pred_top = pred_pos[..., 1] if masked_dim_index == 1 else gt_pos[..., 1]

    pred_l = pred_left.unsqueeze(2)
    pred_t = pred_top.unsqueeze(2)
    pred_r = pred_l + width.unsqueeze(2)
    pred_b = pred_t + height.unsqueeze(2)

    gt_l = gt_pos[..., 0].unsqueeze(2)
    gt_t = gt_pos[..., 1].unsqueeze(2)
    gt_r = gt_l + width.unsqueeze(2)
    gt_b = gt_t + height.unsqueeze(2)

    other_l = gt_pos[..., 0].unsqueeze(1)
    other_t = gt_pos[..., 1].unsqueeze(1)
    other_r = other_l + width.unsqueeze(1)
    other_b = other_t + height.unsqueeze(1)

    pred_inter_w = (torch.minimum(pred_r, other_r) - torch.maximum(pred_l, other_l)).clamp_min(0.0)
    pred_inter_h = (torch.minimum(pred_b, other_b) - torch.maximum(pred_t, other_t)).clamp_min(0.0)
    gt_inter_w = (torch.minimum(gt_r, other_r) - torch.maximum(gt_l, other_l)).clamp_min(0.0)
    gt_inter_h = (torch.minimum(gt_b, other_b) - torch.maximum(gt_t, other_t)).clamp_min(0.0)

    pred_area = pred_inter_w * pred_inter_h
    gt_area = gt_inter_w * gt_inter_h

    B, S = target_mask.shape
    not_self = ~torch.eye(S, dtype=torch.bool, device=target_mask.device).unsqueeze(0)
    pair_mask = target_mask.unsqueeze(2) & text_mask.unsqueeze(1) & not_self
    pred_area = pred_area.masked_fill(~pair_mask, 0.0)
    gt_area = gt_area.masked_fill(~pair_mask, 0.0)

    target_area = (width * height).clamp_min(eps)
    pred_ratio = pred_area.sum(dim=-1) / target_area
    gt_ratio = gt_area.sum(dim=-1) / target_area
    extra_ratio = (pred_area - gt_area).clamp_min(0.0).sum(dim=-1) / target_area
    penalty_values = (extra_ratio - float(threshold)).clamp_min(0.0)
    penalty = reduce_masked_loss(penalty_values, target_mask, example_weights)

    selected = target_mask
    metrics = {
        'penalty': float(penalty.detach().item()),
        'pred_overlap_ratio': float(pred_ratio.detach()[selected].mean().item()),
        'gt_overlap_ratio': float(gt_ratio.detach()[selected].mean().item()),
        'extra_overlap_ratio': float(extra_ratio.detach()[selected].mean().item()),
        'target_count': int(selected.sum().item()),
    }
    return penalty, metrics


def make_overlap_stats():
    return {
        'batches': 0,
        'targets': 0,
        'penalty': 0.0,
        'weighted_loss': 0.0,
        'pred_overlap_ratio': 0.0,
        'gt_overlap_ratio': 0.0,
        'extra_overlap_ratio': 0.0,
    }


def update_overlap_stats(stats, metrics, weight):
    count = int(metrics.get('target_count', 0))
    if count <= 0:
        return
    stats['batches'] += 1
    stats['targets'] += count
    for key in ('penalty', 'pred_overlap_ratio', 'gt_overlap_ratio', 'extra_overlap_ratio'):
        stats[key] += float(metrics[key]) * count
    stats['weighted_loss'] += float(metrics['penalty']) * float(weight) * count


def overlap_stats_to_log(stats, prefix):
    count = int(stats['targets'])
    if count <= 0:
        return {}
    return {
        f'{prefix}/text_overlap/targets': count,
        f'{prefix}/text_overlap/penalty': stats['penalty'] / count,
        f'{prefix}/text_overlap/weighted_loss': stats['weighted_loss'] / count,
        f'{prefix}/text_overlap/pred_overlap_ratio': stats['pred_overlap_ratio'] / count,
        f'{prefix}/text_overlap/gt_overlap_ratio': stats['gt_overlap_ratio'] / count,
        f'{prefix}/text_overlap/extra_overlap_ratio': stats['extra_overlap_ratio'] / count,
    }


def make_canvas_stats():
    return {
        'batches': 0,
        'targets': 0,
        'penalty': 0.0,
        'weighted_loss': 0.0,
        'pred_overflow_ratio': 0.0,
        'gt_overflow_ratio': 0.0,
        'extra_overflow_ratio': 0.0,
    }


def update_canvas_stats(stats, metrics, weight):
    count = int(metrics.get('target_count', 0))
    if count <= 0:
        return
    stats['batches'] += 1
    stats['targets'] += count
    for key in ('penalty', 'pred_overflow_ratio', 'gt_overflow_ratio', 'extra_overflow_ratio'):
        stats[key] += float(metrics[key]) * count
    stats['weighted_loss'] += float(metrics['penalty']) * float(weight) * count


def canvas_stats_to_log(stats, prefix):
    count = int(stats['targets'])
    if count <= 0:
        return {}
    return {
        f'{prefix}/canvas/targets': count,
        f'{prefix}/canvas/penalty': stats['penalty'] / count,
        f'{prefix}/canvas/weighted_loss': stats['weighted_loss'] / count,
        f'{prefix}/canvas/pred_overflow_ratio': stats['pred_overflow_ratio'] / count,
        f'{prefix}/canvas/gt_overflow_ratio': stats['gt_overflow_ratio'] / count,
        f'{prefix}/canvas/extra_overflow_ratio': stats['extra_overflow_ratio'] / count,
    }

parser = argparse.ArgumentParser()
parser.add_argument('--base-dir', default='data/crello', help='Directory containing poster_input files')
parser.add_argument('--split', type=str, default=None, help='Which poster_input split to use, e.g. "test" or "train". If omitted uses legacy poster_inputs_ files')
parser.add_argument('--val-split', type=str, default='validation', help='Which split to use for validation (default: validation).')
parser.add_argument('--epochs', type=int, default=1)
parser.add_argument('--batch-size', type=int, default=32)
parser.add_argument('--lr', type=float, default=2e-4)
parser.add_argument('--mask-prob', type=float, default=0.25)
parser.add_argument('--mask-attrs', type=str, default='text', help='Comma-separated attribute names to mask, or "random" to pick random attr per masked slot, or "all" to mask all token types')
parser.add_argument(
    '--mask-size-dim',
    choices=['both', 'width', 'height'],
    default='both',
    help='When masking size, optionally mask only one size dimension and keep the other visible',
)
parser.add_argument(
    '--size-mask-value',
    type=float,
    default=-1.0,
    help='Sentinel value inserted for a partially masked size dimension',
)
parser.add_argument(
    '--mask-pos-dim',
    choices=['both', 'left', 'top'],
    default='both',
    help='When masking position, optionally mask only one position dimension and keep the other visible',
)
parser.add_argument(
    '--pos-mask-value',
    type=float,
    default=-1.0,
    help='Sentinel value inserted for a partially masked position dimension',
)
parser.add_argument(
    '--pos-target-transform',
    choices=['coordinate', 'vertical-center', 'center'],
    default='coordinate',
    help='Train position prediction against top-left coordinate, partial vertical center, or full box center',
)
parser.add_argument(
    '--pos-target-normalization',
    choices=['fixed', 'canvas'],
    default='fixed',
    help='Train position targets in fixed coordinate units or normalized by canvas width/height',
)
parser.add_argument(
    '--regression-loss',
    choices=['mse', 'smoothl1'],
    default='mse',
    help='Loss for continuous attributes. Use smoothl1 for robust top/position training.',
)
parser.add_argument(
    '--smoothl1-beta',
    type=float,
    default=0.02,
    help='Beta parameter for --regression-loss smoothl1, in model coordinate units',
)
parser.add_argument(
    '--overlap-loss-weight',
    type=float,
    default=0.0,
    help='Add a soft text-text collision loss for partial position prediction. 0 disables it.',
)
parser.add_argument(
    '--overlap-loss-threshold',
    type=float,
    default=0.0,
    help='Ignore extra predicted overlap below this target-area ratio before applying overlap loss',
)
parser.add_argument(
    '--canvas-loss-weight',
    type=float,
    default=0.0,
    help='Add a soft out-of-canvas loss for partial position prediction. 0 disables it.',
)
parser.add_argument(
    '--canvas-loss-threshold',
    type=float,
    default=0.0,
    help='Ignore extra out-of-canvas overflow below this ratio before applying canvas loss',
)
parser.add_argument(
    '--coord-scale',
    type=float,
    default=1000.0,
    help='Scale used to normalize pixel coordinates in poster_input tensors',
)
parser.add_argument(
    '--use-aspect-ratio',
    action='store_true',
    help='Add a derived visible aspect-ratio token computed from GT width/height',
)
parser.add_argument(
    '--aspect-ratio-transform',
    choices=['log', 'raw'],
    default='log',
    help='Representation for the visible aspect-ratio token (default: log(width/height))',
)
parser.add_argument(
    '--size-output-activation',
    choices=['none', 'softplus', 'sigmoid', 'exp'],
    default='none',
    help='Optional transform applied to size decoder outputs to keep width/height positive',
)
parser.add_argument(
    '--size-output-scale',
    type=float,
    default=1.0,
    help='Scale used by positive size output activations',
)
parser.add_argument(
    '--size-output-eps',
    type=float,
    default=1e-6,
    help='Small positive offset added after positive size output activations',
)
parser.add_argument(
    '--target-mode',
    choices=['random-mask', 'one-text-slot', 'all-text-slots', 'balanced-text-slots'],
    default='random-mask',
    help=(
        'random-mask samples slots by --mask-prob; one-text-slot samples exactly '
        'one text target per poster visit; all-text-slots expands to one example per text slot; '
        'balanced-text-slots samples text target pairs with inverse-frequency bucket weights'
    ),
)
parser.add_argument(
    '--balanced-sampling-strength',
    type=float,
    default=0.5,
    help='For --target-mode balanced-text-slots, use weight=count^(-strength); 0.5 is inverse sqrt',
)
parser.add_argument(
    '--val-one-text-selection',
    choices=['random', 'first', 'hash-random'],
    default='random',
    help='For --target-mode one-text-slot/balanced-text-slots, choose validation target randomly, first text slot, or a fixed hash-random text slot per poster',
)
parser.add_argument('--poster-balanced', action='store_true', help='In all-text-slots mode, give every poster equal total loss weight')
parser.add_argument('--device', type=str, default=None)
parser.add_argument('--use-wandb', action='store_true', help='Log metrics to Weights & Biases if installed')
parser.add_argument('--wandb-project', default='poster-element-relations')
parser.add_argument('--wandb-entity', default=None)
parser.add_argument('--wandb-run-name', default=None)
parser.add_argument('--wandb-group', default=None)
parser.add_argument('--wandb-tags', default='', help='Comma-separated W&B tags')
parser.add_argument('--wandb-mode', choices=['online', 'offline', 'disabled'], default='online')
parser.add_argument('--wandb-dir', default='wandb', help='Local directory for W&B run files')
parser.add_argument('--wandb-log-every', type=int, default=10, help='Log batch metrics every N optimizer steps')
parser.add_argument('--wandb-log-model', action=argparse.BooleanOptionalAction, default=True, help='Upload the final best checkpoint as one W&B artifact')
parser.add_argument('--debug-masks', action='store_true', help='Print per-batch mask/debug counts')
parser.add_argument('--record-mse', action='store_true', help='Accumulate per-attribute SSE/counts during train/val and save MSEs to checkpoint')
parser.add_argument('--mask-gate-font', action='store_true', help='Gate masking of size (and other font-linked attrs) to slots where FONT != 0')
parser.add_argument('--patience', type=int, default=50, help='Early stopping patience on validation loss (epochs)')
parser.add_argument('--save-dir', type=str, default='checkpoints', help='Directory to save best model checkpoints')
parser.add_argument('--seed', type=int, default=42)
parser.add_argument(
    '--drop-text-render',
    action='store_true',
    help='Ignore the text_render field even if the input has it (no rendered-text embedding token)',
)
parser.add_argument(
    '--patch-features',
    default=None,
    help='Spatial image tokens: name of data/crello/patches_<source split>_<NAME>.npy (rows aligned with the poster '
    'inputs, shape (N, cells, dim); e.g. baselayers_dinov2s from scripts/build_base_layer_patches.py)',
)
parser.add_argument(
    '--other-texts',
    choices=['all', 'random-placed'],
    default='all',
    help='all: every other text is in the input; random-placed: keep a random number k ~ U{0..m} of the m other '
    'texts and remove the rest (step-by-step text placement, train and validation)',
)
parser.add_argument(
    '--architecture',
    choices=['two-stage', 'one-stage'],
    default='two-stage',
    help='two-stage: per-element attribute transformer then element transformer; '
    'one-stage: all attribute tokens of all elements in one transformer',
)
parser.add_argument('--one-stage-layers', type=int, default=4, help='Transformer layers for --architecture one-stage')
args = parser.parse_args()

if args.wandb_log_every <= 0:
    parser.error('--wandb-log-every must be positive')
if args.size_output_scale <= 0:
    parser.error('--size-output-scale must be positive')
if args.size_output_eps < 0:
    parser.error('--size-output-eps must be non-negative')
if args.smoothl1_beta <= 0:
    parser.error('--smoothl1-beta must be positive')
if args.overlap_loss_weight < 0:
    parser.error('--overlap-loss-weight must be non-negative')
if args.overlap_loss_threshold < 0:
    parser.error('--overlap-loss-threshold must be non-negative')
if args.canvas_loss_weight < 0:
    parser.error('--canvas-loss-weight must be non-negative')
if args.canvas_loss_threshold < 0:
    parser.error('--canvas-loss-threshold must be non-negative')
if args.coord_scale <= 0:
    parser.error('--coord-scale must be positive')
if args.balanced_sampling_strength < 0:
    parser.error('--balanced-sampling-strength must be non-negative')
if args.pos_target_transform == 'vertical-center' and args.mask_pos_dim != 'top':
    parser.error('--pos-target-transform vertical-center requires --mask-pos-dim top')
if args.pos_target_transform == 'center' and args.mask_pos_dim != 'both':
    parser.error('--pos-target-transform center requires --mask-pos-dim both')

seed_everything(args.seed)

device = torch.device(args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

# choose files based on split
base = args.base_dir
if args.split:
    prefix = f"poster_input_{args.split}"
    X_path = os.path.join(base, f"{prefix}_X.npy")
    mask_path = os.path.join(base, f"{prefix}_mask.npy")
    font_path = os.path.join(base, f"{prefix}_font_idx.npy")
    type_path = os.path.join(base, f"{prefix}_type_idx.npy")
    schema_path = os.path.join(base, f"{prefix}_schema.json")
else:
    X_path = os.path.join(base, 'poster_inputs_X.npy')
    mask_path = os.path.join(base, 'poster_inputs_mask.npy')
    font_path = os.path.join(base, 'poster_inputs_font_idx.npy')
    type_path = os.path.join(base, 'poster_inputs_type_idx.npy')
    schema_path = os.path.join(base, 'poster_inputs_schema.json')

print('Using:', X_path)

# mmap large arrays
X_all = np.load(X_path, mmap_mode='r')
MASK_all = np.load(mask_path, mmap_mode='r')
FONT_all = np.load(font_path, mmap_mode='r')
TYPE_all = np.load(type_path, mmap_mode='r')
with open(schema_path, 'r') as f:
    schema = json.load(f)
if args.drop_text_render:
    schema = {**schema, 'fields': [f for f in schema['fields'] if f['name'] != 'text_render']}
    schema.pop('text_render', None)

N = X_all.shape[0]
S = X_all.shape[1]
F = X_all.shape[2]
print(f'dataset shape: N={N}, S={S}, F={F}')

PATCH_all = None
if args.patch_features:
    patch_path = os.path.join(base, f"patches_{(args.split or 'train').split('_')[0]}_{args.patch_features}.npy")
    PATCH_all = np.load(patch_path, mmap_mode='r')
    if PATCH_all.shape[0] != N:
        raise ValueError(f'{patch_path} has {PATCH_all.shape[0]} rows, poster inputs have {N}')
    print('Using patch features:', patch_path, PATCH_all.shape)


def patch_batch(patch_array, indices):
    if patch_array is None:
        return None
    return torch.from_numpy(np.asarray(patch_array[np.asarray(indices)], dtype=np.float32)).to(device)


# model hyperparams (smaller dims for quick runs; tune as needed)
batch_size = args.batch_size
epochs = args.epochs
lr = args.lr
d_attr = 128
D_elem = 256
attr_names = [f['name'] for f in schema['fields']]
fields = {f['name']: f for f in schema['fields']}
tokenizer_order = ['image']
if 'text_render' in fields:
    tokenizer_order.append('text_render')
tokenizer_order += ['text', 'pos', 'size']
if args.use_aspect_ratio:
    tokenizer_order.append('aspect')
tokenizer_order += ['angle', 'opacity', 'font']
maskable_token_order = [name for name in tokenizer_order if name != 'aspect']
maskable_token_indices = [tokenizer_order.index(name) for name in maskable_token_order]

num_fonts = schema.get('font', {}).get('num_fonts', int(FONT_all.max() + 1))
num_roles = schema.get('type', {}).get('num_types', int(TYPE_all.max() + 1))
preprocessing_metadata = {
    'train': load_preprocessing_metadata(base, args.split),
    'validation': load_preprocessing_metadata(base, args.val_split),
}
task_metadata = {
    'target_image_visible': True,
    'target_image_jointly_masked': False,
    'size_representation': 'width_height_divided_by_1000',
    'has_text_render_embedding': 'text_render' in fields,
    'has_aspect_ratio_token': bool(args.use_aspect_ratio),
    'aspect_ratio_transform': args.aspect_ratio_transform if args.use_aspect_ratio else None,
    'aspect_ratio_visible_when_size_masked': bool(args.use_aspect_ratio),
    'size_output_activation': args.size_output_activation,
    'size_output_scale': float(args.size_output_scale),
    'size_output_eps': float(args.size_output_eps),
    'regression_loss': args.regression_loss,
    'smoothl1_beta': float(args.smoothl1_beta),
    'coord_scale': float(args.coord_scale),
    'pos_target_transform': args.pos_target_transform,
    'pos_target_normalization': args.pos_target_normalization,
    'visual_embedding_policy': (
        'separate_clip_image_and_text_render_tokens'
        if 'text_render' in fields
        else 'single_image_token'
    ),
    'validation_masks_fixed': True,
    'validation_mask_seed': args.seed + 2,
    'text_render_dropped': bool(args.drop_text_render),
    'other_texts': args.other_texts,
    'patch_features': args.patch_features,
}
data_paths = {
    'train_X': os.path.abspath(X_path),
    'train_mask': os.path.abspath(mask_path),
    'train_font': os.path.abspath(font_path),
    'train_type': os.path.abspath(type_path),
    'train_schema': os.path.abspath(schema_path),
}

print('num_fonts', num_fonts, 'num_roles', num_roles)

# build models
attr_stage, elem_stage = build_stages(
    args.architecture,
    img_dim=fields['image']['dim'],
    text_render_dim=fields.get('text_render', {}).get('dim', 0),
    txt_dim=fields['text']['dim'],
    aspect_dim=1 if args.use_aspect_ratio else 0,
    d_attr=d_attr,
    D_elem=D_elem,
    num_fonts=num_fonts,
    num_roles=num_roles,
    max_slots=S,
    num_attributes=len(tokenizer_order),
    one_stage_layers=args.one_stage_layers,
    patch_dim=int(PATCH_all.shape[2]) if PATCH_all is not None else 0,
)
attr_stage = attr_stage.to(device)
elem_stage = elem_stage.to(device)
print(
    'architecture', args.architecture,
    'params', sum(p.numel() for m in (attr_stage, elem_stage) for p in m.parameters()),
)

# per-attribute decoders (regressors) for continuous attributes
decoders = {name: make_decoder(D_elem, fields[name]['dim']).to(device) for name in attr_names}
size_output_config = {
    'activation': args.size_output_activation,
    'scale': args.size_output_scale,
    'eps': args.size_output_eps,
}

# font classification head (replace regression with classification)
font_classifier = nn.Linear(D_elem, num_fonts).to(device)

params = list(attr_stage.parameters()) + list(elem_stage.parameters()) + [p for d in decoders.values() for p in d.parameters()] + list(font_classifier.parameters())
opt = torch.optim.Adam(params, lr=lr)

# parse mask attrs argument
if args.mask_attrs == 'random':
    mask_attrs_mode = 'random'
elif args.mask_attrs == 'all':
    mask_attrs_mode = 'all'
else:
    mask_attrs_mode = 'list'
    mask_attr_list = [a.strip() for a in args.mask_attrs.split(',') if a.strip()]
    # validate
    for a in mask_attr_list:
        if a == 'aspect':
            raise ValueError("'aspect' is a derived visible condition token and should not be masked")
        if a not in maskable_token_order:
            raise ValueError(f"Unknown attribute '{a}' in --mask-attrs. Valid: {maskable_token_order}")

size_dim_names = ['width', 'height']
pos_dim_names = ['left', 'top']
partial_size_mask = args.mask_size_dim != 'both'
partial_pos_mask = args.mask_pos_dim != 'both'
size_mask_dim_index = None
pos_mask_dim_index = None
if partial_size_mask and partial_pos_mask:
    raise ValueError('Use only one partial-mask mode at a time: --mask-size-dim or --mask-pos-dim')
if partial_size_mask:
    if fields['size']['dim'] != 2:
        raise ValueError('--mask-size-dim expects the size field to have two dimensions')
    if mask_attrs_mode != 'list' or mask_attr_list != ['size']:
        raise ValueError('--mask-size-dim width/height requires --mask-attrs size')
    size_mask_dim_index = size_dim_names.index(args.mask_size_dim)
    task_metadata.update({
        'size_partially_masked': True,
        'size_mask_dim': args.mask_size_dim,
        'size_visible_dims': [name for name in size_dim_names if name != args.mask_size_dim],
        'size_mask_value': float(args.size_mask_value),
        'size_loss_dims': [args.mask_size_dim],
    })
else:
    task_metadata.update({
        'size_partially_masked': False,
        'size_mask_dim': 'both',
        'size_visible_dims': [],
        'size_loss_dims': size_dim_names,
    })
if partial_pos_mask:
    if fields['pos']['dim'] != 2:
        raise ValueError('--mask-pos-dim expects the pos field to have two dimensions')
    if mask_attrs_mode != 'list' or mask_attr_list != ['pos']:
        raise ValueError('--mask-pos-dim left/top requires --mask-attrs pos')
    pos_mask_dim_index = pos_dim_names.index(args.mask_pos_dim)
    task_metadata.update({
        'pos_partially_masked': True,
        'pos_mask_dim': args.mask_pos_dim,
        'pos_visible_dims': [name for name in pos_dim_names if name != args.mask_pos_dim],
        'pos_mask_value': float(args.pos_mask_value),
        'pos_loss_dims': [args.mask_pos_dim],
        'pos_target_transform': args.pos_target_transform,
        'pos_target_normalization': args.pos_target_normalization,
        'pos_prediction_output': (
            (
                'vertical_center_over_canvas_height'
                if args.pos_target_normalization == 'canvas'
                else 'vertical_center'
            )
            if args.pos_target_transform == 'vertical-center'
            else (
                f'{args.mask_pos_dim}_over_canvas'
                if args.pos_target_normalization == 'canvas'
                else args.mask_pos_dim
            )
        ),
    })
else:
    task_metadata.update({
        'pos_partially_masked': False,
        'pos_mask_dim': 'both',
        'pos_visible_dims': [],
        'pos_loss_dims': pos_dim_names,
        'pos_target_transform': args.pos_target_transform,
        'pos_target_normalization': args.pos_target_normalization,
        'pos_prediction_output': (
            (
                'center_over_canvas'
                if args.pos_target_normalization == 'canvas'
                else 'center'
            )
            if args.pos_target_transform == 'center'
            else (
                'position_over_canvas'
                if args.pos_target_normalization == 'canvas'
                else 'position'
            )
        ),
    })
use_text_overlap_loss = args.overlap_loss_weight > 0.0
if use_text_overlap_loss:
    if not partial_pos_mask:
        raise ValueError('--overlap-loss-weight requires partial position masking, e.g. --mask-attrs pos --mask-pos-dim top')
    if fields['size']['dim'] != 2:
        raise ValueError('--overlap-loss-weight requires the size field to have width/height dimensions')
use_canvas_loss = args.canvas_loss_weight > 0.0
if use_canvas_loss:
    if not partial_pos_mask:
        raise ValueError('--canvas-loss-weight requires partial position masking, e.g. --mask-attrs pos --mask-pos-dim top')
    if fields['size']['dim'] != 2:
        raise ValueError('--canvas-loss-weight requires the size field to have width/height dimensions')
use_canvas_target_normalization = args.pos_target_normalization == 'canvas'
use_balanced_target_sampling = args.target_mode == 'balanced-text-slots'
# 2026-11-13: 'pos,size' (size hidden too) is allowed for the full-box center target: the loss target uses the true
# size from the data, which the model never sees (the size token of the target is masked); logged top-left metrics
# then use the true size and are slightly optimistic.
pos_target_mask_lists = (['pos'], ['pos', 'size'])
if use_canvas_target_normalization:
    if mask_attrs_mode != 'list' or mask_attr_list not in pos_target_mask_lists or (partial_size_mask and 'size' in mask_attr_list):
        raise ValueError('--pos-target-normalization canvas requires --mask-attrs pos')
    if partial_pos_mask and pos_mask_dim_index is None:
        raise ValueError('--pos-target-normalization canvas could not infer the masked position dimension')
if args.pos_target_transform == 'center':
    if mask_attrs_mode != 'list' or mask_attr_list not in pos_target_mask_lists or (partial_size_mask and 'size' in mask_attr_list):
        raise ValueError('--pos-target-transform center requires --mask-attrs pos')
    if fields['pos']['dim'] != 2 or fields['size']['dim'] != 2:
        raise ValueError('--pos-target-transform center requires two-dimensional pos and size fields')
task_metadata.update({
    'text_overlap_loss_enabled': bool(use_text_overlap_loss),
    'text_overlap_loss_weight': float(args.overlap_loss_weight),
    'text_overlap_loss_threshold': float(args.overlap_loss_threshold),
    'text_overlap_loss_mode': 'extra_predicted_text_overlap_area_ratio',
    'canvas_loss_enabled': bool(use_canvas_loss),
    'canvas_loss_weight': float(args.canvas_loss_weight),
    'canvas_loss_threshold': float(args.canvas_loss_threshold),
    'canvas_loss_mode': 'extra_predicted_out_of_canvas_overflow_distance_over_canvas_size',
})

canvas_sizes_all = None
needs_canvas_sizes = (
    use_canvas_loss
    or use_canvas_target_normalization
    or use_balanced_target_sampling
)
if needs_canvas_sizes:
    canvas_sizes_all = load_canvas_sizes(base, args.split, N, coord_scale=args.coord_scale)
    data_paths['train_canvas_source'] = os.path.abspath(
        os.path.join(base, f"crello_{source_split_name(args.split)}.csv")
    )
    reasons = []
    if use_canvas_loss:
        reasons.append('canvas loss')
    if use_canvas_target_normalization:
        reasons.append('target normalization')
    if use_balanced_target_sampling:
        reasons.append('balanced target sampling')
    reason = ', '.join(reasons)
    print(f'Loaded train canvas sizes for {reason}')

train_target_pairs = None
train_target_probs = None
train_target_examples_per_epoch = None
train_balanced_bucket_counts = None
train_balanced_bucket_keys = None
train_text_counts = None
train_poster_weights = None
train_poster_indices_with_text = None
if args.target_mode == 'all-text-slots':
    if mask_attrs_mode != 'list':
        raise ValueError("--target-mode all-text-slots currently requires an explicit --mask-attrs list")
    train_text_mask = (np.asarray(MASK_all) == 1) & (np.asarray(FONT_all) != 0)
    train_target_pairs = np.argwhere(train_text_mask).astype(np.int64)
    train_text_counts = train_text_mask.sum(axis=1).astype(np.int64)
    posters_with_text = int((train_text_counts > 0).sum())
    mean_targets_per_poster = len(train_target_pairs) / max(posters_with_text, 1)
    train_poster_weights = np.zeros(N, dtype=np.float32)
    nonempty = train_text_counts > 0
    train_poster_weights[nonempty] = (
        mean_targets_per_poster / train_text_counts[nonempty]
    )
    task_metadata.update({
        'training_unit': 'poster_target_text_slot',
        'train_target_examples': int(len(train_target_pairs)),
        'train_posters_with_text': posters_with_text,
        'poster_balanced': bool(args.poster_balanced),
        'targets_per_forward': 1,
        'validation_exhaustive': True,
        'validation_mask_seed': None,
    })
    print(
        f'Expanded target-pair training: {len(train_target_pairs)} text targets '
        f'from {posters_with_text} posters'
    )
elif args.target_mode == 'one-text-slot':
    if args.poster_balanced:
        raise ValueError('--poster-balanced is only needed with --target-mode all-text-slots')
    train_text_mask = (np.asarray(MASK_all) == 1) & (np.asarray(FONT_all) != 0)
    train_text_counts = train_text_mask.sum(axis=1).astype(np.int64)
    train_poster_indices_with_text = np.flatnonzero(train_text_counts > 0).astype(np.int64)
    posters_with_text = int(len(train_poster_indices_with_text))
    if posters_with_text == 0:
        raise ValueError('--target-mode one-text-slot found no posters with text targets')
    task_metadata.update({
        'training_unit': 'poster_one_random_text_slot',
        'train_target_examples_per_epoch': posters_with_text,
        'train_posters_with_text': posters_with_text,
        'poster_balanced': False,
        'targets_per_forward': 1,
        'validation_exhaustive': False,
        'one_text_slot_per_poster_visit': True,
    })
    print(
        f'One-text-slot training: {posters_with_text} posters with text; '
        'one random text target is sampled per poster visit'
    )
elif args.target_mode == 'balanced-text-slots':
    if args.poster_balanced:
        raise ValueError('--poster-balanced is not used with --target-mode balanced-text-slots')
    if mask_attrs_mode != 'list':
        raise ValueError("--target-mode balanced-text-slots currently requires an explicit --mask-attrs list")
    (
        train_target_pairs,
        train_target_probs,
        train_balanced_bucket_keys,
        train_balanced_bucket_counts,
        train_text_counts,
        posters_with_text,
    ) = build_balanced_text_targets(
        X_all,
        MASK_all,
        FONT_all,
        fields,
        canvas_sizes_all,
        strength=args.balanced_sampling_strength,
    )
    train_target_examples_per_epoch = posters_with_text
    task_metadata.update({
        'training_unit': 'balanced_poster_target_text_slot',
        'train_target_examples': int(len(train_target_pairs)),
        'train_target_examples_per_epoch': int(train_target_examples_per_epoch),
        'train_posters_with_text': int(posters_with_text),
        'poster_balanced': False,
        'balanced_text_slot_sampling': True,
        'balanced_sampling_strength': float(args.balanced_sampling_strength),
        'balanced_sampling_bucket_columns': [
            'text_count_bucket',
            'rank_bucket',
            'x_anchor_bucket',
            'y_anchor_bucket',
        ],
        'balanced_sampling_bucket_count': int(len(train_balanced_bucket_counts)),
        'targets_per_forward': 1,
        'validation_exhaustive': False,
        'validation_one_text_slot_per_poster': True,
        'validation_one_text_selection': args.val_one_text_selection,
    })
    print(
        'Balanced text-slot training: sampling '
        f'{train_target_examples_per_epoch} target pairs/epoch from '
        f'{len(train_target_pairs)} text targets across '
        f'{len(train_balanced_bucket_counts)} buckets '
        f'(strength={args.balanced_sampling_strength})'
    )
else:
    if args.poster_balanced:
        raise ValueError('--poster-balanced requires --target-mode all-text-slots')
    task_metadata.update({
        'training_unit': 'poster_random_mask',
        'poster_balanced': False,
    })

# wandb init (optional)
use_wandb = args.use_wandb
wandb = None
wandb_run = None


def finish_wandb():
    global wandb_run
    if wandb_run is not None:
        wandb_run.finish()
        wandb_run = None


atexit.register(finish_wandb)
if use_wandb:
    try:
        wandb_dir = os.path.abspath(args.wandb_dir)
        os.makedirs(wandb_dir, exist_ok=True)
        os.environ.setdefault('WANDB_CACHE_DIR', os.path.join(wandb_dir, 'cache'))
        os.environ.setdefault('WANDB_CONFIG_DIR', os.path.join(wandb_dir, 'config'))
        os.environ.setdefault('WANDB_DATA_DIR', os.path.join(wandb_dir, 'data'))
        import wandb
        tags = [tag.strip() for tag in args.wandb_tags.split(',') if tag.strip()]
        run_config = vars(args).copy()
        run_config.update({
            'resolved_device': str(device),
            'dataset_shape': [N, S, F],
            'data_paths': data_paths,
            'preprocessing': preprocessing_metadata,
            'task': task_metadata,
            'schema': schema,
            'd_attr': d_attr,
            'D_elem': D_elem,
            'num_fonts': num_fonts,
            'num_roles': num_roles,
        })
        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            group=args.wandb_group,
            tags=tags,
            job_type='train',
            mode=args.wandb_mode,
            dir=wandb_dir,
            config=run_config,
        )
        wandb.define_metric('global_step')
        wandb.define_metric('train/batch_*', step_metric='global_step')
        wandb.define_metric('epoch')
        wandb.define_metric('train/epoch_*', step_metric='epoch')
        wandb.define_metric('train/masked_slots', step_metric='epoch')
        wandb.define_metric('train/text_overlap/*', step_metric='epoch')
        wandb.define_metric('train/canvas/*', step_metric='epoch')
        for name in attr_names:
            wandb.define_metric(f'train/{name}/*', step_metric='epoch')
        wandb.define_metric('val/*', step_metric='epoch')
        wandb.define_metric('optimizer/*', step_metric='epoch')
    except Exception as e:
        print('wandb requested but not available or failed to init:', e)
        use_wandb = False
        wandb_run = None

collect_metrics = use_wandb or args.record_mse
step = 0
best_val = float('inf')
best_epoch = -1
no_improve = 0
best_ckpt_path = None
stopped_early = False
shuffle_rng = np.random.default_rng(args.seed)
train_mask_generator = torch.Generator(device=device)
train_mask_generator.manual_seed(args.seed + 1)
os.makedirs(args.save_dir, exist_ok=True)
for epoch in range(epochs):
    if args.target_mode == 'all-text-slots':
        indices = shuffle_rng.permutation(len(train_target_pairs))
    elif args.target_mode == 'one-text-slot':
        indices = shuffle_rng.permutation(train_poster_indices_with_text)
    elif args.target_mode == 'balanced-text-slots':
        indices = shuffle_rng.choice(
            len(train_target_pairs),
            size=train_target_examples_per_epoch,
            replace=True,
            p=train_target_probs,
        )
    else:
        indices = shuffle_rng.permutation(N)
    epoch_loss = 0.0
    epoch_loss_denominator = 0
    epoch_steps = 0
    epoch_masked_slots = 0
    attr_losses_acc = {name: 0.0 for name in attr_names}
    attr_counts = {name: 0 for name in attr_names}
    train_stats = make_regression_stats(attr_names, fields)
    train_overlap_stats = make_overlap_stats()
    train_canvas_stats = make_canvas_stats()
    for i in range(0, len(indices), batch_size):
        selected_indices = indices[i : i + batch_size]
        target_slots = None
        example_weights = None
        if args.target_mode in ('all-text-slots', 'balanced-text-slots'):
            pair_batch = train_target_pairs[selected_indices]
            batch_idx = pair_batch[:, 0]
            target_slots = pair_batch[:, 1]
            if args.poster_balanced:
                example_weights = torch.from_numpy(
                    train_poster_weights[batch_idx]
                ).float().to(device)
        else:
            batch_idx = selected_indices
        Xb = torch.from_numpy(np.array(X_all[batch_idx])).float().to(device)
        MASKb = torch.from_numpy(np.array(MASK_all[batch_idx])).to(device)
        FONTb = torch.from_numpy(np.array(FONT_all[batch_idx])).long().to(device)
        TYPEb = torch.from_numpy(np.array(TYPE_all[batch_idx])).long().to(device)
        canvas_size_b = (
            torch.from_numpy(np.array(canvas_sizes_all[batch_idx])).float().to(device)
            if needs_canvas_sizes
            else None
        )

        B = Xb.shape[0]
        # slice attributes using schema offsets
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

        # determine which slots actually contain text by inspecting the font index.
        # In this dataset font==0 denotes a non-text element; font>0 indicates a text font.
        # Use FONTb to decide presence instead of checking text embedding norm (which may
        # be non-zero for non-text elements).
        has_text = (FONTb != 0)
        # also compute font presence explicitly so we can gate font masking early
        has_font = (FONTb != 0)

        # build masks
        valid_mask = (MASKb == 1)
        if target_slots is not None:
            target_mask = torch.zeros_like(valid_mask)
            target_rows = torch.arange(B, device=device)
            target_columns = torch.as_tensor(target_slots, device=device)
            target_mask[target_rows, target_columns] = True
        elif args.target_mode == 'one-text-slot':
            target_mask = sample_one_slot_per_row(
                valid_mask & has_text,
                train_mask_generator,
            )
        else:
            rand = torch.rand(valid_mask.shape, device=device, generator=train_mask_generator)
            target_mask = (rand < args.mask_prob) & valid_mask
        # per-attribute mask construction
        slot_attr_mask = torch.zeros((B, S, len(tokenizer_order)), dtype=torch.bool, device=device)
        masked_attr_id = torch.zeros((B, S), dtype=torch.long, device=device)
        if mask_attrs_mode == 'random':
            # pick random attribute indices per masked slot
            rand_choice = torch.randint(
                0, len(maskable_token_indices), (B, S), device=device, generator=train_mask_generator
            )
            choice_to_token = torch.as_tensor(maskable_token_indices, device=device)
            rand_idx = choice_to_token[rand_choice]
            for tt in maskable_token_indices:
                m = (rand_idx == tt) & target_mask
                # gate masking for attributes that may be absent: text and font
                if tokenizer_order[tt] in ('text', 'text_render'):
                    m = m & has_text
                elif tokenizer_order[tt] == 'font':
                    m = m & has_font
                elif args.mask_gate_font and is_font_gated_attr(tokenizer_order[tt]):
                    m = m & has_font
                slot_attr_mask[:, :, tt] = m
                masked_attr_id[m] = tt + 1
        elif mask_attrs_mode == 'all':
            # mask all attributes for masked slots, but only mask text where text exists
            for tt in maskable_token_indices:
                if tokenizer_order[tt] in ('text', 'text_render'):
                    m = target_mask & has_text
                elif tokenizer_order[tt] == 'font':
                    m = target_mask & has_font
                elif args.mask_gate_font and is_font_gated_attr(tokenizer_order[tt]):
                    m = target_mask & has_font
                else:
                    m = target_mask
                slot_attr_mask[:, :, tt] = m
                masked_attr_id[m] = tt + 1
        else:
            # list mode: cycle through provided attrs for masked slots (or apply all of them)
            for a in mask_attr_list:
                tt = tokenizer_order.index(a)
                if tokenizer_order[tt] in ('text', 'text_render'):
                    m = target_mask & has_text
                elif tokenizer_order[tt] == 'font':
                    m = target_mask & has_font
                elif args.mask_gate_font and is_font_gated_attr(tokenizer_order[tt]):
                    m = target_mask & has_font
                else:
                    m = target_mask
                if not (
                    (partial_size_mask and a == 'size')
                    or (partial_pos_mask and a == 'pos')
                ):
                    slot_attr_mask[:, :, tt] = m
                masked_attr_id[m] = tt + 1

        input_mask = valid_mask.clone()
        input_mask[target_mask] = 0
        if args.other_texts == 'random-placed':
            input_mask = drop_unplaced_texts(input_mask, target_mask, has_text, train_mask_generator)

        # --- presence gating for text and font ---
        # has_text is determined from FONTb above. For font presence (used when gating
        # font masking), treat font==0 as absent and font!=0 as present.
        has_font = (FONTb != 0)

        # masked_attr_id uses tt+1 encoding where tt is tokenizer_order index
        # build mask_block for slots that were selected to mask text/font but actually lack the attribute
        device = masked_attr_id.device
        text_mask_id = tokenizer_order.index('text') + 1 if 'text' in tokenizer_order else None
        text_render_mask_id = tokenizer_order.index('text_render') + 1 if 'text_render' in tokenizer_order else None
        font_mask_id = tokenizer_order.index('font') + 1 if 'font' in tokenizer_order else None

        mask_block = torch.zeros_like(masked_attr_id, dtype=torch.bool, device=device)
        if text_mask_id is not None:
            mask_block |= (masked_attr_id == int(text_mask_id)) & (~has_text.to(device))
        if text_render_mask_id is not None:
            mask_block |= (masked_attr_id == int(text_render_mask_id)) & (~has_text.to(device))
        if font_mask_id is not None:
            mask_block |= (masked_attr_id == int(font_mask_id)) & (~has_font.to(device))

        # Clear masked_attr_id for blocked slots (0 == no-mask)
        if mask_block.any():
            masked_attr_id = masked_attr_id.masked_fill(mask_block, 0)
            # also clear the slot_attr_mask channels corresponding to text/font so the attr_stage won't see them
            if text_mask_id is not None:
                tt = text_mask_id - 1
                slot_attr_mask[:, :, tt] = slot_attr_mask[:, :, tt] & (~mask_block)
            if text_render_mask_id is not None:
                tt = text_render_mask_id - 1
                slot_attr_mask[:, :, tt] = slot_attr_mask[:, :, tt] & (~mask_block)
            if font_mask_id is not None:
                tt = font_mask_id - 1
                slot_attr_mask[:, :, tt] = slot_attr_mask[:, :, tt] & (~mask_block)

        pos_input = pos
        size_input = size
        elem_mask_attr_mask = slot_attr_mask
        if partial_size_mask or partial_pos_mask:
            elem_mask_attr_mask = slot_attr_mask.clone()
        if partial_pos_mask:
            pos_input = pos.clone()
            pos_mask_slots = masked_attr_id == (tokenizer_order.index('pos') + 1)
            elem_mask_attr_mask[:, :, tokenizer_order.index('pos')] |= pos_mask_slots
            selected_dim = pos_input[:, :, pos_mask_dim_index]
            pos_input[:, :, pos_mask_dim_index] = torch.where(
                pos_mask_slots,
                torch.full_like(selected_dim, float(args.pos_mask_value)),
                selected_dim,
            )
        if partial_size_mask:
            size_input = size.clone()
            size_mask_slots = masked_attr_id == (tokenizer_order.index('size') + 1)
            elem_mask_attr_mask[:, :, tokenizer_order.index('size')] |= size_mask_slots
            selected_dim = size_input[:, :, size_mask_dim_index]
            size_input[:, :, size_mask_dim_index] = torch.where(
                size_mask_slots,
                torch.full_like(selected_dim, float(args.size_mask_value)),
                selected_dim,
            )
        aspect = (
            compute_aspect_ratio(size, args.aspect_ratio_transform)
            if args.use_aspect_ratio
            else None
        )

        # forward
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
            patch_feats=patch_batch(PATCH_all, batch_idx),
        )

        # debug mask counts
        if args.debug_masks:
            valid_slots = valid_mask.sum().item()
            target_slots = target_mask.sum().item()
            masked_ids = (masked_attr_id != 0).sum().item()
            # per-attribute masked counts
            per_attr_counts = {tokenizer_order[t]: int(slot_attr_mask[:, :, t].sum().item()) for t in range(len(tokenizer_order))}
            if partial_size_mask:
                per_attr_counts[f'size_{args.mask_size_dim}_partial'] = int(
                    (masked_attr_id == (tokenizer_order.index('size') + 1)).sum().item()
                )
            if partial_pos_mask:
                per_attr_counts[f'pos_{args.mask_pos_dim}_partial'] = int(
                    (masked_attr_id == (tokenizer_order.index('pos') + 1)).sum().item()
                )
            print(f"[train debug] valid_slots={valid_slots} target_slots={target_slots} masked_ids={masked_ids} per_attr={per_attr_counts}")

        # decode per-attribute losses
        total_loss = 0.0
        any_masked = False
        # compute losses for continuous attributes + font classification
        for idx, name in enumerate(attr_names + ['font']):
            if name == 'font':
                # classification target comes from FONTb (integers)
                targ_font = FONTb  # shape (B, S)
                logits = font_classifier(ctx)  # (B, S, num_fonts)
                C = logits.shape[-1]
                # flatten and compute per-position CE without reduction
                ce = nn.CrossEntropyLoss(reduction='none')
                logits_flat = logits.view(-1, C)
                targ_flat = targ_font.view(-1)
                loss_flat = ce(logits_flat, targ_flat)  # (B*S,)
                loss_pos = loss_flat.view(B, -1)  # (B, S)
                mask_slots = masked_slots_for_attr(
                    'font',
                    tokenizer_order,
                    slot_attr_mask,
                    masked_attr_id,
                    partial_size_mask=False,
                )
                if mask_slots.any():
                    any_masked = True
                    loss_attr = reduce_masked_loss(
                        loss_pos, mask_slots, example_weights
                    )
                    total_loss = total_loss + loss_attr
                    attr_losses_acc['font'] = attr_losses_acc.get('font', 0.0) + float(loss_attr.item())
                    attr_counts['font'] = attr_counts.get('font', 0) + 1
            else:
                a, b = fields[name]['offset']
                targ = Xb[..., a:b]
                pred = decoders[name](ctx)
                if name == 'size':
                    pred = apply_size_output_activation(pred, size_output_config)
                if (
                    name == 'pos'
                    and (
                        partial_pos_mask
                        or args.pos_target_transform != 'coordinate'
                        or args.pos_target_normalization != 'fixed'
                    )
                ):
                    loss_dim_index = pos_mask_dim_index if partial_pos_mask else None
                    pos_target = pos_loss_target(
                        targ,
                        size,
                        loss_dim_index,
                        args.pos_target_transform,
                        args.pos_target_normalization,
                        canvas_size_b,
                    )
                    if partial_pos_mask:
                        loss_values = regression_loss_values(
                            pred[..., pos_mask_dim_index],
                            pos_target,
                            args.regression_loss,
                            args.smoothl1_beta,
                        )
                        metric_dim_indices = [pos_mask_dim_index]
                    else:
                        loss_values = regression_loss_values(
                            pred,
                            pos_target,
                            args.regression_loss,
                            args.smoothl1_beta,
                        ).mean(dim=-1)
                        metric_dim_indices = None
                elif partial_size_mask and name == 'size':
                    loss_values = regression_loss_values(
                        pred[..., size_mask_dim_index],
                        targ[..., size_mask_dim_index],
                        args.regression_loss,
                        args.smoothl1_beta,
                    )
                    metric_dim_indices = [size_mask_dim_index]
                else:
                    loss_values = regression_loss_values(
                        pred,
                        targ,
                        args.regression_loss,
                        args.smoothl1_beta,
                    ).mean(dim=-1)
                    metric_dim_indices = None
                mask_slots = masked_slots_for_attr(
                    name,
                    tokenizer_order,
                    slot_attr_mask,
                    masked_attr_id,
                    partial_size_mask=partial_size_mask,
                    partial_pos_mask=partial_pos_mask,
                )
                if mask_slots.any():
                    any_masked = True
                    loss_attr = reduce_masked_loss(loss_values, mask_slots, example_weights)
                    total_loss = total_loss + loss_attr
                    attr_losses_acc[name] += float(loss_attr.item())
                    attr_counts[name] += 1
                    pred_for_geometry = (
                        pos_prediction_for_metrics(
                            pred,
                            size,
                            pos_mask_dim_index if partial_pos_mask else None,
                            args.pos_target_transform,
                            args.pos_target_normalization,
                            canvas_size_b,
                        )
                        if (
                            name == 'pos'
                            and (
                                partial_pos_mask
                                or args.pos_target_transform != 'coordinate'
                                or args.pos_target_normalization != 'fixed'
                            )
                        )
                        else pred
                    )
                    if use_text_overlap_loss and partial_pos_mask and name == 'pos':
                        overlap_penalty, overlap_metrics = compute_text_overlap_penalty(
                            pred_for_geometry,
                            targ,
                            size,
                            valid_mask,
                            FONTb,
                            mask_slots,
                            pos_mask_dim_index,
                            threshold=args.overlap_loss_threshold,
                            example_weights=example_weights,
                        )
                        if overlap_metrics['target_count'] > 0:
                            total_loss = total_loss + args.overlap_loss_weight * overlap_penalty
                            update_overlap_stats(
                                train_overlap_stats,
                                overlap_metrics,
                                args.overlap_loss_weight,
                            )
                    if use_canvas_loss and partial_pos_mask and name == 'pos':
                        canvas_penalty, canvas_metrics = compute_out_of_canvas_penalty(
                            pred_for_geometry,
                            targ,
                            size,
                            canvas_size_b,
                            valid_mask,
                            FONTb,
                            mask_slots,
                            pos_mask_dim_index,
                            threshold=args.canvas_loss_threshold,
                            example_weights=example_weights,
                        )
                        if canvas_metrics['target_count'] > 0:
                            total_loss = total_loss + args.canvas_loss_weight * canvas_penalty
                            update_canvas_stats(
                                train_canvas_stats,
                                canvas_metrics,
                                args.canvas_loss_weight,
                            )
                    if collect_metrics:
                        update_regression_stats(
                            train_stats, name, pred_for_geometry, targ, mask_slots, metric_dim_indices
                        )
        if not any_masked:
            continue
        opt.zero_grad()
        total_loss.backward()
        opt.step()
        step += 1
        epoch_steps += 1
        epoch_masked_slots += int((masked_attr_id != 0).sum().item())
        loss_weight = (
            B
            if args.target_mode in ('all-text-slots', 'one-text-slot', 'balanced-text-slots')
            else 1
        )
        epoch_loss += float(total_loss.item()) * loss_weight
        epoch_loss_denominator += loss_weight
        if use_wandb and step % args.wandb_log_every == 0:
            wandb_run.log({
                'train/batch_loss': float(total_loss.item()),
                'train/batch_running_loss': epoch_loss / epoch_loss_denominator,
                'global_step': step,
                'epoch': epoch,
            })

    train_epoch_loss = (
        epoch_loss / epoch_loss_denominator if epoch_loss_denominator else None
    )
    if epoch_steps > 0:
        print('epoch', epoch, 'avg batch loss', train_epoch_loss)
        for name in attr_names:
            if attr_counts[name] > 0:
                print(f'  {name} avg loss: {attr_losses_acc[name] / attr_counts[name]:.6f} (n={attr_counts[name]})')
        if train_overlap_stats['targets'] > 0:
            train_overlap_log = overlap_stats_to_log(train_overlap_stats, 'train')
            print(
                '  text overlap penalty: '
                f"{train_overlap_log['train/text_overlap/penalty']:.6f} "
                f"(weighted {train_overlap_log['train/text_overlap/weighted_loss']:.6f}, "
                f"targets={train_overlap_stats['targets']})"
            )
        if train_canvas_stats['targets'] > 0:
            train_canvas_log = canvas_stats_to_log(train_canvas_stats, 'train')
            print(
                '  canvas penalty: '
                f"{train_canvas_log['train/canvas/penalty']:.6f} "
                f"(weighted {train_canvas_log['train/canvas/weighted_loss']:.6f}, "
                f"targets={train_canvas_stats['targets']})"
            )
    else:
        print('No masked slots encountered in epoch')

    # run validation pass at epoch end
    # load validation split
    val_loss = None
    val_steps = 0
    val_epoch_loss = 0.0
    val_loss_denominator = 0
    val_masked_slots = 0
    val_stats = make_regression_stats(attr_names, fields)
    val_overlap_stats = make_overlap_stats()
    val_canvas_stats = make_canvas_stats()
    val_mask_generator = torch.Generator(device=device)
    val_mask_generator.manual_seed(args.seed + 2)
    epoch_log = {
        'epoch': epoch,
        'global_step': step,
        'train/epoch_loss': train_epoch_loss,
        'train/masked_slots': epoch_masked_slots,
        'optimizer/learning_rate': float(opt.param_groups[0]['lr']),
    }
    epoch_log.update(regression_metrics(train_stats, 'train'))
    epoch_log.update(overlap_stats_to_log(train_overlap_stats, 'train'))
    epoch_log.update(canvas_stats_to_log(train_canvas_stats, 'train'))
    # include 'font' in validation loss tracking so we can accumulate font CE loss
    val_attr_losses = {name: 0.0 for name in (attr_names + ['font'])}
    val_attr_counts = {name: 0 for name in (attr_names + ['font'])}
    # try to locate val files
    val_prefix = f"poster_input_{args.val_split}"
    val_X_path = os.path.join(base, f"{val_prefix}_X.npy")
    if not os.path.exists(val_X_path):
        # try 'val'
        val_prefix = f"poster_input_val"
        val_X_path = os.path.join(base, f"{val_prefix}_X.npy")
    if os.path.exists(val_X_path):
        print('Running validation on', val_prefix)
        val_X_all = np.load(val_X_path, mmap_mode='r')
        val_PATCH_all = None
        if PATCH_all is not None:
            val_PATCH_all = np.load(
                os.path.join(base, f"patches_{args.val_split.split('_')[0]}_{args.patch_features}.npy"), mmap_mode='r')
            if val_PATCH_all.shape[0] != val_X_all.shape[0]:
                raise ValueError('validation patch features and poster inputs have different row counts')
        val_MASK_all = np.load(os.path.join(base, f"{val_prefix}_mask.npy"), mmap_mode='r')
        val_FONT_all = np.load(os.path.join(base, f"{val_prefix}_font_idx.npy"), mmap_mode='r')
        val_TYPE_all = np.load(os.path.join(base, f"{val_prefix}_type_idx.npy"), mmap_mode='r')
        val_canvas_sizes_all = None
        if needs_canvas_sizes:
            val_split_name = val_prefix.replace('poster_input_', '', 1)
            val_canvas_sizes_all = load_canvas_sizes(
                base,
                val_split_name,
                val_X_all.shape[0],
                coord_scale=args.coord_scale,
            )
            data_paths['validation_canvas_source'] = os.path.abspath(
                os.path.join(base, f"crello_{source_split_name(val_split_name)}.csv")
            )
        data_paths.update({
            'validation_X': os.path.abspath(val_X_path),
            'validation_mask': os.path.abspath(os.path.join(base, f"{val_prefix}_mask.npy")),
            'validation_font': os.path.abspath(os.path.join(base, f"{val_prefix}_font_idx.npy")),
            'validation_type': os.path.abspath(os.path.join(base, f"{val_prefix}_type_idx.npy")),
        })
        Nval = val_X_all.shape[0]
        val_target_pairs = None
        val_poster_weights = None
        if args.target_mode == 'all-text-slots':
            val_text_mask = (
                (np.asarray(val_MASK_all) == 1) & (np.asarray(val_FONT_all) != 0)
            )
            val_target_pairs = np.argwhere(val_text_mask).astype(np.int64)
            val_text_counts = val_text_mask.sum(axis=1).astype(np.int64)
            val_posters_with_text = int((val_text_counts > 0).sum())
            val_mean_targets = len(val_target_pairs) / max(val_posters_with_text, 1)
            val_poster_weights = np.zeros(Nval, dtype=np.float32)
            val_nonempty = val_text_counts > 0
            val_poster_weights[val_nonempty] = (
                val_mean_targets / val_text_counts[val_nonempty]
            )
            task_metadata.update({
                'validation_target_examples': int(len(val_target_pairs)),
                'validation_posters_with_text': val_posters_with_text,
                'validation_exhaustive': True,
            })
            val_indices = np.arange(len(val_target_pairs))
        elif args.target_mode in ('one-text-slot', 'balanced-text-slots'):
            val_text_mask = (
                (np.asarray(val_MASK_all) == 1) & (np.asarray(val_FONT_all) != 0)
            )
            val_text_counts = val_text_mask.sum(axis=1).astype(np.int64)
            val_indices = np.flatnonzero(val_text_counts > 0).astype(np.int64)
            task_metadata.update({
                'validation_target_examples_per_epoch': int(len(val_indices)),
                'validation_posters_with_text': int(len(val_indices)),
                'validation_exhaustive': False,
                'validation_one_text_slot_per_poster': True,
                'validation_one_text_selection': args.val_one_text_selection,
            })
        else:
            val_indices = np.arange(Nval)

        for j in range(0, len(val_indices), batch_size):
            selected_val_indices = val_indices[j : j + batch_size]
            val_target_slots = None
            val_example_weights = None
            if val_target_pairs is not None:
                val_pair_batch = val_target_pairs[selected_val_indices]
                val_poster_indices = val_pair_batch[:, 0]
                val_target_slots = val_pair_batch[:, 1]
                if args.poster_balanced:
                    val_example_weights = torch.from_numpy(
                        val_poster_weights[val_poster_indices]
                    ).float().to(device)
            else:
                val_poster_indices = selected_val_indices

            Xv = torch.from_numpy(np.array(val_X_all[val_poster_indices])).float().to(device)
            MASKv = torch.from_numpy(np.array(val_MASK_all[val_poster_indices])).to(device)
            FONTv = torch.from_numpy(np.array(val_FONT_all[val_poster_indices])).long().to(device)
            TYPEv = torch.from_numpy(np.array(val_TYPE_all[val_poster_indices])).long().to(device)
            canvas_size_v = (
                torch.from_numpy(np.array(val_canvas_sizes_all[val_poster_indices])).float().to(device)
                if needs_canvas_sizes
                else None
            )
            Bv = Xv.shape[0]
            img = Xv[:, :, fields['image']['offset'][0] : fields['image']['offset'][1]]
            text_render = (
                Xv[:, :, fields['text_render']['offset'][0] : fields['text_render']['offset'][1]]
                if 'text_render' in fields
                else None
            )
            text = Xv[:, :, fields['text']['offset'][0] : fields['text']['offset'][1]]
            pos = Xv[:, :, fields['pos']['offset'][0] : fields['pos']['offset'][1]]
            size = Xv[:, :, fields['size']['offset'][0] : fields['size']['offset'][1]]
            angle = Xv[:, :, fields['angle']['offset'][0] : fields['angle']['offset'][1]]
            opacity = Xv[:, :, fields['opacity']['offset'][0] : fields['opacity']['offset'][1]]

            valid_mask_v = (MASKv == 1)
            if val_target_slots is not None:
                target_mask_v = torch.zeros_like(valid_mask_v)
                val_target_rows = torch.arange(Bv, device=device)
                val_target_columns = torch.as_tensor(
                    val_target_slots, device=device
                )
                target_mask_v[val_target_rows, val_target_columns] = True
            elif args.target_mode in ('one-text-slot', 'balanced-text-slots'):
                if args.val_one_text_selection == 'first':
                    target_mask_v = first_slot_per_row(valid_mask_v & (FONTv != 0))
                elif args.val_one_text_selection == 'hash-random':
                    target_mask_v = hash_slot_per_row(
                        valid_mask_v & (FONTv != 0),
                        val_poster_indices,
                        seed=args.seed + 2,
                    )
                else:
                    target_mask_v = sample_one_slot_per_row(
                        valid_mask_v & (FONTv != 0),
                        val_mask_generator,
                    )
            else:
                rand_v = torch.rand(
                    valid_mask_v.shape, device=device, generator=val_mask_generator
                )
                target_mask_v = (rand_v < args.mask_prob) & valid_mask_v

            # determine which slots actually contain text in validation by checking font index
            # font==0 denotes non-text element
            has_text_v = (FONTv != 0)
            # also compute font presence for validation so we can gate font masking early
            has_font_v = (FONTv != 0)

            # construct slot_attr_mask for val using mask_attrs_mode
            slot_attr_mask_v = torch.zeros((Bv, S, len(tokenizer_order)), dtype=torch.bool, device=device)
            masked_attr_id_v = torch.zeros((Bv, S), dtype=torch.long, device=device)
            if mask_attrs_mode == 'random':
                rand_choice = torch.randint(
                    0,
                    len(maskable_token_indices),
                    (Bv, S),
                    device=device,
                    generator=val_mask_generator,
                )
                choice_to_token = torch.as_tensor(maskable_token_indices, device=device)
                rand_idx = choice_to_token[rand_choice]
                for tt in maskable_token_indices:
                    m = (rand_idx == tt) & target_mask_v
                    # gate text/font presence in validation masking as well
                    if tokenizer_order[tt] in ('text', 'text_render'):
                        m = m & has_text_v
                    elif tokenizer_order[tt] == 'font':
                        m = m & has_font_v
                    elif args.mask_gate_font and is_font_gated_attr(tokenizer_order[tt]):
                        m = m & has_font_v
                    slot_attr_mask_v[:, :, tt] = m
                    masked_attr_id_v[m] = tt + 1
            elif mask_attrs_mode == 'all':
                for tt in maskable_token_indices:
                    if tokenizer_order[tt] in ('text', 'text_render'):
                        m = target_mask_v & has_text_v
                    elif tokenizer_order[tt] == 'font':
                        m = target_mask_v & has_font_v
                    elif args.mask_gate_font and is_font_gated_attr(tokenizer_order[tt]):
                        m = target_mask_v & has_font_v
                    else:
                        m = target_mask_v
                    slot_attr_mask_v[:, :, tt] = m
                    masked_attr_id_v[m] = tt + 1
            else:
                for a in mask_attr_list:
                    tt = tokenizer_order.index(a)
                    if tokenizer_order[tt] in ('text', 'text_render'):
                        m = target_mask_v & has_text_v
                    elif tokenizer_order[tt] == 'font':
                        m = target_mask_v & has_font_v
                    elif args.mask_gate_font and is_font_gated_attr(tokenizer_order[tt]):
                        m = target_mask_v & has_font_v
                    else:
                        m = target_mask_v
                    if not (
                        (partial_size_mask and a == 'size')
                        or (partial_pos_mask and a == 'pos')
                    ):
                        slot_attr_mask_v[:, :, tt] = m
                    masked_attr_id_v[m] = tt + 1

            input_mask_v = valid_mask_v.clone()
            input_mask_v[target_mask_v] = 0
            if args.other_texts == 'random-placed':
                input_mask_v = drop_unplaced_texts(input_mask_v, target_mask_v, FONTv != 0, val_mask_generator)

            # --- presence gating for text and font in validation ---
            # has_text_v computed above (Bv, S). For font presence, treat font==0 as absent.
            has_font_v = (FONTv != 0)

            device_v = masked_attr_id_v.device
            text_mask_id_v = tokenizer_order.index('text') + 1 if 'text' in tokenizer_order else None
            text_render_mask_id_v = tokenizer_order.index('text_render') + 1 if 'text_render' in tokenizer_order else None
            font_mask_id_v = tokenizer_order.index('font') + 1 if 'font' in tokenizer_order else None

            mask_block_v = torch.zeros_like(masked_attr_id_v, dtype=torch.bool, device=device_v)
            if text_mask_id_v is not None:
                mask_block_v |= (masked_attr_id_v == int(text_mask_id_v)) & (~has_text_v.to(device_v))
            if text_render_mask_id_v is not None:
                mask_block_v |= (masked_attr_id_v == int(text_render_mask_id_v)) & (~has_text_v.to(device_v))
            if font_mask_id_v is not None:
                mask_block_v |= (masked_attr_id_v == int(font_mask_id_v)) & (~has_font_v.to(device_v))

            if mask_block_v.any():
                masked_attr_id_v = masked_attr_id_v.masked_fill(mask_block_v, 0)
                if text_mask_id_v is not None:
                    tt = text_mask_id_v - 1
                    slot_attr_mask_v[:, :, tt] = slot_attr_mask_v[:, :, tt] & (~mask_block_v)
                if text_render_mask_id_v is not None:
                    tt = text_render_mask_id_v - 1
                    slot_attr_mask_v[:, :, tt] = slot_attr_mask_v[:, :, tt] & (~mask_block_v)
                if font_mask_id_v is not None:
                    tt = font_mask_id_v - 1
                    slot_attr_mask_v[:, :, tt] = slot_attr_mask_v[:, :, tt] & (~mask_block_v)

            pos_input_v = pos
            size_input_v = size
            elem_mask_attr_mask_v = slot_attr_mask_v
            if partial_size_mask or partial_pos_mask:
                elem_mask_attr_mask_v = slot_attr_mask_v.clone()
            if partial_pos_mask:
                pos_input_v = pos.clone()
                pos_mask_slots_v = masked_attr_id_v == (tokenizer_order.index('pos') + 1)
                elem_mask_attr_mask_v[:, :, tokenizer_order.index('pos')] |= pos_mask_slots_v
                selected_dim_v = pos_input_v[:, :, pos_mask_dim_index]
                pos_input_v[:, :, pos_mask_dim_index] = torch.where(
                    pos_mask_slots_v,
                    torch.full_like(selected_dim_v, float(args.pos_mask_value)),
                    selected_dim_v,
                )
            if partial_size_mask:
                size_input_v = size.clone()
                size_mask_slots_v = masked_attr_id_v == (tokenizer_order.index('size') + 1)
                elem_mask_attr_mask_v[:, :, tokenizer_order.index('size')] |= size_mask_slots_v
                selected_dim_v = size_input_v[:, :, size_mask_dim_index]
                size_input_v[:, :, size_mask_dim_index] = torch.where(
                    size_mask_slots_v,
                    torch.full_like(selected_dim_v, float(args.size_mask_value)),
                    selected_dim_v,
                )
            aspect_v = (
                compute_aspect_ratio(size, args.aspect_ratio_transform)
                if args.use_aspect_ratio
                else None
            )

            with torch.no_grad():
                elem_emb_v = attr_stage(
                    img,
                    text,
                    pos_input_v,
                    size_input_v,
                    angle,
                    opacity,
                    FONTv,
                    text_render=text_render,
                    aspect=aspect_v,
                    slot_attr_mask=slot_attr_mask_v,
                )
                ctx_v = elem_stage(
                    elem_emb_v,
                    role_idx=TYPEv,
                    mask=input_mask_v,
                    masked_attr_id=masked_attr_id_v,
                    masked_attr_mask=elem_mask_attr_mask_v,
                    patch_feats=patch_batch(val_PATCH_all, val_poster_indices),
                )

                total_val_batch = 0.0
                any_masked_v = False
                for idx, name in enumerate(attr_names + ['font']):
                    if name == 'font':
                        # font classification
                        targ_font_v = FONTv
                        logits_v = font_classifier(ctx_v)  # (Bv, S, num_fonts)
                        C = logits_v.shape[-1]
                        ce = nn.CrossEntropyLoss(reduction='none')
                        logits_flat_v = logits_v.view(-1, C)
                        targ_flat_v = targ_font_v.view(-1)
                        loss_flat_v = ce(logits_flat_v, targ_flat_v)
                        loss_pos_v = loss_flat_v.view(Bv, -1)
                        mask_slots_v = masked_slots_for_attr(
                            'font',
                            tokenizer_order,
                            slot_attr_mask_v,
                            masked_attr_id_v,
                            partial_size_mask=False,
                        )
                        if mask_slots_v.any():
                            any_masked_v = True
                            loss_attr_v = reduce_masked_loss(
                                loss_pos_v, mask_slots_v, val_example_weights
                            )
                            total_val_batch = total_val_batch + loss_attr_v
                            val_attr_losses['font'] += float(loss_attr_v.item())
                            val_attr_counts['font'] += 1
                    else:
                        a, b = fields[name]['offset']
                        targ = Xv[..., a:b]
                        pred = decoders[name](ctx_v)
                        if name == 'size':
                            pred = apply_size_output_activation(pred, size_output_config)
                        if (
                            name == 'pos'
                            and (
                                partial_pos_mask
                                or args.pos_target_transform != 'coordinate'
                                or args.pos_target_normalization != 'fixed'
                            )
                        ):
                            loss_dim_index = pos_mask_dim_index if partial_pos_mask else None
                            pos_target = pos_loss_target(
                                targ,
                                size,
                                loss_dim_index,
                                args.pos_target_transform,
                                args.pos_target_normalization,
                                canvas_size_v,
                            )
                            if partial_pos_mask:
                                loss_values = regression_loss_values(
                                    pred[..., pos_mask_dim_index],
                                    pos_target,
                                    args.regression_loss,
                                    args.smoothl1_beta,
                                )
                                metric_dim_indices = [pos_mask_dim_index]
                            else:
                                loss_values = regression_loss_values(
                                    pred,
                                    pos_target,
                                    args.regression_loss,
                                    args.smoothl1_beta,
                                ).mean(dim=-1)
                                metric_dim_indices = None
                        elif partial_size_mask and name == 'size':
                            loss_values = regression_loss_values(
                                pred[..., size_mask_dim_index],
                                targ[..., size_mask_dim_index],
                                args.regression_loss,
                                args.smoothl1_beta,
                            )
                            metric_dim_indices = [size_mask_dim_index]
                        else:
                            loss_values = regression_loss_values(
                                pred,
                                targ,
                                args.regression_loss,
                                args.smoothl1_beta,
                            ).mean(dim=-1)
                            metric_dim_indices = None
                        mask_slots_v = masked_slots_for_attr(
                            name,
                            tokenizer_order,
                            slot_attr_mask_v,
                            masked_attr_id_v,
                            partial_size_mask=partial_size_mask,
                            partial_pos_mask=partial_pos_mask,
                        )
                        if mask_slots_v.any():
                            any_masked_v = True
                            loss_attr_v = reduce_masked_loss(
                                loss_values, mask_slots_v, val_example_weights
                            )
                            total_val_batch = total_val_batch + loss_attr_v
                            val_attr_losses[name] += float(loss_attr_v.item())
                            val_attr_counts[name] += 1
                            pred_for_geometry = (
                                pos_prediction_for_metrics(
                                    pred,
                                    size,
                                    pos_mask_dim_index if partial_pos_mask else None,
                                    args.pos_target_transform,
                                    args.pos_target_normalization,
                                    canvas_size_v,
                                )
                                if (
                                    name == 'pos'
                                    and (
                                        partial_pos_mask
                                        or args.pos_target_transform != 'coordinate'
                                        or args.pos_target_normalization != 'fixed'
                                    )
                                )
                                else pred
                            )
                            if use_text_overlap_loss and partial_pos_mask and name == 'pos':
                                overlap_penalty_v, overlap_metrics_v = compute_text_overlap_penalty(
                                    pred_for_geometry,
                                    targ,
                                    size,
                                    valid_mask_v,
                                    FONTv,
                                    mask_slots_v,
                                    pos_mask_dim_index,
                                    threshold=args.overlap_loss_threshold,
                                    example_weights=val_example_weights,
                                )
                                if overlap_metrics_v['target_count'] > 0:
                                    total_val_batch = total_val_batch + args.overlap_loss_weight * overlap_penalty_v
                                    update_overlap_stats(
                                        val_overlap_stats,
                                        overlap_metrics_v,
                                        args.overlap_loss_weight,
                                    )
                            if use_canvas_loss and partial_pos_mask and name == 'pos':
                                canvas_penalty_v, canvas_metrics_v = compute_out_of_canvas_penalty(
                                    pred_for_geometry,
                                    targ,
                                    size,
                                    canvas_size_v,
                                    valid_mask_v,
                                    FONTv,
                                    mask_slots_v,
                                    pos_mask_dim_index,
                                    threshold=args.canvas_loss_threshold,
                                    example_weights=val_example_weights,
                                )
                                if canvas_metrics_v['target_count'] > 0:
                                    total_val_batch = total_val_batch + args.canvas_loss_weight * canvas_penalty_v
                                    update_canvas_stats(
                                        val_canvas_stats,
                                        canvas_metrics_v,
                                        args.canvas_loss_weight,
                                    )
                            if collect_metrics:
                                update_regression_stats(
                                    val_stats, name, pred_for_geometry, targ, mask_slots_v, metric_dim_indices
                                )
                if args.debug_masks:
                    valid_slots_v = valid_mask_v.sum().item()
                    target_slots_v = target_mask_v.sum().item()
                    masked_ids_v = (masked_attr_id_v != 0).sum().item()
                    per_attr_counts_v = {tokenizer_order[t]: int(slot_attr_mask_v[:, :, t].sum().item()) for t in range(len(tokenizer_order))}
                    if partial_size_mask:
                        per_attr_counts_v[f'size_{args.mask_size_dim}_partial'] = int(
                            (masked_attr_id_v == (tokenizer_order.index('size') + 1)).sum().item()
                        )
                    if partial_pos_mask:
                        per_attr_counts_v[f'pos_{args.mask_pos_dim}_partial'] = int(
                            (masked_attr_id_v == (tokenizer_order.index('pos') + 1)).sum().item()
                        )
                    print(f"[val debug] valid_slots={valid_slots_v} target_slots={target_slots_v} masked_ids={masked_ids_v} per_attr={per_attr_counts_v}")

                if any_masked_v:
                    val_steps += 1
                    val_masked_slots += int((masked_attr_id_v != 0).sum().item())
                    val_loss_weight = (
                        Bv
                        if args.target_mode in (
                            'all-text-slots',
                            'one-text-slot',
                            'balanced-text-slots',
                        )
                        else 1
                    )
                    val_epoch_loss += float(total_val_batch.item()) * val_loss_weight
                    val_loss_denominator += val_loss_weight

        if val_steps > 0:
            val_loss = val_epoch_loss / val_loss_denominator
            val_metrics = regression_metrics(val_stats, 'val')
            val_mse = {
                name: float(entry['sse'].sum() / entry['count'].sum())
                for name, entry in val_stats.items()
                if entry['count'].sum() > 0
            }
            train_mse = {
                name: float(entry['sse'].sum() / entry['count'].sum())
                for name, entry in train_stats.items()
                if entry['count'].sum() > 0
            }
            print(f'val loss: {val_loss:.6e}')
            if val_overlap_stats['targets'] > 0:
                val_overlap_log = overlap_stats_to_log(val_overlap_stats, 'val')
                print(
                    '  val text overlap penalty: '
                    f"{val_overlap_log['val/text_overlap/penalty']:.6f} "
                    f"(weighted {val_overlap_log['val/text_overlap/weighted_loss']:.6f}, "
                    f"targets={val_overlap_stats['targets']})"
                )
            if val_canvas_stats['targets'] > 0:
                val_canvas_log = canvas_stats_to_log(val_canvas_stats, 'val')
                print(
                    '  val canvas penalty: '
                    f"{val_canvas_log['val/canvas/penalty']:.6f} "
                    f"(weighted {val_canvas_log['val/canvas/weighted_loss']:.6f}, "
                    f"targets={val_canvas_stats['targets']})"
                )
            if args.record_mse:
                print('Validation per-attribute MSEs:')
                for name in attr_names:
                    if name in val_mse:
                        print(f'  {name}: {val_mse[name]:.6e} (n={int(val_stats[name]["count"].sum())})')
                    else:
                        print(f'  {name}: (no comparisons)')
                print('Train per-attribute MSEs (epoch):')
                for name in attr_names:
                    if name in train_mse:
                        print(f'  {name}: {train_mse[name]:.6e} (n={int(train_stats[name]["count"].sum())})')
                    else:
                        print(f'  {name}: (no comparisons)')

            epoch_log.update({
                'val/loss': val_loss,
                'val/masked_slots': val_masked_slots,
            })
            epoch_log.update(val_metrics)
            epoch_log.update(overlap_stats_to_log(val_overlap_stats, 'val'))
            epoch_log.update(canvas_stats_to_log(val_canvas_stats, 'val'))

            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch
                no_improve = 0
                ckpt = {
                    'epoch': epoch,
                    'global_step': step,
                    'best_val': best_val,
                    'attr_stage': attr_stage.state_dict(),
                    'elem_stage': elem_stage.state_dict(),
                    'decoders': {n: d.state_dict() for n, d in decoders.items()},
                    'font_classifier': font_classifier.state_dict(),
                    'optimizer': opt.state_dict(),
                    'tokenizer_order': tokenizer_order,
                    'attr_names': attr_names,
                    'val_mse': val_mse if args.record_mse else None,
                    'val_metrics': val_metrics,
                    'train_metrics': regression_metrics(train_stats, 'train'),
                    'val_overlap_metrics': overlap_stats_to_log(val_overlap_stats, 'val'),
                    'train_overlap_metrics': overlap_stats_to_log(train_overlap_stats, 'train'),
                    'val_canvas_metrics': canvas_stats_to_log(val_canvas_stats, 'val'),
                    'train_canvas_metrics': canvas_stats_to_log(train_canvas_stats, 'train'),
                    'args': vars(args).copy(),
                    'seed': args.seed,
                    'schema': schema,
                    'data_paths': data_paths.copy(),
                    'preprocessing': preprocessing_metadata,
                    'task': task_metadata,
                    'model_config': {
                        'd_attr': d_attr,
                        'D_elem': D_elem,
                        'img_dim': fields['image']['dim'],
                        'text_render_dim': fields.get('text_render', {}).get('dim', 0),
                        'txt_dim': fields['text']['dim'],
                        'aspect_dim': 1 if args.use_aspect_ratio else 0,
                        'num_fonts': num_fonts,
                        'num_roles': num_roles,
                        'max_slots': S,
                        'architecture': args.architecture,
                        'one_stage_layers': args.one_stage_layers,
                        'patch_dim': int(PATCH_all.shape[2]) if PATCH_all is not None else 0,
                        'patch_features': args.patch_features,
                    },
                    'wandb': {
                        'run_id': wandb_run.id if wandb_run is not None else None,
                        'project': args.wandb_project if use_wandb else None,
                        'run_name': wandb_run.name if wandb_run is not None else None,
                    },
                }
                best_ckpt_path = os.path.join(args.save_dir, 'best_epoch.pth')
                torch.save(ckpt, best_ckpt_path)
                print('Saved new best checkpoint to', best_ckpt_path)
            else:
                no_improve += 1
                print(f'No improvement for {no_improve} epochs (patience {args.patience})')

            epoch_log.update({
                'val/best_loss': float(best_val),
                'val/best_epoch': best_epoch,
                'val/epochs_without_improvement': no_improve,
            })
            if no_improve >= args.patience:
                print(f'Early stopping: no improvement for {no_improve} epochs. Best val {best_val} at epoch {best_epoch}')
                stopped_early = True
        else:
            print('Validation had no masked slots; skipping early-stop update')

    if use_wandb:
        wandb_run.config.update(
            {'data_paths': data_paths, 'task': task_metadata},
            allow_val_change=True,
        )
        wandb_run.log(epoch_log)
        wandb_run.summary['best_val'] = float(best_val)
        wandb_run.summary['best_epoch'] = best_epoch
        wandb_run.summary['global_step'] = step
    if stopped_early:
        break

print('Done. Steps:', step)

if use_wandb and args.wandb_log_model and best_ckpt_path and os.path.exists(best_ckpt_path):
    try:
        artifact = wandb.Artifact(
            name=f'{wandb_run.id}-best-model',
            type='model',
            metadata={
                'best_val': float(best_val),
                'best_epoch': best_epoch,
                'split': args.split,
                'val_split': args.val_split,
                'seed': args.seed,
                'preprocessing': preprocessing_metadata,
                'task': task_metadata,
            },
        )
        artifact.add_file(best_ckpt_path, name='best_epoch.pth')
        wandb_run.log_artifact(artifact, aliases=['best'])
    except Exception as error:
        print('Warning: failed to log best checkpoint as a W&B artifact:', error)
        wandb_run.summary['artifact_error'] = str(error)

finish_wandb()

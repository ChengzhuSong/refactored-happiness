"""Decoder head utilities.

Provides IndependentMultiHead which implements multiple independent nn.Linear heads
and a small loader helper to load older single-Linear checkpoints into the new
multi-head structure.
"""
from typing import Dict
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F


class IndependentMultiHead(nn.Module):
    """Multiple independent linear heads.

    Args:
        D_elem: input feature dimension
        out_dim: number of scalar outputs (e.g., 2 for size)

    Forward:
        x: tensor shaped (B, S, D_elem) or (N, D_elem)
        returns: tensor shaped (B, S, out_dim) or (N, out_dim)
    """
    def __init__(self, D_elem: int, out_dim: int):
        super().__init__()
        if out_dim < 1:
            raise ValueError('out_dim must be >= 1')
        self.D_elem = D_elem
        self.out_dim = out_dim
        self.heads = nn.ModuleList([nn.Linear(D_elem, 1) for _ in range(out_dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Each head naturally accepts x with arbitrary leading dims and returns (..., 1)
        outs = [h(x) for h in self.heads]
        return torch.cat(outs, dim=-1)


def make_decoder(D_elem: int, dim: int):
    """Factory: return a decoder module matching expected interface.

    For dim == 1 returns nn.Linear(D_elem, 1).
    For dim > 1 returns IndependentMultiHead(D_elem, dim).
    """
    if dim == 1:
        return nn.Linear(D_elem, 1)
    return IndependentMultiHead(D_elem, dim)


def apply_output_activation(
    prediction: torch.Tensor,
    activation: str = 'none',
    scale: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply an optional scalar output transform to a decoder prediction."""
    activation = activation or 'none'
    if activation == 'none':
        return prediction
    if activation == 'softplus':
        return F.softplus(prediction) * float(scale) + float(eps)
    if activation == 'sigmoid':
        return torch.sigmoid(prediction) * float(scale) + float(eps)
    if activation == 'exp':
        return torch.exp(prediction) * float(scale) + float(eps)
    raise ValueError(f'Unknown output activation: {activation}')


def size_output_config_from_checkpoint(ckpt):
    """Return size decoder output transform metadata saved by train.py."""
    ckpt_args = ckpt.get('args') or {}
    ckpt_task = ckpt.get('task') or {}
    return {
        'activation': ckpt_args.get(
            'size_output_activation',
            ckpt_task.get('size_output_activation', 'none'),
        ),
        'scale': ckpt_args.get(
            'size_output_scale',
            ckpt_task.get('size_output_scale', 1.0),
        ),
        'eps': ckpt_args.get(
            'size_output_eps',
            ckpt_task.get('size_output_eps', 1e-6),
        ),
    }


def apply_size_output_activation(prediction: torch.Tensor, config) -> torch.Tensor:
    return apply_output_activation(
        prediction,
        activation=config.get('activation', 'none'),
        scale=float(config.get('scale', 1.0)),
        eps=float(config.get('eps', 1e-6)),
    )


def load_decoder_state(decoder: nn.Module, state: Dict[str, torch.Tensor]):
    """Load state into decoder, handling legacy single-Linear checkpoints.

    - If `decoder` is an nn.Linear and `state` looks like a linear state_dict, loads directly.
    - If `decoder` is IndependentMultiHead and `state` has keys 'weight' and 'bias'
      representing an (out_dim, D_elem) matrix, split rows into each head.
    - If `state` already contains per-head keys (e.g. 'heads.0.weight'), attempt
      to load via normal load_state_dict.
    """
    # Direct load for simple Linear
    if isinstance(decoder, nn.Linear):
        try:
            decoder.load_state_dict(state)
            return
        except Exception as e:
            raise RuntimeError(f'Failed to load state into Linear: {e}')

    # Handle IndependentMultiHead
    if isinstance(decoder, IndependentMultiHead):
        # Case A: legacy single Linear state: keys 'weight' and 'bias'
        if 'weight' in state and 'bias' in state:
            w = state['weight']
            b = state['bias']
            # convert to tensors
            if not torch.is_tensor(w):
                w = torch.as_tensor(w)
            if not torch.is_tensor(b):
                b = torch.as_tensor(b)
            out_dim = w.shape[0]
            if out_dim != decoder.out_dim:
                warnings.warn(f'Checkpoint out_dim={out_dim} != decoder.out_dim={decoder.out_dim}. Attempting best-effort transfer.')
            # copy as many rows as possible
            ncopy = min(out_dim, decoder.out_dim)
            for i in range(ncopy):
                decoder.heads[i].weight.data.copy_(w[i:i+1])
                decoder.heads[i].bias.data.copy_(b[i:i+1].view(-1))
            # If decoder has more heads, leave them as initialized; if ckpt has extra rows ignore them
            return

        # Case B: state already in per-head format (e.g. 'heads.0.weight')
        try:
            decoder.load_state_dict(state)
            return
        except Exception:
            # attempt manual per-head extraction
            keys = list(state.keys())
            # find patterns like 'heads.{i}.weight'
            mapped = False
            for i, head in enumerate(decoder.heads):
                pref_w = f'heads.{i}.weight'
                pref_b = f'heads.{i}.bias'
                if pref_w in state and pref_b in state:
                    w = state[pref_w]
                    b = state[pref_b]
                    if not torch.is_tensor(w):
                        w = torch.as_tensor(w)
                    if not torch.is_tensor(b):
                        b = torch.as_tensor(b)
                    head.weight.data.copy_(w)
                    head.bias.data.copy_(b.view(-1))
                    mapped = True
            if mapped:
                return

        raise RuntimeError('Could not load decoder state: unknown format')

    # Unknown decoder type
    raise TypeError(f'Unsupported decoder type: {type(decoder)}')

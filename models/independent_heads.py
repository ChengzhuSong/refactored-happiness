import torch
import torch.nn as nn


class IndependentMultiHead(nn.Module):
    """Independent linear heads that mimic a single multi-dim Linear but with separate heads.

    Forward: input (B, S, D) -> output (B, S, out_dim)
    """
    def __init__(self, D_in, out_dim):
        super().__init__()
        self.out_dim = out_dim
        self.heads = nn.ModuleList([nn.Linear(D_in, 1) for _ in range(out_dim)])

    def forward(self, x):
        # x is (B, S, D)
        B, S, D = x.shape
        outs = []
        for h in self.heads:
            o = h(x)  # (B, S, 1)
            outs.append(o)
        out = torch.cat(outs, dim=-1)  # (B, S, out_dim)
        return out

    def load_from_linear_state(self, state_dict):
        """Load weights from a state_dict of an nn.Linear of shape (out_dim, D_in)

        state_dict should be a mapping with 'weight' and (optionally) 'bias'.
        """
        w = state_dict.get('weight', None)
        b = state_dict.get('bias', None)
        if w is None:
            raise ValueError('state_dict missing weight')
        w = w.copy() if isinstance(w, (list, tuple)) else w
        # w expected shape (out_dim, D)
        w_t = torch.as_tensor(w)
        if w_t.shape[0] != self.out_dim:
            raise ValueError('mismatched out_dim in load')
        for i, h in enumerate(self.heads):
            h.weight.data.copy_(w_t[i:i+1, :])
            if b is not None:
                b_t = torch.as_tensor(b)
                h.bias.data.copy_(b_t[i:i+1])

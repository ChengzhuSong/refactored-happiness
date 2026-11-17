"""One-stage baseline: every attribute of every element is a token in one transformer.

Drop-in replacement for AttributeStage + ElementStage with the same call
signatures, so training and evaluation code only differ in how the two
modules are constructed:

  FlatAttributeStage  - the same AttributeTokenizer, but returns the raw
                        attribute tokens (B, S, N_attr, d_attr) instead of
                        pooling them into one vector per element.
  OneStageElementStage - adds element-level tags (element type, slot id,
                        masked-attribute id) to every token of that element,
                        runs one transformer over all S * N_attr tokens, then
                        pools each element's tokens into (B, S, D_elem) for the
                        existing decoders.

Information flow matches the two-stage model: the tokens of a target element
(one with a masked attribute) can attend to each other and to every other
valid element, but other elements cannot attend to the target, just as the
two-stage ElementStage drops the target slot from its keys.
"""
from typing import Optional

import torch
import torch.nn as nn

from models.two_stage_transformer import AttentionPooler, AttributeStage, AttributeTokenizer, ElementStage


class FlatAttributeStage(nn.Module):
    def __init__(
        self,
        img_dim: int = 512,
        text_render_dim: int = 0,
        txt_dim: int = 512,
        pos_dim: int = 2,
        size_dim: int = 2,
        aspect_dim: int = 0,
        angle_dim: int = 1,
        opacity_dim: int = 1,
        num_fonts: int = 1,
        font_emb_dim: int = 32,
        d_attr: int = 256,
        D_elem: int = 512,
        **kw,
    ) -> None:
        super().__init__()
        self.tokenizer = AttributeTokenizer(
            img_dim=img_dim,
            text_render_dim=text_render_dim,
            txt_dim=txt_dim,
            pos_dim=pos_dim,
            size_dim=size_dim,
            aspect_dim=aspect_dim,
            angle_dim=angle_dim,
            opacity_dim=opacity_dim,
            font_emb_dim=font_emb_dim,
            d_attr=d_attr,
            num_fonts=num_fonts,
        )
        self.d_attr = d_attr
        self.D_elem = D_elem

    def forward(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        pos: torch.Tensor,
        size: torch.Tensor,
        angle: torch.Tensor,
        opacity: torch.Tensor,
        font_idx: torch.Tensor,
        text_render: Optional[torch.Tensor] = None,
        aspect: Optional[torch.Tensor] = None,
        slot_attr_mask: Optional[torch.Tensor] = None,
        slot_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Returns attribute tokens (B, S, N_attr, d_attr)."""
        return self.tokenizer(
            img,
            txt,
            pos,
            size,
            angle,
            opacity,
            font_idx,
            text_render=text_render,
            aspect=aspect,
            slot_attr_mask=slot_attr_mask,
            slot_mask=slot_mask,
        )


class OneStageElementStage(nn.Module):
    def __init__(
        self,
        d_attr: int = 128,
        D_elem: int = 256,
        num_roles: int = 1,
        max_slots: int = 64,
        n_heads: int = 8,
        num_layers: int = 4,
        mlp_mult: int = 4,
        dropout: float = 0.1,
        num_attributes: int = 0,
    ) -> None:
        super().__init__()
        self.D_elem = D_elem
        self.n_heads = n_heads
        self.num_roles = max(1, int(num_roles))
        self.max_slots = int(max_slots)
        self.num_attributes = int(num_attributes)
        self.token_proj = nn.Linear(d_attr, D_elem)
        self.role_emb = nn.Embedding(self.num_roles, D_elem)
        self.slot_pos_emb = nn.Embedding(self.max_slots, D_elem)
        if self.num_attributes > 0:
            self.masked_attr_emb = nn.Embedding(self.num_attributes + 1, D_elem)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_elem,
            nhead=n_heads,
            dim_feedforward=D_elem * mlp_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.pooler = AttentionPooler(d_attr=D_elem)

    def element_tags(self, B, S, device, role_idx, masked_attr_id, masked_attr_mask):
        """Per-element tag (B, S, D) added to all of that element's tokens."""
        tag = self.slot_pos_emb(torch.arange(S, device=device)).unsqueeze(0).expand(B, S, -1)
        if role_idx is not None:
            rid = role_idx.clamp(min=0, max=self.role_emb.num_embeddings - 1).long().to(device)
            tag = tag + self.role_emb(rid)
        if masked_attr_mask is not None:
            mam = masked_attr_mask.to(device=device, dtype=torch.bool)
            attr_emb = self.masked_attr_emb(torch.arange(1, self.num_attributes + 1, device=device))
            aemb = torch.einsum("bsn,nd->bsd", mam.float(), attr_emb)
            no_mask = ~mam.any(dim=-1)
            aemb = aemb + no_mask.unsqueeze(-1).float() * self.masked_attr_emb.weight[0].view(1, 1, -1)
            tag = tag + aemb
        elif masked_attr_id is not None:
            tag = tag + self.masked_attr_emb(masked_attr_id.clamp(min=0, max=self.num_attributes).long().to(device))
        return tag

    def forward(
        self,
        elem_emb: torch.Tensor,
        role_idx: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        masked_attr_id: Optional[torch.Tensor] = None,
        masked_attr_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """elem_emb: attribute tokens (B, S, N, d_attr) from FlatAttributeStage.

        ``mask`` follows the ElementStage convention: 1 for elements other
        elements may attend to (valid and not a target), 0 otherwise.
        Returns (B, S, D_elem).
        """
        tokens = elem_emb
        B, S, N, _ = tokens.shape
        device = tokens.device

        if masked_attr_mask is not None:
            target = masked_attr_mask.to(device=device, dtype=torch.bool).any(dim=-1)
        elif masked_attr_id is not None:
            target = masked_attr_id.to(device) > 0
        else:
            target = torch.zeros((B, S), dtype=torch.bool, device=device)
        visible = mask.to(device=device).bool() if mask is not None else torch.ones((B, S), dtype=torch.bool, device=device)
        valid = visible | target

        # Valid slots are stored contiguously from slot 0, so drop trailing padding.
        used = valid.any(dim=0).nonzero()
        S_eff = int(used.max().item()) + 1 if used.numel() else 1

        tag = self.element_tags(B, S, device, role_idx, masked_attr_id, masked_attr_mask)
        x = self.token_proj(tokens[:, :S_eff]) + tag[:, :S_eff].unsqueeze(2)
        L = S_eff * N
        x = x.reshape(B, L, self.D_elem)

        slot_of = torch.arange(S_eff, device=device).repeat_interleave(N)
        same_slot = slot_of.view(1, L, 1) == slot_of.view(1, 1, L)
        key_valid = valid[:, :S_eff].repeat_interleave(N, dim=1).view(B, 1, L)
        key_target = target[:, :S_eff].repeat_interleave(N, dim=1).view(B, 1, L)
        allowed = key_valid & (~key_target | same_slot)
        # Every query may attend to itself so no attention row is fully masked.
        allowed = allowed | torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0)
        attn_mask = (~allowed).repeat_interleave(self.n_heads, dim=0)

        out = self.transformer(x, mask=attn_mask)
        pooled = self.pooler(out.reshape(B * S_eff, N, self.D_elem)).view(B, S_eff, self.D_elem)
        if S_eff < S:
            pooled = torch.cat([pooled, pooled.new_zeros(B, S - S_eff, self.D_elem)], dim=1)
        return pooled


def build_stages(
    architecture: str,
    *,
    img_dim: int,
    text_render_dim: int,
    txt_dim: int,
    aspect_dim: int,
    d_attr: int,
    D_elem: int,
    num_fonts: int,
    num_roles: int,
    max_slots: int,
    num_attributes: int,
    one_stage_layers: int = 4,
    patch_dim: int = 0,
):
    """Return (attr_stage, elem_stage) for 'two-stage' or 'one-stage'. patch_dim > 0: spatial image tokens (two-stage)."""
    common = dict(
        img_dim=img_dim,
        text_render_dim=text_render_dim,
        txt_dim=txt_dim,
        aspect_dim=aspect_dim,
        d_attr=d_attr,
        D_elem=D_elem,
        num_fonts=num_fonts,
    )
    if architecture == "two-stage":
        return (
            AttributeStage(**common),
            ElementStage(D_elem=D_elem, num_roles=num_roles, max_slots=max_slots, num_attributes=num_attributes,
                         patch_dim=patch_dim),
        )
    if architecture == "one-stage":
        if patch_dim:
            raise ValueError("patch tokens are only implemented for the two-stage architecture")
        return (
            FlatAttributeStage(**common),
            OneStageElementStage(
                d_attr=d_attr,
                D_elem=D_elem,
                num_roles=num_roles,
                max_slots=max_slots,
                num_layers=one_stage_layers,
                num_attributes=num_attributes,
            ),
        )
    raise ValueError(f"Unknown architecture: {architecture}")


def architecture_from_checkpoint(ckpt):
    """Architecture name and one-stage depth stored in a training checkpoint."""
    cfg = ckpt.get("model_config") or {}
    return cfg.get("architecture", "two-stage"), int(cfg.get("one_stage_layers", 4))

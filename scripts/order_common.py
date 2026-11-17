"""Shared setup for the text-order experiments (2026-11-12): load the 2-stage position model and the poster inputs, and
predict text positions with some texts removed and others given at chosen (e.g. predicted) positions.

Used by scripts/order_pilot_all_orders.py; same model code path as scripts/ceiling_text_context.py and
scripts/analyze_element_group_influence.py. Positions are top-left corners in the input's units (canvas px / 1000).
2026-11-13: also loads the size-hidden retrains (scripts/run_order_retrain.sh): if the checkpoint masked 'pos,size',
the target's size is hidden and predicted too, and the predicted center is turned into a top-left corner with the
PREDICTED size; checkpoints trained with --drop-text-render ignore the text_render field.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.heads import load_decoder_state, make_decoder  # noqa: E402
from scripts.analyze_attribute_influence_maskedattr import (  # noqa: E402
    compute_aspect_ratio,
    convert_pos_prediction_for_display,
    load_canvas_sizes,
    load_poster_ids,
    make_models,
    parse_context_mask_attrs,
)
from scripts.analyze_element_group_influence import element_groups  # noqa: E402

DEFAULT_CKPT = "checkpoints/textae_tightbbox_pos_center_canvasnorm_balanced_smoothl1_rawfont/best_epoch.pth"


class PositionSetup:
    def __init__(self, model_ckpt=DEFAULT_CKPT, split="test_textae_tighttext", base_dir="data/crello", device="cpu",
                 element_table=None):
        self.device = torch.device(device)
        base_dir = Path(base_dir)
        prefix = base_dir / f"poster_input_{split}"
        self.x_all = np.load(f"{prefix}_X.npy", mmap_mode="r")
        self.mask_all = np.asarray(np.load(f"{prefix}_mask.npy"))
        self.font_all = np.asarray(np.load(f"{prefix}_font_idx.npy"))
        self.type_all = np.asarray(np.load(f"{prefix}_type_idx.npy"))
        with open(f"{prefix}_schema.json", encoding="utf-8") as handle:
            schema = json.load(handle)
        ckpt = torch.load(model_ckpt, map_location="cpu", weights_only=False)
        ckpt_args = ckpt.get("args") or {}
        ckpt_task = ckpt.get("task") or {}
        if ckpt_task.get("text_render_dropped") or ckpt_args.get("drop_text_render"):
            schema = {**schema, "fields": [f for f in schema["fields"] if f["name"] != "text_render"]}
        self.fields = {f["name"]: f for f in schema["fields"]}
        self.poster_ids = load_poster_ids(f"{prefix}_index.csv")
        self.canvas_all = load_canvas_sizes(str(base_dir), split, self.x_all.shape[0], coord_scale=1000.0)
        self.tokenizer_order = ckpt.get("tokenizer_order", ["image", "text", "pos", "size", "angle", "opacity", "font"])
        self.attr_stage, self.elem_stage, _, _ = make_models(
            ckpt, schema, self.fields, self.tokenizer_order, self.font_all, self.type_all, self.x_all.shape[1])
        self.attr_stage.load_state_dict(ckpt["attr_stage"])
        self.elem_stage.load_state_dict(ckpt["elem_stage"])
        self.decoder = make_decoder(256, self.fields["pos"]["dim"])
        load_decoder_state(self.decoder, ckpt["decoders"]["pos"])
        self.context_mask_attrs = parse_context_mask_attrs("auto", ckpt_args, "pos", self.tokenizer_order)
        self.size_hidden = "size" in self.context_mask_attrs
        self.size_decoder = None
        if self.size_hidden:
            assert (ckpt_args.get("size_output_activation") or "none") == "none", "size activation not handled"
            self.size_decoder = make_decoder(256, self.fields["size"]["dim"])
            load_decoder_state(self.size_decoder, ckpt["decoders"]["size"])
        self.stages = [m for m in (self.attr_stage, self.elem_stage, self.decoder, self.size_decoder) if m is not None]
        for module in self.stages:
            module.to(self.device).eval()
        self.use_aspect = bool(ckpt_args.get("use_aspect_ratio") or "aspect" in self.tokenizer_order)
        self.aspect_tf = ckpt_args.get("aspect_ratio_transform") or ckpt_task.get("aspect_ratio_transform") or "log"
        self.pos_tf = ckpt_args.get("pos_target_transform") or ckpt_task.get("pos_target_transform") or "coordinate"
        self.pos_norm = ckpt_args.get("pos_target_normalization") or ckpt_task.get("pos_target_normalization") or "fixed"
        self.size_s, self.size_e = self.fields["size"]["offset"]
        self.pos_s, self.pos_e = self.fields["pos"]["offset"]
        self.group, _ = element_groups(self.x_all, self.mask_all, self.font_all, self.type_all, self.canvas_all, self.fields)
        cfg = ckpt.get("model_config") or {}
        self.patches = None  # spatial image tokens (2026-11-16, scripts/build_base_layer_patches.py)
        if int(cfg.get("patch_dim", 0)) > 0:
            self.patches = np.load(base_dir / f"patches_{split.split('_')[0]}_{cfg['patch_features']}.npy", mmap_mode="r")
            assert self.patches.shape[0] == self.x_all.shape[0], "patch rows do not match the poster inputs"
        self.text_strings = self._load_texts(base_dir, split, element_table)

    def _load_texts(self, base_dir, split, element_table):
        """slot k of a poster = its k-th element by element_index (checked on 200 test posters, 2026-11-12)"""
        source = element_table or base_dir / f"crello_{split.split('_')[0]}_elements_per_image_textae_tighttext.parquet"
        if not Path(source).exists():
            return None
        el = pd.read_parquet(source, columns=["poster_id", "element_index", "text"])
        by_poster = {pid: g.sort_values("element_index")["text"].fillna("").astype(str).tolist()
                     for pid, g in el.groupby("poster_id")}
        out = []
        for pid in self.poster_ids:
            key = str(pid).split("'")[1] if "'" in str(pid) else str(pid)
            out.append(by_poster.get(key))
        return out

    def texts(self, p):
        return [int(s) for s in np.flatnonzero(self.group[p] == 0)]

    def gt(self, p, slot):
        return np.asarray(self.x_all[p, slot, self.pos_s:self.pos_e], dtype=float)

    def size(self, p, slot):
        return np.asarray(self.x_all[p, slot, self.size_s:self.size_e], dtype=float)

    def predict(self, p, rows, dropout=False, chunk=256, return_hidden=False, boxes=False, patches=None):
        """rows: list of (target_slot, removed_slots, {slot: value written into the input}); a value is a top-left
        position (2,) or a box (4,) = top-left + width/height (size-hidden setting: placed texts get predicted boxes),
        or a dict {"x": full feature vector, "type": type id} that replaces the whole element (image swap tests).
        Returns top-left positions (len(rows), 2), or with boxes=True boxes (len(rows), 4) whose size is the
        predicted size if the model hides it, else the given size; return_hidden: also the element-stage vector of
        each target (len(rows), 256); patches: (cells, dim) spatial tokens replacing the poster's own (swap tests)"""
        out = [self._predict(p, rows[i:i + chunk], dropout, return_hidden, patches) for i in range(0, len(rows), chunk)]
        width = 4 if boxes else 2
        if return_hidden:
            if not out:
                return np.zeros((0, width)), np.zeros((0, 256))
            return np.concatenate([o[0] for o in out])[:, :width], np.concatenate([o[1] for o in out])
        return np.concatenate(out)[:, :width] if out else np.zeros((0, width))

    def _predict(self, p, rows, dropout, return_hidden=False, patches=None):
        b, slots, dev = len(rows), self.x_all.shape[1], self.device
        x_np = np.repeat(np.array(self.x_all[p:p + 1]), b, 0)
        vm_np = np.repeat(self.mask_all[p:p + 1], b, 0) == 1
        typ_np = np.repeat(self.type_all[p:p + 1], b, 0).copy()
        for r, (_, removed, overrides) in enumerate(rows):
            vm_np[r, list(removed)] = False
            for slot, value in overrides.items():
                if isinstance(value, dict):  # whole element replaced (image swap tests): {"x": features, "type": id}
                    x_np[r, slot] = value["x"]
                    typ_np[r, slot] = value.get("type", typ_np[r, slot])
                    vm_np[r, slot] = True
                    continue
                value = np.asarray(value, dtype=float)
                x_np[r, slot, self.pos_s:self.pos_e] = value[:2]
                if len(value) == 4:
                    x_np[r, slot, self.size_s:self.size_e] = value[2:]
        x = torch.from_numpy(x_np).float().to(dev)
        font = torch.from_numpy(np.repeat(self.font_all[p:p + 1], b, 0)).long().to(dev)
        typ = torch.from_numpy(typ_np).long().to(dev)
        vm = torch.from_numpy(vm_np).to(dev)

        def field(name):
            start, end = self.fields[name]["offset"]
            return x[:, :, start:end]

        sampled = torch.zeros((b, slots), dtype=torch.bool, device=dev)
        for r, (target, _, _) in enumerate(rows):
            sampled[r, target] = True
        attr_mask = torch.zeros((b, slots, len(self.tokenizer_order)), dtype=torch.bool, device=dev)
        masked_id = torch.zeros((b, slots), dtype=torch.long, device=dev)
        for attr in self.context_mask_attrs:
            k = self.tokenizer_order.index(attr)
            attr_mask[:, :, k] = sampled
            masked_id[sampled] = k + 1
        input_mask = vm.clone()
        input_mask[sampled] = False
        size_t = field("size")
        stages = self.stages
        if dropout:  # Monte Carlo dropout for an uncertainty estimate
            for m in stages:
                m.train()
        try:
            with torch.no_grad():
                elem = self.attr_stage(
                    field("image"), field("text"), field("pos"), size_t, field("angle"), field("opacity"), font,
                    text_render=field("text_render") if "text_render" in self.fields else None,
                    aspect=compute_aspect_ratio(size_t, self.aspect_tf) if self.use_aspect else None,
                    slot_attr_mask=attr_mask,
                )
                pf = None
                if self.patches is not None:
                    src = np.asarray(self.patches[p] if patches is None else patches, dtype=np.float32)
                    pf = torch.from_numpy(np.repeat(src[None], b, 0)).to(dev)
                ctx = self.elem_stage(elem, role_idx=typ, mask=input_mask, masked_attr_id=masked_id,
                                      masked_attr_mask=attr_mask, patch_feats=pf)
                pred = self.decoder(ctx).cpu().numpy().astype(float)
                size_pred = self.size_decoder(ctx).cpu().numpy().astype(float) if self.size_hidden else None
                hidden = ctx.cpu().numpy().astype(float) if return_hidden else None
        finally:
            for m in stages:
                m.eval()
        out, hid = [], []
        for r, (target, _, _) in enumerate(rows):
            o = pred[r, target]
            size = np.maximum(size_pred[r, target], 1e-4) if self.size_hidden else self.size(p, target)
            if self.pos_tf != "coordinate" or self.pos_norm != "fixed":
                o = convert_pos_prediction_for_display(o, size, None, self.pos_tf, self.pos_norm, self.canvas_all[p])
            out.append(np.concatenate([np.asarray(o, dtype=float), np.asarray(size, dtype=float)]))
            if return_hidden:
                hid.append(hidden[r, target])
        return (np.stack(out), np.stack(hid)) if return_hidden else np.stack(out)

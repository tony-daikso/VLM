"""Token route dataset / collate (arms X1 / X2 / X3). DataLoader must use pin_memory=False.

Prompt = the U-gt / T-gt prompt (scan line, patient line, 14-class cue line, measurement line, task line) with the
"<image>" line replaced by the interleaved unit block:
    <|vision_start|>Image tokens by anatomical unit:
    liver: <|image_pad|><|image_pad|>
    hepatic hilum and bile ducts: <|image_pad|><|image_pad|><|image_pad|>
    ...
    left rib 12: <|image_pad|><|image_pad|><|vision_end|>
Train rows: --cue-source gt_dropout rebuilds the cue line from the train report labels at every read (m4_data.CueGT,
exactly as U-gt / T-gt); val / inference rows keep the classifier line of the jsonl.
"""
from __future__ import annotations

import csv
import json
import random
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

from m4_common import BACKBONES, DISEASES, SYSTEM, parse_cue, replace_cue
from m4_data import ASSIST_PREFIX

BLOCK_HEAD = "Image tokens by anatomical unit:"


def read_meta_unit(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["tok"]))
    return rows


def render_image_block(layout, backbone="lingshu7b"):
    bb = BACKBONES[backbone]
    lines = [f"{u['label']}: " + bb["img_token"] * u["q"] for u in layout["units"]]
    return bb["img_start"] + BLOCK_HEAD + "\n" + "\n".join(lines) + bb["img_end"]


def chatml_tr(prompt, layout, backbone="lingshu7b"):
    user = prompt.replace("<image>", render_image_block(layout, backbone))
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            + ASSIST_PREFIX[BACKBONES[backbone]["chat"]])


class TRDataset(Dataset):
    """aux_fx_other: "case" (default) | "neg" | "off" for source-2 labels (non-vertebral bone units, case fracture)."""

    def __init__(self, jsonl, tokenizer, layout, feat_root, max_len=1536, limit=0, backbone="lingshu7b", train=True,
                 cue_gt=None, pos_line_weight=1.0, aux=False, aux_fx_other="case", allow_test=False,
                 with_labels=None):
        """train=True: gt cue + line weights (train rows); with_labels (default = train): build input_ids / labels
        (val loss: train=False, with_labels=True; generation: both False)."""
        self.rows = []
        with open(jsonl) as f:
            for line in f:
                r = json.loads(line)
                if r["split"] == "test" and not allow_test:
                    raise SystemExit("test split is locked")
                self.rows.append(r)
                if limit and len(self.rows) >= limit:
                    break
        self.tk, self.layout, self.feat_root, self.max_len = tokenizer, layout, feat_root.rstrip("/"), max_len
        self.backbone, self.train = backbone, train
        self.with_labels = train if with_labels is None else with_labels
        self.cue_gt = cue_gt if train else None
        if self.cue_gt is not None and any(r["split"] != "train" for r in self.rows):
            raise SystemExit("gt cues are train-only")
        self.pos_line_weight = pos_line_weight if train else 1.0
        self.aux, self.aux_fx_other = aux, aux_fx_other
        self.end_ids = tokenizer("<|im_end|>", add_special_tokens=False)["input_ids"]
        ids = tokenizer(BACKBONES[backbone]["img_token"], add_special_tokens=False)["input_ids"]
        assert len(ids) == 1
        self.img_id = ids[0]
        self.n_img = layout["n_img"]

    def __len__(self):
        return len(self.rows)

    def features(self, r):
        z = np.load(f"{self.feat_root}/{r['feature_path'].split('features/')[-1]}")
        return torch.from_numpy(z["tok"].astype(np.float16)), torch.from_numpy(z["mask"].astype(bool))

    def aux_tensor(self, r):
        y = torch.full((len(self.layout["units"]), len(DISEASES)), -1, dtype=torch.int8)
        for u, d, v, src in r["aux"]:
            if src == 2:
                if self.aux_fx_other == "off" or (self.aux_fx_other == "neg" and v == 1):
                    continue
            y[u, d] = v
        return y

    def target_ids(self, target, line_pos):
        """target token ids (+ <|im_end|>) and per-token weights: tokens of a positive line (line_pos 1, incl. its
        newline) get pos_line_weight, all others 1."""
        if self.pos_line_weight == 1.0:
            return self.tk(target, add_special_tokens=False)["input_ids"] + self.end_ids, None
        spans, c = [], 0
        for ln, p in zip(target.split("\n"), line_pos):
            if p:
                spans.append((c, c + len(ln) + 1))
            c += len(ln) + 1
        enc = self.tk(target, add_special_tokens=False, return_offsets_mapping=True)
        w = [self.pos_line_weight if any(a < e and s < b for s, e in spans) else 1.0 for a, b in enc["offset_mapping"]]
        return enc["input_ids"] + self.end_ids, w + [1.0] * len(self.end_ids)

    def __getitem__(self, i):
        r = self.rows[i]
        prompt = r["prompt"]
        if self.cue_gt is not None:
            probs, _, _ = self.cue_gt.probs(r["case_id"], random, parse_cue(prompt)[0])
            prompt = replace_cue(prompt, probs)
        p = self.tk(chatml_tr(prompt, self.layout, self.backbone), add_special_tokens=False)["input_ids"]
        assert sum(x == self.img_id for x in p) == self.n_img
        item = {"case_id": r["case_id"], "prompt_ids": p}
        if self.with_labels:
            t, w = self.target_ids(r.get("target", ""), r.get("line_pos", []))
            n = self.max_len - len(p)
            if len(t) > n:                                       # should never happen (seqlen_stats.py checks)
                print(f"[warn] target truncated: prompt {len(p)} + target {len(t)} > max_len {self.max_len}",
                      file=sys.stderr, flush=True)
                t, w = t[:max(n, 1)], (w[:max(n, 1)] if w is not None else None)
            item["input_ids"], item["labels"] = p + t, [-100] * len(p) + t
            if w is not None:
                item["loss_w"] = [0.0] * len(p) + w
            if self.aux:
                item["aux_y"] = self.aux_tensor(r)
        item["tok"], item["mask"] = self.features(r)
        return item


def collate(batch, pad_id, train=True):
    """train: right padding; generation: left padding (prompt only)."""
    key = "input_ids" if train else "prompt_ids"
    L = max(len(b[key]) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long) if train else None
    w = torch.zeros((len(batch), L), dtype=torch.float32) if train and "loss_w" in batch[0] else None
    aid = torch.zeros((len(batch), L), dtype=torch.long) if train and "ans_id" in batch[0] else None   # W arms
    for i, b in enumerate(batch):
        n = len(b[key])
        sl = slice(0, n) if train else slice(L - n, L)
        ids[i, sl] = torch.tensor(b[key])
        att[i, sl] = 1
        if train:
            lab[i, sl] = torch.tensor(b["labels"])
            if w is not None:
                w[i, sl] = torch.tensor(b["loss_w"])
            if aid is not None:
                aid[i, sl] = torch.tensor(b["ans_id"])
    out = {"case_id": [b["case_id"] for b in batch], "input_ids": ids, "attention_mask": att,
           "tok": torch.stack([b["tok"] for b in batch]), "mask": torch.stack([b["mask"] for b in batch])}
    if train:
        out["labels"] = lab
    if w is not None:
        out["loss_w"] = w
    if aid is not None:
        out["ans_id"] = aid
        out["is_qa"] = torch.tensor([b["is_qa"] for b in batch], dtype=torch.bool)
    if "aux_y" in batch[0]:
        out["aux_y"] = torch.stack([b["aux_y"] for b in batch])
    if train and any("rc" in b for b in batch):                       # R arms: report-token contrastive pairs
        out["rc"] = [(i, b["rc"]) for i, b in enumerate(batch) if "rc" in b]
    return out

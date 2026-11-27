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

Arm Y1 (--target-prefix unitlist, 2026-11-24): the training target starts with one structured line built from the SAME
generic unit-abnormal labels the X2 aux heads use (aux_tensor, --aux-fx-other semantics), then the report:
    Abnormal units: right kidney (hydronephrosis); T12 vertebra, L1 vertebra (fracture); ...
    Report:
    [tag] sentence ...
Units = prompt labels (unit_layout.json "label"), grouped per disease (prompt disease name), groups in order of their
first unit in the layout; "Abnormal units: none" when no unit is flagged. At inference split_unitlist() strips the line.
"""
from __future__ import annotations

import csv
import json
import random
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

from m4_common import BACKBONES, DISEASES, NAME, SYSTEM, parse_cue, replace_cue
from m4_data import ASSIST_PREFIX

BLOCK_HEAD = "Image tokens by anatomical unit:"
LIST_HEAD = "Abnormal units:"
REPORT_HEAD = "Report:"


def unit_list_line(layout, y):
    """y: [U, 14] int8 aux label matrix (1 pos / 0 neg / -1 masked) -> "Abnormal units: ..." (positives only)."""
    groups = {}
    for ui, u in enumerate(layout["units"]):
        for di in range(len(DISEASES)):
            if int(y[ui, di]) == 1:
                groups.setdefault(di, []).append(u["label"])
    if not groups:
        return LIST_HEAD + " none"
    return LIST_HEAD + " " + "; ".join(", ".join(us) + f" ({NAME[DISEASES[di]]})" for di, us in groups.items())


def split_unitlist(text):
    """generated text -> (list line or "", report text). Report = everything after the first "Report:" line; without it,
    the text minus any "Abnormal units:" line."""
    lines = (text or "").split("\n")
    for i, l in enumerate(lines):
        if l.strip().startswith(REPORT_HEAD):
            head = [x for x in lines[:i] if x.strip().startswith(LIST_HEAD)]
            rest = l.strip()[len(REPORT_HEAD):].strip()
            return (head[0].strip() if head else ""), "\n".join(([rest] if rest else []) + lines[i + 1:])
    head = [x for x in lines if x.strip().startswith(LIST_HEAD)]
    return (head[0].strip() if head else ""), "\n".join(x for x in lines if not x.strip().startswith(LIST_HEAD))


def parse_unitlist(line, layout):
    """list line -> (set of (unit index, disease index), n unparsed items). "none" -> empty set."""
    body = line.strip()[len(LIST_HEAD):].strip() if line.strip().startswith(LIST_HEAD) else line.strip()
    lab2u = {u["label"]: i for i, u in enumerate(layout["units"])}
    name2d = {NAME[d]: i for i, d in enumerate(DISEASES)}
    out, bad = set(), 0
    if not body or body.rstrip(".") == "none":
        return out, 0
    for grp in body.split(";"):
        grp = grp.strip().rstrip(".")
        if not grp:
            continue
        i = grp.rfind("(")
        if i < 0 or not grp.endswith(")") or grp[i + 1:-1].strip() not in name2d:
            bad += 1
            continue
        di = name2d[grp[i + 1:-1].strip()]
        for un in grp[:i].split(","):
            un = un.strip()
            if un in lab2u:
                out.add((lab2u[un], di))
            elif un:
                bad += 1
    return out, bad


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
                 with_labels=None, target_prefix="none"):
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
        if target_prefix not in ("none", "unitlist"):
            raise SystemExit(f"unknown target_prefix {target_prefix}")
        self.target_prefix = target_prefix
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
            target, line_pos = r.get("target", ""), r.get("line_pos", [])
            if self.target_prefix == "unitlist":
                target = unit_list_line(self.layout, self.aux_tensor(r)) + "\n" + REPORT_HEAD + "\n" + target
                line_pos = [0, 0] + list(line_pos)
            t, w = self.target_ids(target, line_pos)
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
    for i, b in enumerate(batch):
        n = len(b[key])
        sl = slice(0, n) if train else slice(L - n, L)
        ids[i, sl] = torch.tensor(b[key])
        att[i, sl] = 1
        if train:
            lab[i, sl] = torch.tensor(b["labels"])
            if w is not None:
                w[i, sl] = torch.tensor(b["loss_w"])
    out = {"case_id": [b["case_id"] for b in batch], "input_ids": ids, "attention_mask": att,
           "tok": torch.stack([b["tok"] for b in batch]), "mask": torch.stack([b["mask"] for b in batch])}
    if train:
        out["labels"] = lab
    if w is not None:
        out["loss_w"] = w
    if "aux_y" in batch[0]:
        out["aux_y"] = torch.stack([b["aux_y"] for b in batch])
    return out

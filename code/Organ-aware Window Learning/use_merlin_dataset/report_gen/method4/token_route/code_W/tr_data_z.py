"""Z arms (2026-11-26): report + multi-attribute QA in one multi-turn conversation per case (token route, Y2 raw
tokenizer). Built on tr_data.TRDataset (same prompt, cue rebuild, aux labels, features).

Per read of a train row with QA items (qa_jsonl: {case_id, items: [{q, a, attr, src, must}]}):
  k = randint(qa_min, qa_max) items (items with must=1 first, then random), order chosen at random:
    report-first (1 - qa_first_p): user = original prompt (task line "Write the report ...")  -> assistant report,
                                   then k turns  user = question -> assistant answer
    QA-first (qa_first_p):         user = original prompt with its task line replaced by question 1 -> answer 1,
                                   questions 2..k, then user = the original task line -> assistant report
  LM loss on the report and on every answer (+ <|im_end|>); system / user / question tokens get -100.
  QA turns that would push the sequence over max_len are dropped (report always kept).
Rows without QA items = the plain report sample (identical to Y2). Val loss rows: TRDataset (report only).
QA-first, one question, no report = the held-out direct-question evaluation format (build_qa_prompt).
"""
from __future__ import annotations

import json
import random

from m4_common import parse_cue, replace_cue
from m4_data import ASSIST_PREFIX
from m4_common import BACKBONES
from tr_data import TRDataset, chatml_tr

TASK_PREFIX = "Write the report sentences"


def split_task(prompt):
    """-> (prompt without the task line, task line). The task line is the last line of every token-route prompt."""
    head, _, last = prompt.rpartition("\n")
    assert last.startswith(TASK_PREFIX), last[:60]
    return head, last


def build_qa_prompt(prompt, question):
    head, _ = split_task(prompt)
    return head + "\n" + question


class TRZDataset(TRDataset):
    def __init__(self, *args, qa_jsonl=None, qa_min=3, qa_max=6, qa_first_p=0.5, **kw):
        super().__init__(*args, **kw)
        self.qa = {}
        if qa_jsonl:
            for l in open(qa_jsonl):
                r = json.loads(l)
                if r.get("items"):
                    self.qa[r["case_id"]] = r["items"]
        self.qa_min, self.qa_max, self.qa_first_p = qa_min, qa_max, qa_first_p
        chat = BACKBONES[self.backbone]["chat"]
        self.asst = ASSIST_PREFIX[chat]
        n = sum(r["case_id"] in self.qa for r in self.rows)
        print(f"[qa] {len(self.qa)} cases with QA items, {n}/{len(self.rows)} rows covered; k {qa_min}-{qa_max}, "
              f"QA-first p {qa_first_p}", flush=True)

    def enc(self, s):
        return self.tk(s, add_special_tokens=False)["input_ids"]

    def pick(self, items):
        must = [x for x in items if x.get("must")]
        rest = [x for x in items if not x.get("must")]
        random.shuffle(must)
        random.shuffle(rest)
        k = random.randint(self.qa_min, self.qa_max)
        return (must + rest)[:max(k, len(must))]

    def __getitem__(self, i):
        r = self.rows[i]
        items = self.qa.get(r["case_id"]) if self.with_labels else None
        if not items:
            return super().__getitem__(i)
        prompt = r["prompt"]
        if self.cue_gt is not None:
            probs, _, _ = self.cue_gt.probs(r["case_id"], random, parse_cue(prompt)[0])
            prompt = replace_cue(prompt, probs)
        qa = self.pick(items)
        rep = self.enc(r.get("target", "")) + self.end_ids
        nl_user = self.enc("\n<|im_start|>user\n")
        tail = self.enc("<|im_end|>\n" + self.asst)
        qa_first = random.random() < self.qa_first_p
        head, task = split_task(prompt)
        ids, lab = [], []

        def add(seg, train):
            ids.extend(seg)
            lab.extend(seg if train else [-100] * len(seg))

        def turn_ids(q, a):
            return nl_user + self.enc(q) + tail, self.enc(a) + self.end_ids

        if qa_first:
            p0 = self.enc(chatml_tr(head + "\n" + qa[0]["q"], self.layout, self.backbone))
            a0 = self.enc(qa[0]["a"]) + self.end_ids
            last_u = nl_user + self.enc(task) + tail
            budget = self.max_len - len(p0) - len(a0) - len(last_u) - len(rep)
            add(p0, False)
            add(a0, True)
            for x in qa[1:]:
                u, a = turn_ids(x["q"], x["a"])
                if len(u) + len(a) > budget:
                    break
                budget -= len(u) + len(a)
                add(u, False)
                add(a, True)
            add(last_u, False)
            add(rep, True)
        else:
            p = self.enc(chatml_tr(prompt, self.layout, self.backbone))
            add(p, False)
            add(rep, True)
            budget = self.max_len - len(ids)
            for x in qa:
                u, a = turn_ids(x["q"], x["a"])
                if len(u) + len(a) > budget:
                    break
                budget -= len(u) + len(a)
                add(u, False)
                add(a, True)
        if len(ids) > self.max_len:                        # report alone too long (never with max_len 2816)
            ids, lab = ids[:self.max_len], lab[:self.max_len]
        assert sum(x == self.img_id for x in ids) == self.n_img
        item = {"case_id": r["case_id"], "prompt_ids": ids, "input_ids": ids, "labels": lab}
        if self.aux:
            item["aux_y"] = self.aux_tensor(r)
        item["tok"], item["mask"] = self.features(r)
        return item

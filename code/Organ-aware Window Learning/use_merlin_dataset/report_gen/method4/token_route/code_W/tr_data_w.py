"""W arms (2026-11-26): one-epoch sample plan (build_qa_w.py plan_<ARM>.jsonl) on top of tr_data.TRDataset.

  mode "report": exactly the Y2 / Z report sample (gt cue line rebuilt with 30% dropout, report LM loss), no QA.
  mode "qa":     QA-only sample, NO cue line (replace_cue(prompt, {}), measurement / scan / patient lines kept):
                 user = prompt head + question 1 -> answer 1, then user = question j -> answer j (j = 2..k); no report.
                 LM loss on every answer (+ <|im_end|>); "ans_id" marks the target tokens of answer j with j (report /
                 prompt tokens 0) so the trainer can sum log p per answer for the image-contrastive margin loss.
Every item carries "is_qa". Turns that would pass max_len are dropped (never with 6-8 short answers at max_len 2816).
"""
from __future__ import annotations

import json

from m4_common import BACKBONES, CUE_PREFIX, replace_cue
from m4_data import ASSIST_PREFIX
from tr_data import TRDataset, chatml_tr
from tr_data_z import split_task


class TRWDataset(TRDataset):
    def __init__(self, *args, plan_jsonl=None, **kw):
        super().__init__(*args, **kw)
        self.by_id = {r["case_id"]: i for i, r in enumerate(self.rows)}
        self.plan = []
        for l in open(plan_jsonl):
            p = json.loads(l)
            if p["case_id"] not in self.by_id:
                raise SystemExit(f"plan case {p['case_id']} not in the train rows")
            self.plan.append(p)
        self.asst = ASSIST_PREFIX[BACKBONES[self.backbone]["chat"]]
        nq = sum(p["mode"] == "qa" for p in self.plan)
        print(f"[plan] {len(self.plan)} samples: {len(self.plan) - nq} report-only, {nq} QA-only (no cue), "
              f"{sum(len(p.get('items', [])) for p in self.plan)} answers", flush=True)

    def __len__(self):
        return len(self.plan)

    def enc(self, s):
        return self.tk(s, add_special_tokens=False)["input_ids"]

    def __getitem__(self, i):
        p = self.plan[i]
        j = self.by_id[p["case_id"]]
        if p["mode"] != "qa":
            item = super().__getitem__(j)
            item["ans_id"] = [0] * len(item["input_ids"])
            item["is_qa"] = 0
            return item
        r = self.rows[j]
        prompt = replace_cue(r["prompt"], {})
        assert not any(ln.startswith(CUE_PREFIX) for ln in prompt.split("\n"))
        head, _ = split_task(prompt)
        qa = p["items"]
        nl_user = self.enc("\n<|im_start|>user\n")
        tail = self.enc("<|im_end|>\n" + self.asst)
        ids, lab, aid = [], [], []

        def add(seg, train, k=0):
            ids.extend(seg)
            lab.extend(seg if train else [-100] * len(seg))
            aid.extend([k if train else 0] * len(seg))

        add(self.enc(chatml_tr(head + "\n" + qa[0]["q"], self.layout, self.backbone)), False)
        add(self.enc(qa[0]["a"]) + self.end_ids, True, 1)
        for k, x in enumerate(qa[1:], start=2):
            u, a = nl_user + self.enc(x["q"]) + tail, self.enc(x["a"]) + self.end_ids
            if len(ids) + len(u) + len(a) > self.max_len:
                break
            add(u, False)
            add(a, True, k)
        assert sum(x == self.img_id for x in ids) == self.n_img
        item = {"case_id": r["case_id"], "prompt_ids": ids, "input_ids": ids, "labels": lab, "ans_id": aid, "is_qa": 1}
        if self.aux:
            item["aux_y"] = self.aux_tensor(r)
        item["tok"], item["mask"] = self.features(r)
        return item

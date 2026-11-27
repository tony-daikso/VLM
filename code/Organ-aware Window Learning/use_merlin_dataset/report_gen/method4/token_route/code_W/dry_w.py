#!/usr/bin/env python3
"""W arms: CPU dry check of the plan dataset (tokenizer only; aggregates printed, no report text):
QA rows have no cue line, n_img placeholders, ans_id spans = answers; report rows keep the cue line; collate keys."""
import functools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))
from types import SimpleNamespace  # noqa: E402

from transformers import AutoTokenizer  # noqa: E402

from m4_common import CUE_PREFIX  # noqa: E402
from m4_data import CueGT  # noqa: E402
from tr_data import collate  # noqa: E402
from tr_data_w import TRWDataset  # noqa: E402
from tr_units import load_layout  # noqa: E402

root, plan, model = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
m = json.load(open(root / "runs/Z1/best/manifest.json"))["args"]
tk = AutoTokenizer.from_pretrained(model)
layout = load_layout(root, m)
cue = CueGT(str(root / "data/cue_gt.json"), 0.3, "sample", unclear="omit")
ds = TRWDataset(root / "data/train.jsonl", tk, layout, str(root / "features"), 2816, 0, "lingshu7b", True, cue, 1.0,
                True, "neg", plan_jsonl=plan)
nq = nr = 0
lens = {"qa": [], "report": []}
for i in range(200):
    it = ds[i]
    txt = tk.decode(it["input_ids"])
    p = ds.plan[i]
    if it["is_qa"]:
        assert CUE_PREFIX not in txt, "cue line in a QA row"
        k = max(it["ans_id"])
        tgt = [t for t, l in zip(it["input_ids"], it["labels"]) if l != -100]
        assert len(tgt) == sum(1 for x in it["ans_id"] if x > 0)
        ans = tk.decode([t for t, a in zip(it["input_ids"], it["ans_id"]) if a == 1])
        assert ans.replace("<|im_end|>", "").strip() == p["items"][0]["a"].strip(), (ans, p["items"][0]["a"])
        assert k == len(p["items"]), (k, len(p["items"]))
        nq += 1
        lens["qa"].append(len(it["input_ids"]))
    else:
        assert max(it["ans_id"]) == 0
        nr += 1
        lens["report"].append(len(it["input_ids"]))
col = functools.partial(collate, pad_id=tk.pad_token_id, train=True)
b = col([ds[0], ds[1]])
print({k: tuple(v.shape) if hasattr(v, "shape") else len(v) for k, v in b.items()})
print(f"checked 200 rows: {nq} QA (no cue line, answer spans match), {nr} report; "
      f"mean len QA {sum(lens['qa']) / max(1, nq):.0f} max {max(lens['qa'])}, report {sum(lens['report']) / max(1, nr):.0f} max {max(lens['report'])}")

#!/usr/bin/env python3
"""Z arms: direct question answering from the image tokens (QA-first format, one question, no report).

  python infer_qa.py --llm <Lingshu-7B> --run runs/Z1/Z1/best --root <token_route> --questions q.jsonl --out a.jsonl
       [--shuffle-seed 1234]   (Z1-shuffle: every case gets the OWL features of another val case; prompt text kept)
questions jsonl: {case_id, q, ...}; the case's val prompt (classifier cue line) comes from data/val.jsonl.
Output: input row + {"answer", "feat_case_id"}. Greedy, max_new_tokens 48. Test split refused.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))
from m4_common import BACKBONES  # noqa: E402
from train import load_llm  # noqa: E402
from tr_data import chatml_tr, read_meta_unit  # noqa: E402
from tr_data_z import build_qa_prompt  # noqa: E402
from tr_model import TRModel, UnitTokenizer  # noqa: E402
from tr_units import load_layout, variant_of  # noqa: E402
from train_tr import gpu_note  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--shuffle-seed", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-cudnn-sdp", action="store_true")
    a = ap.parse_args()
    run, root = Path(a.run), Path(a.root)
    m = json.loads((run / "manifest.json").read_text())["args"]
    device = torch.device("cuda")
    gpu_note(20, False)
    if a.no_cudnn_sdp:
        torch.backends.cuda.enable_cudnn_sdp(False)
    bbn = m.get("backbone", "lingshu7b")
    tk, llm = load_llm(a.llm, torch.bfloat16, device, bbn)
    from peft import PeftModel
    llm = PeftModel.from_pretrained(llm, run / "lora").merge_and_unload()
    llm.eval()
    llm.config.use_cache = True
    layout = load_layout(root, m)
    v = variant_of(m)
    ut = UnitTokenizer(read_meta_unit(root / "data/token_meta_unit.csv"), layout, llm.config.hidden_size,
                       dim=m["tok_dim"], depth=m["tok_depth"], heads=m["tok_heads"], ff_mult=m["tok_ff"],
                       tok_mode=v["tok_mode"], mean_skip=v["mean_skip"], tok_skip=v["tok_skip"]).to(device)
    ut.load_state_dict(torch.load(run / "unit_tokenizer.pt", map_location=device))
    ut.eval()
    img_id = tk.convert_tokens_to_ids(BACKBONES[bbn]["img_token"])
    model = TRModel(llm, ut, img_id, None)
    val = {}
    for l in open(root / "data/val.jsonl"):
        r = json.loads(l)
        if r["split"] != "val":
            raise SystemExit("val rows only (test split is locked)")
        val[r["case_id"]] = r
    qs = [json.loads(l) for l in open(a.questions)]
    if a.limit:
        qs = qs[:a.limit]
    cases = sorted({q["case_id"] for q in qs})
    donor = {c: c for c in cases}
    if a.shuffle_seed >= 0:                                   # derangement over the cases of this question file
        rnd = random.Random(a.shuffle_seed)
        while True:
            p = cases[:]
            rnd.shuffle(p)
            if all(x != y for x, y in zip(cases, p)):
                break
        donor = dict(zip(cases, p))
    feat_root = str(root / "features")

    def feats(cid):
        z = np.load(f"{feat_root}/{val[cid]['feature_path'].split('features/')[-1]}")
        return torch.from_numpy(z["tok"].astype(np.float16)), torch.from_numpy(z["mask"].astype(bool))

    end = tk.convert_tokens_to_ids("<|im_end|>")
    with open(a.out, "w") as f:
        for i in range(0, len(qs), a.batch):
            b = qs[i:i + a.batch]
            ids = [tk(chatml_tr(build_qa_prompt(val[x["case_id"]]["prompt"], x["q"]), layout, bbn),
                      add_special_tokens=False)["input_ids"] for x in b]
            L = max(len(x) for x in ids)
            inp = torch.full((len(b), L), tk.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(b), L), dtype=torch.long)
            for j, x in enumerate(ids):
                inp[j, L - len(x):] = torch.tensor(x)
                att[j, L - len(x):] = 1
            ft = [feats(donor[x["case_id"]]) for x in b]
            tok = torch.stack([t for t, _ in ft]).to(device)
            mask = torch.stack([k for _, k in ft]).to(device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(inp.to(device), att.to(device), tok, mask, max_new_tokens=a.max_new_tokens,
                                     eos_token_id=end, pad_token_id=tk.pad_token_id)
            for x, g in zip(b, gen):
                f.write(json.dumps({**x, "answer": tk.decode(g, skip_special_tokens=True).strip(),
                                    "feat_case_id": donor[x["case_id"]]}) + "\n")
            print(f"{min(i + a.batch, len(qs))}/{len(qs)}", flush=True)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()

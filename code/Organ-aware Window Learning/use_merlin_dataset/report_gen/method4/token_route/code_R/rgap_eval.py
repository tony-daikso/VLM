#!/usr/bin/env python3
"""R diagnostic (2026-11-27): report-level image dependence on val600 reference reports (teacher forcing).

For every val600 case: prompt = own prompt with the cue line and the measurement line removed (= the R contrastive
format; no cue), target = own reference report. Two passes with own vs donor OWL tokens (donor = derangement of the
val600 cases, seed --seed, same for every run). Per target token gap = log p_own - log p_donor.
Token groups (own report): all, diff (D = own tokens outside difflib matching blocks vs the donor report token ids,
as in training), shared (not D), and held-out attribute words (regex spans -> tokens overlapping them; FRACTURE site
words only inside sentences that contain "fractur"; see KW). Writes per-case sums / counts per group (no text) to
--out json. Aggregates only. Test split refused.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))
from m4_common import BACKBONES  # noqa: E402
from train import load_llm  # noqa: E402
from tr_data import chatml_tr, read_meta_unit  # noqa: E402
from tr_data_r import diff_mask, strip_cue_meas  # noqa: E402
from tr_model import TRModel, UnitTokenizer  # noqa: E402
from tr_units import load_layout, variant_of  # noqa: E402

KW = {  # held-out attribute words (case-insensitive regex)
    "腹水出血性": [r"hemorrhag\w*", r"haemorrhag\w*", r"hemoperitoneum", r"hematocrit", r"blood products?",
               r"hyperdense (?:fluid|ascites)", r"high[- ]?(?:density|attenuation) (?:fluid|ascites)", r"simple fluid"],
    "闌尾炎穿孔": [r"perforat\w*", r"abscess\w*", r"phlegmon\w*", r"extraluminal"],
    "膽管擴張部位": [r"intrahepatic", r"extrahepatic", r"common bile duct", r"\bcbd\b", r"common (?:hepatic )?duct",
                r"hepatic ducts?"],
    "骨折部位－非椎體": [r"\bribs?\b", r"pelvi[sc]\w*", r"sacr(?:um|al)", r"femo?r\w*", r"acetabul\w*", r"pubic", r"rami\b",
                  r"ramus", r"ischi\w*", r"iliac (?:wing|bone|crest)", r"coccy\w*", r"sternum|sternal", r"scapul\w*"],
    "腸阻塞類型": [r"small[- ]bowel obstruct\w*", r"large[- ]bowel obstruct\w*", r"colonic obstruct\w*", r"\bsbo\b",
              r"\blbo\b", r"small[- ]bowel (?:dilat\w*|loops)", r"closed[- ]loop"],
}
GROUPS = ["all", "diff", "shared", "heldout_any", "heldout_any_diff"] + [f"kw:{k}" for k in KW] + [f"kwD:{k}" for k in KW]


def derange(cases, seed):
    rnd = random.Random(seed)
    while True:
        p = cases[:]
        rnd.shuffle(p)
        if all(x != y for x, y in zip(cases, p)):
            return dict(zip(cases, p))


def kw_spans(text):
    out = {k: [] for k in KW}
    low = text.lower()
    sents = [(m.start(), m.end()) for m in re.finditer(r"[^.\n]+", low)]
    for k, pats in KW.items():
        for p in pats:
            for m in re.finditer(p, low):
                if k == "骨折部位－非椎體":
                    s = next(((a, b) for a, b in sents if a <= m.start() < b), None)
                    if s is None or "fractur" not in low[s[0]:s[1]]:
                        continue
                out[k].append((m.start(), m.end()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--data", required=True, help="val600.jsonl")
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--batch", type=int, default=8, help="cases per forward (2 rows each)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-cudnn-sdp", action="store_true")
    a = ap.parse_args()
    run, root = Path(a.run), Path(a.root)
    m = json.loads((run / "manifest.json").read_text())["args"]
    device = torch.device("cuda")
    if a.no_cudnn_sdp:
        torch.backends.cuda.enable_cudnn_sdp(False)
    bbn = m.get("backbone", "lingshu7b")
    tk, llm = load_llm(a.llm, torch.bfloat16, device, bbn)
    from peft import PeftModel
    llm = PeftModel.from_pretrained(llm, run / "lora").merge_and_unload()
    llm.eval()
    llm.config.use_cache = False
    layout = load_layout(root, m)
    v = variant_of(m)
    ut = UnitTokenizer(read_meta_unit(root / "data/token_meta_unit.csv"), layout, llm.config.hidden_size,
                       dim=m["tok_dim"], depth=m["tok_depth"], heads=m["tok_heads"], ff_mult=m["tok_ff"],
                       tok_mode=v["tok_mode"], mean_skip=v["mean_skip"], tok_skip=v["tok_skip"]).to(device)
    ut.load_state_dict(torch.load(run / "unit_tokenizer.pt", map_location=device))
    ut.eval()
    model = TRModel(llm, ut, tk.convert_tokens_to_ids(BACKBONES[bbn]["img_token"]), None)
    rows = [json.loads(l) for l in open(a.data)]
    if any(r["split"] != "val" for r in rows):
        raise SystemExit("val rows only (test split is locked)")
    by = {r["case_id"]: r for r in rows}
    donor = derange(sorted(by), a.seed)
    end_ids = tk("<|im_end|>", add_special_tokens=False)["input_ids"]
    feat_root = str(root / "features")

    def feats(cid):
        z = np.load(f"{feat_root}/{by[cid]['feature_path'].split('features/')[-1]}")
        return torch.from_numpy(z["tok"].astype(np.float16)), torch.from_numpy(z["mask"].astype(bool))

    def prep(r):
        enc = tk(r["target"], add_special_tokens=False, return_offsets_mapping=True)
        own = enc["input_ids"]
        don = tk(by[donor[r["case_id"]]]["target"], add_special_tokens=False)["input_ids"]
        dm = diff_mask(own, don)
        sp = kw_spans(r["target"])
        kwm = {k: [int(any(a0 < e and s < b0 for s, e in sp[k])) for a0, b0 in enc["offset_mapping"]] for k in KW}
        p = tk(chatml_tr(strip_cue_meas(r["prompt"]), layout, bbn), add_special_tokens=False)["input_ids"]
        return p, own, dm, kwm

    res, t0 = {}, time.time()
    cases = sorted(by)
    for i in range(0, len(cases), a.batch):
        cb = cases[i:i + a.batch]
        items = [prep(by[c]) for c in cb]
        seqs = [p + own + end_ids for p, own, _, _ in items]
        L = max(len(s) for s in seqs)
        B = 2 * len(cb)
        ids = torch.full((B, L), tk.pad_token_id, dtype=torch.long)
        att = torch.zeros((B, L), dtype=torch.long)
        lab = torch.full((B, L), -100, dtype=torch.long)
        toks, msks = [], []
        for j, (c, s, (p, own, _, _)) in enumerate(zip(cb, seqs, items)):
            for k, fc in enumerate((c, donor[c])):
                r_ = 2 * j + k
                ids[r_, :len(s)] = torch.tensor(s)
                att[r_, :len(s)] = 1
                lab[r_, len(p):len(p) + len(own)] = torch.tensor(own)      # report tokens only (no <|im_end|>)
                t, mk = feats(fc)
                toks.append(t)
                msks.append(mk)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(ids.to(device), att.to(device), lab.to(device), torch.stack(toks).to(device),
                      torch.stack(msks).to(device))
        ce = o.ce.float().cpu()
        cnt = o.sel.sum(1).cpu().tolist()
        parts = torch.split(ce, cnt)
        for j, (c, (p, own, dm, kwm)) in enumerate(zip(cb, items)):
            g = (parts[2 * j + 1] - parts[2 * j]).tolist()             # lp_own - lp_donor
            assert len(g) == len(own)
            hk = [int(any(kwm[k][t] for k in KW)) for t in range(len(own))]
            masks = {"all": [1] * len(own), "diff": dm, "shared": [1 - x for x in dm], "heldout_any": hk,
                     "heldout_any_diff": [x * y for x, y in zip(hk, dm)]}
            for k in KW:
                masks[f"kw:{k}"] = kwm[k]
                masks[f"kwD:{k}"] = [x * y for x, y in zip(kwm[k], dm)]
            res[c] = {gname: [sum(gi for gi, mm in zip(g, mk) if mm), sum(mk)] for gname, mk in masks.items()}
        if (i // a.batch) % 10 == 0:
            print(f"  {min(i + a.batch, len(cases))}/{len(cases)} {time.time() - t0:.0f}s", flush=True)
    tot = {gname: [sum(res[c][gname][0] for c in res), sum(res[c][gname][1] for c in res),
                   sum(1 for c in res if res[c][gname][1])] for gname in GROUPS}
    summ = {gname: {"token_mean": (s / n if n else None), "n_tokens": n, "n_cases": nc} for gname, (s, n, nc) in tot.items()}
    Path(a.out).write_text(json.dumps({"run": str(run), "seed": a.seed, "n_cases": len(res), "kw": KW,
                                       "summary": summ, "per_case": res}, ensure_ascii=False))
    print(json.dumps(summ, ensure_ascii=False, indent=1), flush=True)
    print(f"ALLDONE_PY {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

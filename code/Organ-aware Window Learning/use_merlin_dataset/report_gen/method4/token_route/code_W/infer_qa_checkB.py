#!/usr/bin/env python3
"""Check B (2026-11-26): does Z1 read the image tokens or the prompt's cue / measurement lines?
Same model loading, prompt building, batching (32, left pad) and greedy decode (max_new_tokens 48) as infer_qa.py;
one model load for every (question file x mode).

modes (per question file):
  orig    : unchanged (= infer_qa.py; run with --repro-n to check that this script reproduces the main Z1 answers)
  shufall : image tokens AND the cue line AND the measurement line from the same donor case (same derangement as
            infer_qa.py --shuffle-seed, i.e. the donor of the existing *_shuffle.jsonl; checked with --check-shuffle)
  noimg   : original prompt; every OWL token mask set False -> each image position gets the learned raw-mode
            "missing" embedding (UnitTokenizer.missing), i.e. no image content at all; unit names / layout unchanged
  noimg_nocue : both (no image content, no cue line; measurements kept) = text-prior control
  shufimg_nocue : donor image tokens (same derangement), original prompt without the cue line (measurements kept)
  nocue   : original image tokens; the "Image classifier probabilities" line removed (m4_common.replace_cue(p, {}),
            = the no-score format; training drops each finding from that line with p 0.3); measurements kept

  python infer_qa_checkB.py --llm <Lingshu-7B> --run runs/Z1/best --root <token_route> \
     --job heldout=data_Z/heldout_val_questions.jsonl:infer/qa/Z1/heldout_val:infer/qa/Z1/heldout_val_shuffle.jsonl \
     --job trained=... --modes shufall,noimg,nocue --shuffle-seed 20261126 --repro-n 128
writes <prefix>_<mode>.jsonl (+ <prefix>_repro<N>.jsonl). Test split refused.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))
from m4_common import BACKBONES, CUE_PREFIX, MEAS_PREFIX, parse_cue, replace_cue  # noqa: E402
from train import load_llm  # noqa: E402
from tr_data import chatml_tr, read_meta_unit  # noqa: E402
from tr_data_z import build_qa_prompt  # noqa: E402
from tr_model import TRModel, UnitTokenizer  # noqa: E402
from tr_units import load_layout, variant_of  # noqa: E402
from train_tr import gpu_note  # noqa: E402


def derange(cases, seed):
    """identical to infer_qa.py"""
    rnd = random.Random(seed)
    while True:
        p = cases[:]
        rnd.shuffle(p)
        if all(x != y for x, y in zip(cases, p)):
            break
    return dict(zip(cases, p))


def swap_lines(orig, donor, stat):
    """orig prompt with its cue line and measurement line replaced by the donor's (inserted / deleted when only one
    of the two prompts has the line)."""
    lo, ld = orig.split("\n"), donor.split("\n")
    for pre, after in ((CUE_PREFIX, "<image>"), (MEAS_PREFIX, CUE_PREFIX)):
        io = next((i for i, x in enumerate(lo) if x.startswith(pre)), None)
        dl = next((x for x in ld if x.startswith(pre)), None)
        if io is not None and dl is not None:
            lo[io] = dl
            stat[pre[:12] + " replaced"] += 1
        elif io is not None:
            del lo[io]
            stat[pre[:12] + " deleted"] += 1
        elif dl is not None:
            j = next((i for i, x in enumerate(lo) if x.startswith(after)), None)
            j = lo.index("<image>") if j is None else j
            lo.insert(j + 1, dl)
            stat[pre[:12] + " inserted"] += 1
        else:
            stat[pre[:12] + " absent both"] += 1
    return "\n".join(lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--job", action="append", required=True, help="NAME=questions.jsonl:out_prefix[:shuffle.jsonl]")
    ap.add_argument("--modes", default="shufall,noimg,nocue")
    ap.add_argument("--shuffle-seed", type=int, default=20261126)
    ap.add_argument("--repro-n", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=48)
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
    print(f"[cfg] tok_mode {v['tok_mode']}", flush=True)
    img_id = tk.convert_tokens_to_ids(BACKBONES[bbn]["img_token"])
    model = TRModel(llm, ut, img_id, None)
    val = {}
    for l in open(root / "data/val.jsonl"):
        r = json.loads(l)
        if r["split"] != "val":
            raise SystemExit("val rows only (test split is locked)")
        val[r["case_id"]] = r
    feat_root = str(root / "features")

    def feats(cid):
        z = np.load(f"{feat_root}/{val[cid]['feature_path'].split('features/')[-1]}")
        return torch.from_numpy(z["tok"].astype(np.float16)), torch.from_numpy(z["mask"].astype(bool))

    end = tk.convert_tokens_to_ids("<|im_end|>")

    def run_mode(qs, donor, mode, out):
        import collections
        stat = collections.Counter()
        t0 = time.time()
        with open(out, "w") as f:
            for i in range(0, len(qs), a.batch):
                b = qs[i:i + a.batch]
                prompts = []
                for x in b:
                    p = val[x["case_id"]]["prompt"]
                    if mode == "shufall":
                        p = swap_lines(p, val[donor[x["case_id"]]]["prompt"], stat)
                    if mode in ("nocue", "noimg_nocue", "shufimg_nocue"):
                        had = parse_cue(p)[1] is not None
                        p = replace_cue(p, {})
                        assert not any(ln.startswith(CUE_PREFIX) for ln in p.split("\n"))
                        stat["cue line removed" if had else "no cue line"] += 1
                    prompts.append(p)
                ids = [tk(chatml_tr(build_qa_prompt(p, x["q"]), layout, bbn), add_special_tokens=False)["input_ids"]
                       for p, x in zip(prompts, b)]
                L = max(len(x) for x in ids)
                inp = torch.full((len(b), L), tk.pad_token_id, dtype=torch.long)
                att = torch.zeros((len(b), L), dtype=torch.long)
                for j, x in enumerate(ids):
                    inp[j, L - len(x):] = torch.tensor(x)
                    att[j, L - len(x):] = 1
                fid = [donor[x["case_id"]] if mode in ("shufall", "shufimg_nocue") else x["case_id"] for x in b]
                ft = [feats(c) for c in fid]
                tok = torch.stack([t for t, _ in ft]).to(device)
                mask = torch.stack([k for _, k in ft]).to(device)
                if mode in ("noimg", "noimg_nocue"):
                    tok = torch.zeros_like(tok)
                    mask = torch.zeros_like(mask)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    gen = model.generate(inp.to(device), att.to(device), tok, mask, max_new_tokens=a.max_new_tokens,
                                         eos_token_id=end, pad_token_id=tk.pad_token_id)
                for x, g, c in zip(b, gen, fid):
                    f.write(json.dumps({**x, "answer": tk.decode(g, skip_special_tokens=True).strip(),
                                        "feat_case_id": None if mode.startswith("noimg") else c,
                                        "prompt_case_id": donor[x["case_id"]] if mode == "shufall" else x["case_id"],
                                        "checkB_mode": mode}) + "\n")
                if (i // a.batch) % 10 == 0:
                    print(f"  {mode} {min(i + a.batch, len(qs))}/{len(qs)}", flush=True)
        print(f"[done] {mode} -> {out} ({time.time() - t0:.0f} s) {dict(stat)}", flush=True)

    modes = [x for x in a.modes.split(",") if x]
    for job in a.job:
        name, spec = job.split("=", 1)
        parts = spec.split(":")
        qpath, prefix = parts[0], parts[1]
        shuf = parts[2] if len(parts) > 2 else None
        qs = [json.loads(l) for l in open(qpath)]
        cases = sorted({q["case_id"] for q in qs})
        donor = derange(cases, a.shuffle_seed)
        if shuf:                                         # donor map must equal the one of the existing shuffle run
            old = [json.loads(l) for l in open(shuf)]
            bad = sum(1 for r in old if donor[r["case_id"]] != r["feat_case_id"])
            print(f"[{name}] donor check vs {shuf}: {len(old)} rows, {bad} mismatches", flush=True)
            if bad:
                raise SystemExit("donor map differs from the existing shuffle run")
        if a.repro_n:
            run_mode(qs[:a.repro_n], donor, "orig", f"{prefix}_repro{a.repro_n}.jsonl")
        for mode in modes:
            run_mode(qs, donor, mode, f"{prefix}_{mode}.jsonl")
    print("ALLDONE_PY", flush=True)


if __name__ == "__main__":
    main()

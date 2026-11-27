#!/usr/bin/env python3
"""Token route inference: saved run (unit_tokenizer.pt + lora/) -> {case_id, findings, raw} jsonl (input format of
report_gen/eval/evaluate.py). Val prompts keep the classifier cue line of the jsonl. Test split refused.

  python infer_tr.py --llm <Lingshu-7B> --run <runs>/X2/best --root <token_route> --out gen_val_X2.jsonl
  [--limit N] [--aux-out aux_val_X2.npz  (X2 / X3: aux-head logits per case, layers x units x 14)] [--no-cudnn-sdp]
  [--repetition-penalty 1.05] [--no-repeat-ngram-size 8] [--max-new-tokens 600]   (defaults = greedy, unchanged)
  [--decode-grid "rp105:1.05:0,ng8:1:8"  --out gen_{name}.jsonl]   (several decode configs, one model load; aux off)
  [--decode-json <token_route>/DECODE.json]   (chosen config 11-24 = {"no_repeat_ngram_size": 8}; overrides the flags)
  [--repair-tags auto|on|off]   (auto = on for any non-greedy config: tag_repair.py fixes n-gram-mangled finding tags)
Decode configs 11-24: HF generate kwargs repetition_penalty / no_repeat_ngram_size, still greedy (no sampling). With
inputs_embeds the processors see only the generated tokens (prompt not penalised). Chosen config: ../DECODE.json.
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))
from m4_common import BACKBONES, parse_output  # noqa: E402
from train import load_llm  # noqa: E402
from tr_data import TRDataset, collate, read_meta_unit  # noqa: E402
from tr_model import AuxHeads, TRModel, UnitTokenizer  # noqa: E402
from train_tr import gpu_note  # noqa: E402
from tag_repair import repair_row  # noqa: E402


def decode_pass(a, ds, dl, model, aux, tk, end, dec, out, run, device, repair):
    """one pass over the data with one decode config; dec = {} keeps the original TRModel.generate (greedy) path"""
    n, aux_ids, aux_lg = 0, [], []
    with open(out, "w") as f:
        for b in dl:
            ids, att = b["input_ids"].to(device), b["attention_mask"].to(device)
            tok, mask = b["tok"].to(device), b["mask"].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if not dec:
                    gen = model.generate(ids, att, tok, mask, max_new_tokens=a.max_new_tokens, eos_token_id=end,
                                         pad_token_id=tk.pad_token_id)
                else:   # same call as TRModel.generate + the extra HF kwargs (tr_model.py left untouched)
                    emb, _ = model.embed(ids, tok, mask)
                    gen = model.llm.generate(inputs_embeds=emb, attention_mask=att, max_new_tokens=a.max_new_tokens,
                                             do_sample=False, num_beams=1, eos_token_id=end,
                                             pad_token_id=tk.pad_token_id, **dec)
                if aux is not None:
                    lg = model.aux_logits(ids, att, tok, mask)
                    aux_lg.append(torch.stack([lg[l] for l in aux.layers], 1).float().cpu().numpy())
                    aux_ids += b["case_id"]
            for cid, g in zip(b["case_id"], gen):
                text = tk.decode(g, skip_special_tokens=True).strip()
                row = {"case_id": cid, "findings": parse_output(text), "raw": text, "system": str(run),
                       "n_new_tokens": int((g != tk.pad_token_id).sum())}
                if dec:
                    row["decode"] = dec
                if repair:
                    row = repair_row(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
            print(f"{n}/{len(ds)}", flush=True)
    print("wrote", out, flush=True)
    return aux_ids, aux_lg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--data", default="", help="jsonl (default <root>/data/val.jsonl)")
    ap.add_argument("--feat-root", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--aux-out", default="")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=600)
    ap.add_argument("--repetition-penalty", type=float, default=1.0, help="HF repetition_penalty (1.0 = off)")
    ap.add_argument("--no-repeat-ngram-size", type=int, default=0, help="HF no_repeat_ngram_size (0 = off)")
    ap.add_argument("--decode-json", default="", help="json with HF kwargs repetition_penalty / no_repeat_ngram_size "
                    "(e.g. <token_route>/DECODE.json); overrides --repetition-penalty / --no-repeat-ngram-size")
    ap.add_argument("--repair-tags", choices=["auto", "on", "off"], default="auto",
                    help="auto: repair mangled finding tags only for non-greedy configs (greedy output untouched)")
    ap.add_argument("--decode-grid", default="",
                    help="comma list name:repetition_penalty:no_repeat_ngram_size; --out must contain {name}; "
                         "overrides the two flags above; --aux-out ignored")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-free-gb", type=float, default=20)
    ap.add_argument("--force-gpu", action="store_true")
    ap.add_argument("--no-cudnn-sdp", action="store_true",
                    help="disable the cuDNN SDPA backend (flash / mem-efficient, same math): cuDNN re-plans for every "
                         "new sequence length, i.e. every decode step (train_tr.py fix 11-24)")
    a = ap.parse_args()
    if a.decode_json:
        dj = json.loads(Path(a.decode_json).read_text())
        a.repetition_penalty = float(dj.get("repetition_penalty", 1.0))
        a.no_repeat_ngram_size = int(dj.get("no_repeat_ngram_size", 0))
    if a.decode_grid:
        grid = [(n, float(rp), int(ng)) for n, rp, ng in (x.split(":") for x in a.decode_grid.split(","))]
        assert "{name}" in a.out, "--decode-grid needs {name} in --out"
        a.aux_out = ""
    else:
        grid = [("", a.repetition_penalty, a.no_repeat_ngram_size)]
    run, root = Path(a.run), Path(a.root)
    m = json.loads((run / "manifest.json").read_text())["args"]
    device = torch.device(a.device)
    if device.type == "cuda":
        gpu_note(a.min_free_gb, a.force_gpu)
        if a.no_cudnn_sdp:
            torch.backends.cuda.enable_cudnn_sdp(False)
            print("[sdpa] cuDNN SDPA backend disabled", flush=True)
    bbn = m.get("backbone", "lingshu7b")
    tk, llm = load_llm(a.llm, torch.bfloat16, device, bbn)
    if (run / "lora").exists():
        from peft import PeftModel
        llm = PeftModel.from_pretrained(llm, run / "lora").merge_and_unload()
    llm.eval()
    llm.config.use_cache = True
    layout = json.loads((root / "data/unit_layout.json").read_text())
    ut = UnitTokenizer(read_meta_unit(root / "data/token_meta_unit.csv"), layout, llm.config.hidden_size,
                       dim=m["tok_dim"], depth=m["tok_depth"], heads=m["tok_heads"], ff_mult=m["tok_ff"]).to(device)
    ut.load_state_dict(torch.load(run / "unit_tokenizer.pt", map_location=device))
    ut.eval()
    aux = None
    if a.aux_out and (run / "aux_heads.pt").exists():
        aux = AuxHeads(llm.config.hidden_size, m["aux_layers"]).to(device)
        aux.load_state_dict(torch.load(run / "aux_heads.pt", map_location=device))
        aux.eval()
    model = TRModel(llm, ut, tk.convert_tokens_to_ids(BACKBONES[bbn]["img_token"]), aux)
    tk.padding_side = "left"
    ds = TRDataset(a.data or root / "data/val.jsonl", tk, layout, a.feat_root or str(root / "features"),
                   limit=a.limit, backbone=bbn, train=False, with_labels=False)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.num_workers, pin_memory=False,
                    collate_fn=functools.partial(collate, pad_id=tk.pad_token_id, train=False))
    end = tk.convert_tokens_to_ids("<|im_end|>")
    for name, rp, ng in grid:
        out = a.out.replace("{name}", name)
        dec = {} if (rp == 1.0 and ng == 0) else {"repetition_penalty": rp, "no_repeat_ngram_size": ng}
        repair = a.repair_tags == "on" or (a.repair_tags == "auto" and bool(dec))
        print(f"[decode] {name or 'single'} {dec or 'greedy'} repair_tags {repair} -> {out}", flush=True)
        aux_ids, aux_lg = decode_pass(a, ds, dl, model, aux, tk, end, dec, out, run, device, repair)
    if aux is not None:
        np.savez(a.aux_out, case_id=np.array(aux_ids), logits=np.concatenate(aux_lg), layers=np.array(aux.layers),
                 units=np.array([u["key"] for u in layout["units"]]))


if __name__ == "__main__":
    main()

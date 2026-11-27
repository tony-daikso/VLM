#!/usr/bin/env python3
"""Token route inference: saved run (unit_tokenizer.pt + lora/) -> {case_id, findings, raw} jsonl (input format of
report_gen/eval/evaluate.py). Val prompts keep the classifier cue line of the jsonl. Test split refused.

  python infer_tr.py --llm <Lingshu-7B> --run <runs>/X2/best --root <token_route> --out gen_val_X2.jsonl
  [--limit N] [--aux-out aux_val_X2.npz  (X2 / X3: aux-head logits per case, layers x units x 14)] [--no-cudnn-sdp]
  [--decode-json DECODE.json  (generate kwargs; default greedy)]
Y1 (manifest --target-prefix unitlist): raw = full generated text; the "Abnormal units:" line is stripped before
parse_output (findings = the "Report:" part only) and written to unit_list (+ unit_list_pairs [[unit, disease]]).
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
from tr_data import TRDataset, collate, parse_unitlist, read_meta_unit, split_unitlist  # noqa: E402
from tr_model import AuxHeads, TRModel, UnitTokenizer  # noqa: E402
from train_tr import gpu_note  # noqa: E402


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
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--decode-json", default="", help="json with generate kwargs (key 'generate_kwargs' or top level)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-free-gb", type=float, default=20)
    ap.add_argument("--force-gpu", action="store_true")
    ap.add_argument("--no-cudnn-sdp", action="store_true",
                    help="disable the cuDNN SDPA backend (flash / mem-efficient, same math): cuDNN re-plans for every "
                         "new sequence length, i.e. every decode step (train_tr.py fix 11-24)")
    a = ap.parse_args()
    run, root = Path(a.run), Path(a.root)
    m = json.loads((run / "manifest.json").read_text())["args"]
    unitlist = m.get("target_prefix", "none") == "unitlist"
    gkw = {}
    if a.decode_json:
        d = json.loads(Path(a.decode_json).read_text())
        d = d.get("generate_kwargs", d)
        allowed = {"repetition_penalty", "no_repeat_ngram_size", "do_sample", "num_beams", "temperature", "top_p",
                   "top_k", "length_penalty", "encoder_repetition_penalty", "early_stopping"}
        gkw = {k: v for k, v in d.items() if k in allowed}
        if "max_new_tokens" in d:
            a.max_new_tokens = max(a.max_new_tokens, int(d["max_new_tokens"]))
        print("[decode]", json.dumps(gkw), "max_new_tokens", a.max_new_tokens, "ignored keys",
              sorted(set(d) - allowed - {"max_new_tokens"}), flush=True)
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
    n, aux_ids, aux_lg = 0, [], []
    with open(a.out, "w") as f:
        for b in dl:
            ids, att = b["input_ids"].to(device), b["attention_mask"].to(device)
            tok, mask = b["tok"].to(device), b["mask"].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                gen = model.generate(ids, att, tok, mask, max_new_tokens=a.max_new_tokens, eos_token_id=end,
                                     pad_token_id=tk.pad_token_id, **gkw)
                if aux is not None:
                    lg = model.aux_logits(ids, att, tok, mask)
                    aux_lg.append(torch.stack([lg[l] for l in aux.layers], 1).float().cpu().numpy())
                    aux_ids += b["case_id"]
            for cid, g in zip(b["case_id"], gen):
                text = tk.decode(g, skip_special_tokens=True).strip()
                row = {"case_id": cid, "findings": parse_output(text), "raw": text, "system": str(run),
                       "n_new_tokens": int((g != tk.pad_token_id).sum())}
                if unitlist:
                    ul, rep = split_unitlist(text)
                    pairs, bad = parse_unitlist(ul, layout) if ul else (set(), 0)
                    row.update(findings=parse_output(rep), report=rep, unit_list=ul,
                               unit_list_pairs=sorted([int(u), int(d)] for u, d in pairs), unit_list_unparsed=bad,
                               decode=gkw or "greedy")
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
            print(f"{n}/{len(ds)}", flush=True)
    if aux is not None:
        np.savez(a.aux_out, case_id=np.array(aux_ids), logits=np.concatenate(aux_lg), layers=np.array(aux.layers),
                 units=np.array([u["key"] for u in layout["units"]]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Two-step generation, step 2 (arms T1 / T2 / oracle check): Y1 model, the "Abnormal units:" line FORCED as a prefix.

The prompt ids of code_Y1 (chatml_tr ... "<|im_start|>assistant\\n") are extended with the tokens of
    "<list line>\\nReport:\\n"
exactly as the Y1 training target starts (target = unit_list_line + "\\n" + REPORT_HEAD + "\\n" + report, tokenized on
its own after the prompt); --check-tok asserts on the first rows that these ids are a prefix of the tokenized full
target. Y1 then writes the report only. Several decode configs share one model load (--decode-grid like code_Y2).
Rows: {case_id, findings (parse_output of the generated report), raw (= generated report; tag_repair works on it),
       report, unit_list (forced line), prefix_source, n_new_tokens, decode, system}. Test split refused (TRDataset).

  python infer_prefix.py --code <token_route>/code_Y1 --llm <Lingshu-7B> --run runs/Y1/best --root <token_route>
     --data data/val600.jsonl --prefix prefix_T1_val600.jsonl --decode-grid "greedy:1:0,dec:1.0:8"
     --out infer/val600/T1/gen_val600_{name}.jsonl [--batch 32] [--max-new-tokens 800] [--limit N] [--no-cudnn-sdp]
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True, help="code_Y1 folder (tr_data / tr_model / m4lib of the Y1 run)")
ap.add_argument("--llm", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--root", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--prefix", required=True, help="jsonl {case_id, unit_list}")
ap.add_argument("--out", required=True, help="must contain {name}")
ap.add_argument("--decode-grid", default="greedy:1:0", help="name:repetition_penalty:no_repeat_ngram_size,...")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--num-workers", type=int, default=4)
ap.add_argument("--max-new-tokens", type=int, default=800)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--check-tok", type=int, default=200, help="rows whose prefix tokenization is checked")
ap.add_argument("--min-free-gb", type=float, default=20)
ap.add_argument("--no-cudnn-sdp", action="store_true")
a = ap.parse_args()
CODE = Path(a.code).resolve()
sys.path[:0] = [str(CODE), str(CODE / "m4lib"), str(CODE.parent)]   # same order as code_Y1/infer_tr.py

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from m4_common import BACKBONES, parse_output  # noqa: E402
from train import load_llm  # noqa: E402
from tr_data import REPORT_HEAD, TRDataset, collate, read_meta_unit, split_unitlist  # noqa: E402
from tr_model import TRModel, UnitTokenizer  # noqa: E402
from train_tr import gpu_note  # noqa: E402


class PrefixDS(TRDataset):
    def __init__(self, *args, prefix=None, **kw):
        super().__init__(*args, **kw)
        self.prefix = prefix

    def prefix_text(self, cid):
        return self.prefix[cid] + "\n" + REPORT_HEAD + "\n"

    def __getitem__(self, i):
        item = super().__getitem__(i)
        item["prompt_ids"] = item["prompt_ids"] + self.tk(self.prefix_text(item["case_id"]),
                                                          add_special_tokens=False)["input_ids"]
        return item


def main():
    grid = [(n, float(rp), int(ng)) for n, rp, ng in (x.split(":") for x in a.decode_grid.split(","))]
    assert "{name}" in a.out
    run, root = Path(a.run), Path(a.root)
    m = json.loads((run / "manifest.json").read_text())["args"]
    assert m.get("target_prefix") == "unitlist", "not a Y1 (unit-list) run"
    pre = {}
    for l in open(a.prefix):
        r = json.loads(l)
        assert r["unit_list"].startswith("Abnormal units:"), r
        pre[r["case_id"]] = r["unit_list"]
    psrc = Path(a.prefix).name
    device = torch.device("cuda")
    gpu_note(a.min_free_gb, False)
    if a.no_cudnn_sdp:
        torch.backends.cuda.enable_cudnn_sdp(False)
        print("[sdpa] cuDNN SDPA backend disabled", flush=True)
    bbn = m.get("backbone", "lingshu7b")
    tk, llm = load_llm(a.llm, torch.bfloat16, device, bbn)
    from peft import PeftModel
    llm = PeftModel.from_pretrained(llm, run / "lora").merge_and_unload()
    llm.eval()
    llm.config.use_cache = True
    layout = json.loads((root / "data/unit_layout.json").read_text())
    ut = UnitTokenizer(read_meta_unit(root / "data/token_meta_unit.csv"), layout, llm.config.hidden_size,
                       dim=m["tok_dim"], depth=m["tok_depth"], heads=m["tok_heads"], ff_mult=m["tok_ff"]).to(device)
    ut.load_state_dict(torch.load(run / "unit_tokenizer.pt", map_location=device))
    ut.eval()
    model = TRModel(llm, ut, tk.convert_tokens_to_ids(BACKBONES[bbn]["img_token"]), None)
    tk.padding_side = "left"
    ds = PrefixDS(a.data, tk, layout, str(root / "features"), limit=a.limit, backbone=bbn, train=False,
                  with_labels=False, prefix=pre)
    missing = [r["case_id"] for r in ds.rows if r["case_id"] not in pre]
    assert not missing, f"{len(missing)} rows without prefix, e.g. {missing[:3]}"
    # tokenization check: forced prefix ids == first ids of the training-style target (list + Report: + report)
    nchk = bad = 0
    for r in ds.rows[:a.check_tok]:
        p = tk(ds.prefix_text(r["case_id"]), add_special_tokens=False)["input_ids"]
        full = tk(ds.prefix_text(r["case_id"]) + r.get("target", ""), add_special_tokens=False)["input_ids"]
        nchk += 1
        bad += full[:len(p)] != p
    print(f"[tokcheck] {nchk - bad}/{nchk} prefixes are token prefixes of the full target", flush=True)
    assert bad == 0
    plen = [len(ds[i]["prompt_ids"]) for i in range(min(len(ds), 64))]
    print(f"[len] prompt+prefix tokens (first {len(plen)} rows): max {max(plen)} (Y1 train max_len {m['max_len']})",
          flush=True)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.num_workers, pin_memory=False,
                    collate_fn=functools.partial(collate, pad_id=tk.pad_token_id, train=False))
    end = tk.convert_tokens_to_ids("<|im_end|>")
    for name, rp, ng in grid:
        dec = {} if (rp == 1.0 and ng == 0) else {"repetition_penalty": rp, "no_repeat_ngram_size": ng}
        out = a.out.replace("{name}", name)
        print(f"[decode] {name} {dec or 'greedy'} max_new_tokens {a.max_new_tokens} -> {out}", flush=True)
        n = 0
        with open(out, "w") as f:
            for b in dl:
                ids, att = b["input_ids"].to(device), b["attention_mask"].to(device)
                tok, mask = b["tok"].to(device), b["mask"].to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    gen = model.generate(ids, att, tok, mask, max_new_tokens=a.max_new_tokens, eos_token_id=end,
                                         pad_token_id=tk.pad_token_id, **dec)
                for cid, g in zip(b["case_id"], gen):
                    text = tk.decode(g, skip_special_tokens=True).strip()
                    _, rep = split_unitlist(text)          # = text unless Y1 wrote another list / Report: line
                    row = {"case_id": cid, "findings": parse_output(rep), "raw": rep, "report": rep,
                           "unit_list": pre[cid], "prefix_source": psrc, "generated": text,
                           "n_new_tokens": int((g != tk.pad_token_id).sum()), "decode": dec or "greedy",
                           "system": str(run)}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1
                print(f"{n}/{len(ds)}", flush=True)
        print("wrote", out, flush=True)


if __name__ == "__main__":
    main()

"""Probe hook for token_route_eval/probe/extract_units.py (--builder builders/token_route.py --code <token_route code>).

build(run_dir, llm_path, prompts_jsonl, device, opts) -> dict(tk, llm (merged HF causal LM), model (.embed(ids, tok,
mask) -> inputs_embeds), img_id, dataset (prompt-only rows, left padding), collate, unit_names (one per image-token
position, in order: the unit key repeated q times, e.g. "kidney_right" x3, "vert_T8" x2), unit_spans
({unit key: [first, last+1] image-token index}), layout).
opts: root=<token_route data root> (default: the run manifest's --root), feat_root=<features dir> (default <root>/features),
      no_cudnn_sdp=1 (disable the cuDNN SDPA backend: it re-plans for every new padded length; train_tr.py fix 11-24).
Prompt rows must come from <root>/data/{train,val}.jsonl (relative feature_path). Test rows refused.
"""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))


class _EmbedOnly(torch.nn.Module):
    """extract_units.py calls model.embed(ids, tok, mask) and expects only the inputs_embeds."""

    def __init__(self, trm):
        super().__init__()
        self.trm = trm

    def embed(self, input_ids, tok, mask):
        return self.trm.embed(input_ids, tok, mask)[0]


def build(run_dir, llm_path, prompts_jsonl, device, opts):
    from m4_common import BACKBONES
    from peft import PeftModel
    from tr_data import TRDataset, collate, read_meta_unit
    from tr_model import TRModel, UnitTokenizer
    from train import load_llm

    if str(opts.get("no_cudnn_sdp", "0")) == "1":
        torch.backends.cuda.enable_cudnn_sdp(False)
        print("[sdpa] cuDNN SDPA backend disabled", flush=True)
    run = Path(run_dir)
    m = json.loads((run / "manifest.json").read_text())["args"]
    root = Path(opts.get("root") or m["root"])
    bbn = m.get("backbone", "lingshu7b")
    tk, llm = load_llm(llm_path, torch.bfloat16, device, bbn)
    if (run / "lora").exists():
        llm = PeftModel.from_pretrained(llm, run / "lora").merge_and_unload()
    llm.eval()
    from tr_units import load_layout, variant_of
    layout = load_layout(root, m)                                         # arm Y2: tokenizer variant of the run
    v = variant_of(m)
    ut = UnitTokenizer(read_meta_unit(root / "data/token_meta_unit.csv"), layout, llm.config.hidden_size,
                       dim=m["tok_dim"], depth=m["tok_depth"], heads=m["tok_heads"], ff_mult=m["tok_ff"],
                       tok_mode=v["tok_mode"], mean_skip=v["mean_skip"], tok_skip=v["tok_skip"]).to(device)
    ut.load_state_dict(torch.load(run / "unit_tokenizer.pt", map_location=device))
    ut.eval()
    img_id = tk.convert_tokens_to_ids(BACKBONES[bbn]["img_token"])
    tk.padding_side = "left"
    ds = TRDataset(prompts_jsonl, tk, layout, opts.get("feat_root") or str(root / "features"), backbone=bbn,
                   train=False, with_labels=False)
    assert all(r["split"] in ("train", "val") for r in ds.rows)
    names, spans, i = [], {}, 0
    for u in layout["units"]:
        names += [u["key"]] * u["q"]
        spans[u["key"]] = [i, i + u["q"]]
        i += u["q"]
    return dict(tk=tk, llm=llm, model=_EmbedOnly(TRModel(llm, ut, img_id)), img_id=img_id, dataset=ds,
                collate=functools.partial(collate, pad_id=tk.pad_token_id, train=False), unit_names=names,
                unit_spans=spans, layout=layout)

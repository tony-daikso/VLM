#!/usr/bin/env python3
"""Dry-run check: the aux loss alone (X2 heads at layers 14 / 27, captured by forward hooks under gradient
checkpointing) must send gradient into the LoRA weights (only blocks <= 27) and the unit tokenizer; the LM loss with
--pos-line-weight 3 must differ from the plain loss exactly as sum(w*ce)/n. Prints numbers only.
  python grad_check.py --llm <Lingshu-7B> --root <dry root> --init <S1/final>
"""
import argparse
import functools
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))
import train_tr  # noqa: E402
from tr_data import TRDataset, collate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--init", required=True)
    a0 = ap.parse_args()
    a = argparse.Namespace(stage=2, llm=a0.llm, root=a0.root, init=a0.init, dtype="bf16", backbone="lingshu7b",
                           tok_dim=1024, tok_depth=1, tok_heads=8, tok_ff=2, aux_weight=0.5, aux_layers=[14, 27],
                           lora_r=16, lora_alpha=32, lora_dropout=0.0, grad_ckpt=True)
    dev = torch.device("cuda")
    tk, layout, model = train_tr.build(a, dev)
    model.train()
    ds = TRDataset(Path(a0.root) / "data/train.jsonl", tk, layout, str(Path(a0.root) / "features"), limit=8,
                   train=True, cue_gt=None, pos_line_weight=3.0, aux=True)
    b = collate([ds[1], ds[2]], tk.pad_token_id, True)
    args = [b[k].to(dev) for k in ("input_ids", "attention_mask", "labels", "tok", "mask")]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = model(*args, loss_w=b["loss_w"].to(dev), aux_y=b["aux_y"].to(dev), aux_weight=0.5)
    print(f"lm weighted {o.lm_loss.item():.4f} plain {o.lm_loss_plain.item():.4f} aux {o.aux_loss.item():.4f} "
          f"n_target {o.n_target} w3 tokens {int((b['loss_w'] == 3).sum())}")
    o.aux_loss.backward()
    lora = {}
    for n, p_ in model.llm.named_parameters():
        if p_.requires_grad and p_.grad is not None and "lora_" in n:
            blk = int(n.split("layers.")[1].split(".")[0])
            lora[blk] = lora.get(blk, 0.0) + p_.grad.float().norm().item() ** 2
    tokg = sum(p_.grad.float().norm().item() ** 2 for p_ in model.unit_tok.parameters() if p_.grad is not None) ** .5
    print("aux-only grad: unit tokenizer norm %.3e" % tokg)
    print("aux-only grad: LoRA norm per block (0-based) " +
          " ".join(f"{k}:{v ** .5:.1e}" for k, v in sorted(lora.items())))


if __name__ == "__main__":
    main()

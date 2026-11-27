"""arm Y2 CPU smoke test: tokenizer variants (shapes, n_img, prompt placeholders, grads, mean skip on missing units)."""
import json, sys, time
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))
from tr_data import read_meta_unit, TRDataset
from tr_model import UnitTokenizer
from tr_units import load_layout
from transformers import AutoTokenizer
root = Path(sys.argv[1])
meta = read_meta_unit(root / "data/token_meta_unit.csv")
tk = AutoTokenizer.from_pretrained(str(root / "tokenizer_lingshu"))
for name, v in [("pool", {}), ("q6", {"q_cap": 6}), ("raw", {"tok_mode": "raw"}), ("res", {"mean_skip": True}),
                ("q6res", {"q_cap": 6, "mean_skip": True}), ("tokskip", {"tok_skip": True})]:
    lay = load_layout(root, v)
    ut = UnitTokenizer(meta, lay, 64, dim=32, heads=4, tok_mode=v.get("tok_mode", "pool"), mean_skip=v.get("mean_skip", False), tok_skip=v.get("tok_skip", False))
    ds = TRDataset(root / "data/val.jsonl", tk, lay, str(root / "features"), max_len=4096, limit=3, train=False, with_labels=True)
    it = [ds[i] for i in range(2)]
    tok = torch.stack([b["tok"] for b in it]); mask = torch.stack([b["mask"] for b in it])
    mask[1, lay["units"][5]["start"]:lay["units"][5]["end"]] = False   # a missing unit
    y = ut(tok, mask)
    y.sum().backward()
    ng = sum(p.grad is not None and p.grad.abs().sum() > 0 for p in ut.parameters())
    print(name, "n_img", lay["n_img"], "out", tuple(y.shape), "finite", bool(torch.isfinite(y).all()),
          "len", [len(b["input_ids"]) for b in it], "params", sum(p.numel() for p in ut.parameters()), "with grad", ng,
          "of", len(list(ut.parameters())))

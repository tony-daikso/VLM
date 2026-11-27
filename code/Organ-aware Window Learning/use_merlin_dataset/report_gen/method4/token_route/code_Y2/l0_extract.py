#!/usr/bin/env python3
"""Arm Y2 phase A: L0 (= hidden_states[0] at the image-token positions = the unit-tokenizer output that is scattered
into the LLM input) for the kidney / vertebra units of the probe subset, WITHOUT the LLM (the image positions of
inputs_embeds are exactly UnitTokenizer(tok, mask); the prompt does not touch them).

Output per run name (same format as token_route_eval/code/probe/extract_units.py, so probe.py reads it unchanged):
  <out>/<name>/kid.npy [N, 2, R, H] (right, left), vert.npy [N, 10, R, H] (T8..L5), ids.npy, present.npy, info.json
  readouts R: 0 = "last" (last image token of the unit = what extract_units.py takes for the X-arm curves; its
               name -> index map keeps the last occurrence), 1 = "mean" (mean of all the unit's image tokens)
--raw also writes the raw OWL tokens of the same units (448-d, no model): <out>/raw_mean (R = 1, unit mean) and
<out>/raw_cat (R = 1, the unit's tokens concatenated: kidney 45 x 448, vertebra 12 x 448).
Train / val cases of the probe subset only; test refused.

  python l0_extract.py --root <token_route> --cases <probe>/cases.npz --out <dir> --run S1=<runs>/S1/final \
      --run q6=<runs>/Y2A/S1_q6/final ... [--raw]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))
from tr_data import read_meta_unit  # noqa: E402
from tr_model import UnitTokenizer  # noqa: E402
from tr_units import load_layout, variant_of  # noqa: E402

KID = ["kidney_right", "kidney_left"]
VERT = [f"vert_{v}" for v in ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]]


class Feats(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        z = np.load(self.paths[i])
        return torch.from_numpy(z["tok"].astype(np.float16)), torch.from_numpy(z["mask"].astype(bool))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--prompts", default="", help="default <root>/data/prompts_trval.jsonl (case_id -> feature_path)")
    ap.add_argument("--run", action="append", default=[], help="name=run_dir (manifest.json + unit_tokenizer.pt)")
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=3584)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    t0 = time.time()
    root, out, dev = Path(a.root), Path(a.out), torch.device(a.device)
    c = np.load(a.cases, allow_pickle=True)
    want = set(c["ids"][c["subset"]])
    fp = {}
    for line in open(a.prompts or root / "data/prompts_trval.jsonl"):
        r = json.loads(line)
        if r["case_id"] in want:
            assert r["split"] in ("train", "val"), "test row"
            fp[r["case_id"]] = str(root / "features" / r["feature_path"].split("features/")[-1])
    ids = sorted(fp)
    print(f"[cases] subset {len(want)}, with features {len(ids)}", flush=True)
    meta = read_meta_unit(root / "data/token_meta_unit.csv")
    base = json.loads((root / "data/unit_layout.json").read_text())
    ukey = [u["key"] for u in base["units"]]
    sel = [ukey.index(k) for k in KID + VERT]

    models = {}
    for spec in a.run:
        name, d = spec.split("=", 1)
        m = json.loads((Path(d) / "manifest.json").read_text())["args"]
        lay = load_layout(root, m)
        v = variant_of(m)
        ut = UnitTokenizer(meta, lay, a.hidden, dim=m["tok_dim"], depth=m["tok_depth"], heads=m["tok_heads"],
                           ff_mult=m["tok_ff"], tok_mode=v["tok_mode"], mean_skip=v["mean_skip"], tok_skip=v["tok_skip"]).to(dev)
        ut.load_state_dict(torch.load(Path(d) / "unit_tokenizer.pt", map_location=dev))
        ut.eval()
        starts = np.cumsum([0] + [u["q"] for u in lay["units"]])
        spans = [(int(starts[i]), int(starts[i + 1])) for i in sel]
        o = out / name
        o.mkdir(parents=True, exist_ok=True)
        K = np.lib.format.open_memmap(o / "kid.npy", "w+", np.float16, (len(ids), 2, 2, a.hidden))
        V = np.lib.format.open_memmap(o / "vert.npy", "w+", np.float16, (len(ids), 10, 2, a.hidden))
        models[name] = (ut, spans, K, V, o, {"run": d, "variant": v, "n_img": lay["n_img"],
                                             "tokens_per_unit": {k: e - s for k, (s, e) in zip(KID + VERT, spans)}})
        print(f"[run] {name}: {d} variant {v} n_img {lay['n_img']}", flush=True)
    raw = {}
    if a.raw:
        us = [base["units"][i] for i in sel]
        for nm, dk, dv in (("raw_mean", 448, 448), ("raw_cat", us[0]["n_tok"] * 448, us[2]["n_tok"] * 448)):
            o = out / nm
            o.mkdir(parents=True, exist_ok=True)
            raw[nm] = (np.lib.format.open_memmap(o / "kid.npy", "w+", np.float16, (len(ids), 2, 1, dk)),
                       np.lib.format.open_memmap(o / "vert.npy", "w+", np.float16, (len(ids), 10, 1, dv)), o)
        assert all(us[0]["n_tok"] == u["n_tok"] for u in us[:2]) and all(us[2]["n_tok"] == u["n_tok"] for u in us[2:])

    dl = DataLoader(Feats([fp[i] for i in ids]), batch_size=a.batch, shuffle=False, num_workers=a.num_workers,
                    pin_memory=False)
    i0 = 0
    with torch.no_grad():
        for tok, mask in dl:
            n = tok.shape[0]
            tg, mg = tok.to(dev), mask.to(dev)
            for name, (ut, spans, K, V, _, _) in models.items():
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    y = ut(tg, mg).to(torch.bfloat16)                      # = inputs_embeds dtype in the LLM
                y = y.float()
                last = torch.stack([y[:, e - 1] for s, e in spans], 1)     # [n, 12, H]
                mean = torch.stack([y[:, s:e].mean(1) for s, e in spans], 1)
                r = torch.stack([last, mean], 2).cpu().numpy().astype(np.float16)   # [n, 12, 2, H]
                K[i0:i0 + n], V[i0:i0 + n] = r[:, :2], r[:, 2:]
            if raw:
                t = tok.float() * mask[..., None].float()
                us = [base["units"][i] for i in sel]
                mean = torch.stack([t[:, u["start"]:u["end"]].sum(1) / mask[:, u["start"]:u["end"]].sum(1, keepdim=True).clamp(min=1)
                                    for u in us], 1).numpy().astype(np.float16)
                raw["raw_mean"][0][i0:i0 + n, :, 0] = mean[:, :2]
                raw["raw_mean"][1][i0:i0 + n, :, 0] = mean[:, 2:]
                cat = [t[:, u["start"]:u["end"]].reshape(n, -1).numpy().astype(np.float16) for u in us]
                raw["raw_cat"][0][i0:i0 + n, :, 0] = np.stack(cat[:2], 1)
                raw["raw_cat"][1][i0:i0 + n, :, 0] = np.stack(cat[2:], 1)
            i0 += n
            if (i0 // n) % 20 == 0:
                print(f"{i0}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    for name, (ut, spans, K, V, o, info) in models.items():
        K.flush(), V.flush()
        np.save(o / "ids.npy", np.array(ids))
        np.save(o / "present.npy", np.ones((len(ids), 12), bool))
        json.dump({**info, "layers": ["last", "mean"], "units": KID + VERT, "n": len(ids), "hidden": a.hidden},
                  open(o / "info.json", "w"), indent=1)
    for nm, (K, V, o) in raw.items():
        K.flush(), V.flush()
        np.save(o / "ids.npy", np.array(ids))
        np.save(o / "present.npy", np.ones((len(ids), 12), bool))
        json.dump({"layers": [nm], "units": KID + VERT, "n": len(ids), "dim_kid": K.shape[-1], "dim_vert": V.shape[-1]},
                  open(o / "info.json", "w"), indent=1)
    print(f"done {i0} cases {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

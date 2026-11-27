#!/usr/bin/env python3
"""Layer probe, step 1 (GPU): LLM hidden states at the kidney / vertebra UNIT-token positions of a trained method-4 arm,
prompt-only forward (no generation). Generalises probe_tokens/P_gt/code/extract_c.py (11-23) to any token layout.

Same forward as extract_c.py / llm_U_gt extract_hs.py: Lingshu-7B bf16 + merged LoRA + the arm's adapter, the row's own
inference prompt, left padding, generate-style position_ids, bf16 autocast, output_hidden_states.
hidden_states index: 0 = embedding input (= the projected unit tokens), k = output of decoder block k. Default layers
0 8 14 20 27 (as 11-23).

Model loading is delegated to a BUILDER file (--builder path.py) defining
    build(run_dir, llm_path, prompts_jsonl, device, opts) -> dict(
        tk, llm (merged HF causal LM), model (has .embed(input_ids, tok, mask) -> inputs_embeds), img_id,
        dataset (rows of prompts_jsonl, eval mode), collate (callable for DataLoader),
        unit_names (list[str]: name of each image-token position, in order; static layouts) -- optional)
  builders/p_gt.py      reference (P_gt arm: 256 global + 52 Pillar unit tokens) = extract_c.py
  builders/token_route.py  X1/X2/X3 (fill in once token_route/ defines its model; see that file)
Unit-position lookup (per case: index of the unit among the image-placeholder tokens of the sequence), first that applies:
  1. the collated batch has "unit_names": list (per case) of per-image-token names   (variable layouts)
  2. --layout FILE.json: {"unit_names": [...]} (static) ; or "auto": <code>/unit_layout.json | token_layout.json
  3. build() returned unit_names (static)
Names are matched with --name-map JSON or the default aliases (kidney_right|kidney_r|right_kidney, T8|vertebrae_T8|...).
A unit absent in a case gets zeros and a False in present.npy (reported).
Arm Y2 copy (code_Y2/probe_y2, 2026-11-24): additionally writes <out>/mean/{kid,vert}.npy = the MEAN hidden state over
ALL image tokens of the unit (the original kid/vert keep the last-token readout, identical to the X-arm curves).
Outputs <out>/kid.npy [N, 2, L, H] (right, left), vert.npy [N, 10, L, H] (T8..L5), present.npy [N, 12], ids.npy,
info.json. ids stay on the server; nothing of the report text is written.
"""
import argparse
import functools
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

KID = ["kidney_right", "kidney_left"]
LEVELS = ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]
ALIASES = {"kidney_right": ["kidney_right", "kidney_r", "right_kidney", "kid_right"],
           "kidney_left": ["kidney_left", "kidney_l", "left_kidney", "kid_left"],
           **{v: [v, f"vertebrae_{v}", f"vertebra_{v}", v.lower(), f"vert_{v}"] for v in LEVELS}}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def resolve(names, name_map):
    """per-image-token names -> [12] indices (-1 if absent) for KID + LEVELS."""
    pos = {n: i for i, n in enumerate(names)}
    out = []
    for u in KID + LEVELS:
        cands = [name_map[u]] if u in name_map else ALIASES[u]
        out.append(next((pos[c] for c in cands if c in pos), -1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--builder", required=True)
    ap.add_argument("--run", required=True, help="trained arm checkpoint dir (manifest.json, lora/, adapter.pt ...)")
    ap.add_argument("--prompts", required=True, help="the arm's prompt jsonl rows (case_id, split, prompt, ...)")
    ap.add_argument("--cases", required=True, help="cases.npz from make_cases.py (only its subset is forwarded)")
    ap.add_argument("--llm", default=str(Path.home() / "Desktop/Tony/models/Lingshu-7B"))
    ap.add_argument("--code", default="", help="model code dir handed to the builder (e.g. token_route/)")
    ap.add_argument("--layout", default="", help="unit layout json, or 'auto'")
    ap.add_argument("--name-map", default="", help="json {kidney_right: <name in layout>, T8: ..., ...}")
    ap.add_argument("--layers", default="0,8,14,20,27")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--opt", action="append", default=[], help="key=value passed to build() (e.g. store=/path)")
    ap.add_argument("--check", action="store_true", help="first batch: batched vs single-row forward")
    ap.add_argument("--device", default="cuda", help="cpu only for the smoke test")
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name_map = json.loads(Path(a.name_map).read_text()) if a.name_map else {}

    # ---- prompt rows of the probe subset (train/val only; test refused)
    c = np.load(a.cases, allow_pickle=True)
    want = set(c["ids"][c["subset"]])
    rows = {}
    for line in open(a.prompts):
        r = json.loads(line)
        if r["case_id"] in want:
            assert r.get("split") in ("train", "val"), "test row in probe prompts"
            rows[r["case_id"]] = line
    miss = len(want) - len(rows)
    print(f"[cases] subset {len(want)}, with prompt rows {len(rows)} (missing {miss})", flush=True)
    split_of = dict(zip(c["ids"], c["split"]))
    order = sorted(rows, key=lambda k: (split_of[k] != "val", k))        # val first (a --limit dry run sees val)
    if a.limit:
        order = order[:a.limit]
    sub_path = out / "probe_prompts.jsonl"
    sub_path.write_text("".join(rows[k] for k in order))

    opts = dict(kv.split("=", 1) for kv in a.opt)
    if a.code:
        opts["code"] = a.code
    B = load_module(a.builder, "probe_builder")
    dev = torch.device(a.device)
    t0 = time.time()
    built = B.build(Path(a.run), a.llm, str(sub_path), dev, opts)
    tk, llm, model, img_id, ds = built["tk"], built["llm"], built["model"], built["img_id"], built["dataset"]
    static = None
    if a.layout == "auto" and a.code:
        for fn in ("unit_layout.json", "token_layout.json"):
            if (Path(a.code) / fn).exists():
                a.layout = str(Path(a.code) / fn)
                break
    if a.layout and a.layout != "auto":
        static = json.loads(Path(a.layout).read_text())["unit_names"]
    elif built.get("unit_names"):
        static = built["unit_names"]
    static_idx = resolve(static, name_map) if static else None
    if static_idx is not None:
        print(f"[layout] static, {len(static)} image tokens; unit index {dict(zip(KID + LEVELS, static_idx))}", flush=True)
    print(f"[load] {time.time() - t0:.0f}s; forward {len(ds)} cases", flush=True)

    N, H, nL = len(ds), llm.config.hidden_size, len(layers)
    kid = np.lib.format.open_memmap(out / "kid.npy", "w+", np.float16, (N, 2, nL, H))
    vert = np.lib.format.open_memmap(out / "vert.npy", "w+", np.float16, (N, 10, nL, H))
    (out / "mean").mkdir(exist_ok=True)
    kid_m = np.lib.format.open_memmap(out / "mean/kid.npy", "w+", np.float16, (N, 2, nL, H))
    vert_m = np.lib.format.open_memmap(out / "mean/vert.npy", "w+", np.float16, (N, 10, nL, H))
    static_all = None
    if static:
        static_all = []
        for u in KID + LEVELS:
            cands = [name_map[u]] if u in name_map else ALIASES[u]
            nm = next((c for c in cands if c in static), None)
            static_all.append([i for i, x in enumerate(static) if x == nm] if nm else [])
    present = np.zeros((N, 12), bool)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=2, pin_memory=False, collate_fn=built["collate"])

    def fwd(ids, att, tok, mask):
        pos = att.long().cumsum(-1) - 1
        pos.masked_fill_(att == 0, 1)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
            emb = model.embed(ids, tok, mask)
            o = llm.model(inputs_embeds=emb, attention_mask=att, position_ids=pos, output_hidden_states=True,
                          use_cache=False)
        return o.hidden_states

    ids_out, i0, t1 = [], 0, time.time()
    for b in dl:
        ids, att = b["input_ids"].to(dev), b["attention_mask"].to(dev)
        tok, mask = b["tok"].to(dev), b["mask"].to(dev)
        hs = fwd(ids, att, tok, mask)
        Bn = ids.shape[0]
        for k in range(Bn):
            ipos = (ids[k] == img_id).nonzero()[:, 0]                       # sequence positions of image tokens
            uidx = resolve(b["unit_names"][k], name_map) if "unit_names" in b else static_idx
            assert uidx is not None, "no unit layout: give --layout or let the builder / batch provide unit names"
            for j, u in enumerate(uidx):
                if u < 0 or u >= len(ipos):
                    continue
                v = torch.stack([hs[l][k, ipos[u]] for l in layers], 0).float().cpu().numpy().astype(np.float16)
                (kid[i0 + k, j] if j < 2 else vert[i0 + k, j - 2])[...] = v
                present[i0 + k, j] = True
                allp = ipos[static_all[j]]
                vm = torch.stack([hs[l][k, allp].float().mean(0) for l in layers], 0).cpu().numpy().astype(np.float16)
                (kid_m[i0 + k, j] if j < 2 else vert_m[i0 + k, j - 2])[...] = vm
        if a.check and i0 == 0:
            k = int(att.sum(1).argmin())
            keep = att[k].bool()
            hs1 = fwd(ids[k:k + 1, keep], att[k:k + 1, keep], tok[k:k + 1], mask[k:k + 1])
            ip_b = (ids[k] == img_id).nonzero()[:, 0]
            ip_1 = (ids[k, keep] == img_id).nonzero()[:, 0]
            for l in (0, 14, 27):
                if l in layers:
                    d = (hs1[l][0, ip_1].float() - hs[l][k, ip_b].float()).abs().max().item()
                    s = hs[l][k, ip_b].float().abs().mean().item()
                    print(f"[check] layer {l} image tokens |batched - single| max {d:.3g} (mean |h| {s:.3g})", flush=True)
            print(f"[check] prompt lengths {att.sum(1).tolist()}, image tokens {(ids == img_id).sum(1).tolist()}", flush=True)
        i0 += Bn
        ids_out += list(b["case_id"])
        if (i0 // Bn) % 25 == 0 or i0 == N:
            el = time.time() - t1
            print(f"{i0}/{N} {el:.0f}s ({el / i0:.3f} s/case, eta {el / i0 * (N - i0) / 60:.1f} min)", flush=True)
    kid.flush(), vert.flush(), kid_m.flush(), vert_m.flush()
    np.save(out / "present.npy", present)
    np.save(out / "ids.npy", np.array(ids_out))
    info = {"layers": layers, "units": KID + LEVELS, "n": N, "hidden": H, "batch": a.batch, "run": str(a.run),
            "present_rate": dict(zip(KID + LEVELS, present.mean(0).round(4).tolist())),
            "seconds_forward": time.time() - t1, "seconds_total": time.time() - t0}
    json.dump(info, open(out / "info.json", "w"), indent=1)
    print("present rate per unit", info["present_rate"], flush=True)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()

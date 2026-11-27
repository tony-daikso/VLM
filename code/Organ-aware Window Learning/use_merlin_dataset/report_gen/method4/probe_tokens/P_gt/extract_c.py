#!/usr/bin/env python3
"""probe_tokens / P_gt step (c) (Spark): LLM hidden states of the P_gt model at the kidney / vertebra unit-token
positions, prompt-only forward (no generation). Same pieces as pillar_arm/infer_p.py -> infer.py: Lingshu-7B bf16 +
merged LoRA (runs/P_gt/best), PillarAdapter (mode both, 256 global + 52 unit tokens), M4Dataset prompt (the row's own
inference prompt, ChatML, left padding, generate-style position_ids), bf16 autocast.
hidden_states index convention = llm_U_gt: 0 = embedding input (= projected tokens), k = output of decoder block k.
Image positions: 256 + unit; units kidney_right 4, kidney_left 3, T8..L5 12..21 (pillar_units.UNITS).
Output <out>/hs.npy [N, 12, len(LAYERS), 3584] fp16 (unit order right, left, T8..L5), <out>/ids.npy, info.json.
"""
import argparse
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True, help="dir with m4_common.py, m4_data.py, m4_model.py, train.py, pillar_arm/")
ap.add_argument("--run", required=True)
ap.add_argument("--store", required=True)
ap.add_argument("--prompts", required=True)
ap.add_argument("--llm", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--check", action="store_true")
a = ap.parse_args()
sys.path.insert(0, str(Path(a.code) / "pillar_arm"))
sys.path.insert(0, a.code)
import p_arm  # noqa: E402
from m4_common import BACKBONES  # noqa: E402
from m4_data import collate  # noqa: E402
from m4_model import ReportGenModel  # noqa: E402
from train import load_llm  # noqa: E402

LAYERS = [0, 8, 14, 20, 27]
UNIT_POS = [4, 3] + list(range(12, 22))


def main():
    run = Path(a.run)
    man = json.loads((run / "manifest.json").read_text())
    margs, pc = man["args"], json.loads((run / "pillar.json").read_text())
    assert margs["stage"] == 2 and margs["out"].endswith("/runs/P_gt") and pc["mode"] == "both" and pc["n_tokens"] == 308
    assert pc["unit_names"][4] == "kidney_right" and pc["unit_names"][3] == "kidney_left"
    assert [pc["unit_names"][u] for u in range(12, 22)] == ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]
    p_arm.CFG.root, p_arm.CFG.mode, p_arm.CFG.n_global, p_arm.CFG.allow_missing = a.store, "both", 256, False
    NG, NT = 256, p_arm.CFG.n_tokens
    dev = torch.device("cuda")
    bbn = margs.get("backbone", "lingshu7b")
    t0 = time.time()
    tk, llm = load_llm(a.llm, torch.bfloat16, dev, bbn)
    from peft import PeftModel
    llm = PeftModel.from_pretrained(llm, run / "lora").merge_and_unload()
    llm.eval()
    adapter = p_arm.PillarAdapter(llm.config.hidden_size, "both", 256, dim=margs["res_dim"], depth=margs["res_depth"],
                                  heads=margs["res_heads"]).to(dev)
    adapter.load_state_dict(torch.load(run / "adapter.pt", map_location=dev))
    adapter.eval()
    img_id = tk.convert_tokens_to_ids(BACKBONES[bbn]["img_token"])
    model = ReportGenModel(llm, adapter, img_id)
    tk.padding_side = "left"
    print(f"[load] {time.time() - t0:.0f}s", flush=True)
    ds = p_arm.PDataset(a.prompts, tk, True, backbone=bbn, allow_test=False, train=False)
    assert all(r["split"] in ("train", "val") for r in ds.rows) and ds.n_missing == 0
    if a.limit:
        ds = Subset(ds, list(range(a.limit)))
    N, H = len(ds), llm.config.hidden_size
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(out / "hs.npy", "w+", np.float16, (N, len(UNIT_POS), len(LAYERS), H))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=2, pin_memory=False,
                    collate_fn=functools.partial(collate, pad_id=tk.pad_token_id, train=False))
    upos = torch.tensor([NG + u for u in UNIT_POS], device=dev)

    def fwd(ids, att, tok, mask):
        pos = att.long().cumsum(-1) - 1
        pos.masked_fill_(att == 0, 1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            emb = model.embed(ids, tok, mask)
            o = llm.model(inputs_embeds=emb, attention_mask=att, position_ids=pos, output_hidden_states=True,
                          use_cache=False)
        return o.hidden_states

    ids_out, i0, t1 = [], 0, time.time()
    for b in dl:
        ids, att = b["input_ids"].to(dev), b["attention_mask"].to(dev)
        tok, mask = b["tok"].to(dev), b["mask"].to(dev)
        hs = fwd(ids, att, tok, mask)
        B = ids.shape[0]
        ip = (ids == img_id).nonzero()[:, 1].view(B, NT)[:, upos]          # [B, 12] sequence positions
        ar = torch.arange(B, device=dev)[:, None]
        mm[i0:i0 + B] = torch.stack([hs[l][ar, ip] for l in LAYERS], 2).float().cpu().numpy().astype(np.float16)
        if a.check and i0 == 0:
            k = int(att.sum(1).argmin())
            keep = att[k].bool()
            hs1 = fwd(ids[k:k + 1, keep], att[k:k + 1, keep], tok[k:k + 1], mask[k:k + 1])
            ip1 = (ids[k:k + 1, keep] == img_id).nonzero()[:, 1][upos]
            for l in (0, 14, 27):
                d = (hs1[l][0, ip1].float() - hs[l][k, ip[k]].float()).abs().max().item()
                s = hs[l][k, ip[k]].float().abs().mean().item()
                print(f"[check] layer {l} unit tokens |batched - single| max {d:.3g} (mean |h| {s:.3g})", flush=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                u = adapter.forward_units(mask)            # P arm: "mask" = units [B, 52, 771]
            d = (u[:, UNIT_POS].float() - hs[0][ar, ip].float()).abs().max().item()
            print(f"[check] hs[0] at unit positions vs adapter.forward_units max diff {d:.3g}", flush=True)
            print(f"[check] prompt lengths {att.sum(1).tolist()}", flush=True)
        i0 += B
        ids_out += b["case_id"]
        if (i0 // B) % 25 == 0 or i0 == N:
            el = time.time() - t1
            print(f"{i0}/{N} {el:.0f}s ({el / i0:.3f} s/case, eta {el / i0 * (N - i0) / 60:.1f} min)", flush=True)
    mm.flush()
    np.save(out / "ids.npy", np.array(ids_out))
    json.dump({"layers": LAYERS, "unit_pos": UNIT_POS, "n": N, "hidden": H, "batch": a.batch,
               "seconds_forward": time.time() - t1, "seconds_total": time.time() - t0}, open(out / "info.json", "w"),
              indent=1)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()

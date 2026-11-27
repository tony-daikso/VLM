#!/usr/bin/env python3
"""probe_tokens / adapter_U_gt (2026-11-23): run the trained U_gt ImageAdapter over the train+val OWL npz features and
save, per case (order = improve/probe/meta.npz, the raw-OWL-unit probe case set: 15,306 train + 5,055 val, no test):

  res.npy      [N, 32, 3584] fp16  resampler output tokens after out_ln + MLP projector (= the 32 LLM image embeddings)
  pre_kid.npy  [N, 2, 45, 1024] fp16  pre-resampler tokens (LayerNorm+Linear 448->1024 + type embedding), the same 45
                                      kidney tokens per side as the raw probe (organ3 kidney_<side> x5 +
                                      ru_hydronephrosis k0/k1 x40); side order (right, left); masked tokens = 0
  pre_vert.npy [N, 10, 12, 1024] fp16 same for T8..L5 (vert15 x6 + bone3 x6)
  index.npz    split + kid_mask / vert_mask (copied from meta.npz; no ids written here)

Adapter runs under bf16 autocast exactly like infer.py. Test split: never in meta.npz; asserted.
usage: nice -n 10 python extract_adapter.py --out ../out [--limit 8] [--batch 32]
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "m4code"))
from m4_model import ImageAdapter, read_token_meta  # noqa: E402

M4 = Path("/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/report_gen/m4")
LEVELS = ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]


def token_index(meta_path):
    """identical to improve/unit_probe.py token_index()"""
    by = {}
    for r in csv.DictReader(open(meta_path)):
        by.setdefault((r["group"], r["unit"]), []).append(int(r["tok"]))
    kid = [by[("organ3", f"kidney_{s}")] + by[("ru_hydronephrosis", k)] for s, k in (("right", "k0"), ("left", "k1"))]
    vert = [by[("vert15", lv)] + by[("bone3", lv)] for lv in LEVELS]
    assert all(len(x) == 45 for x in kid) and all(len(x) == 12 for x in vert)
    return np.array(kid), np.array(vert)


class DS(Dataset):
    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        z = np.load(M4 / "features/main" / f"{self.ids[i]}.npz")
        return i, torch.from_numpy(z["tok"].astype(np.float16)), torch.from_numpy(z["mask"].astype(bool))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(M4 / "runs/U_gt/best"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="dry-run: first N cases of each split")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run = Path(a.run)
    man = json.loads((run / "manifest.json").read_text())
    ma = man["args"]
    meta_path = M4 / "features/token_meta.csv"
    assert hashlib.md5(meta_path.read_bytes()).hexdigest() == man["token_meta_md5"], "token_meta differs from training"
    assert not ma.get("aux_unit_loss") and not ma.get("resampler_groups")

    meta = np.load(M4 / "improve/probe/meta.npz")
    ids, split = meta["ids"], meta["split"]
    assert set(split) == {"train", "val"}, "test must never appear"
    sel = np.arange(len(ids))
    if a.limit:
        sel = np.concatenate([np.where(split == s)[0][: a.limit] for s in ("train", "val")])
    N = len(sel)
    kid_i, vert_i = token_index(meta_path)

    dev = torch.device("cuda")
    ad = ImageAdapter(read_token_meta(meta_path), 3584, dim=ma["res_dim"], n_latents=32, depth=ma["res_depth"],
                      heads=ma["res_heads"]).to(dev)
    ad.load_state_dict(torch.load(run / "adapter.pt", map_location=dev))
    ad.eval()

    om = np.lib.format.open_memmap
    RES = om(out / "res.npy", "w+", np.float16, (N, 32, 3584))
    PK = om(out / "pre_kid.npy", "w+", np.float16, (N, 2, 45, 1024))
    PV = om(out / "pre_vert.npy", "w+", np.float16, (N, 10, 12, 1024))
    np.savez(out / "index.npz", split=split[sel], kid_mask=meta["kid_mask"][sel], vert_mask=meta["vert_mask"][sel],
             sel=sel, run=str(run), limit=a.limit)
    dl = DataLoader(DS(ids[sel]), batch_size=a.batch, shuffle=False, num_workers=a.workers, pin_memory=False)
    kt, vt = torch.from_numpy(kid_i).to(dev), torch.from_numpy(vert_i).to(dev)
    t0, n_done, n_nonfinite = time.time(), 0, 0
    with torch.no_grad():
        for idx, tok, mask in dl:
            tok, mask = tok.to(dev), mask.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                res = ad(tok, mask)                                            # [B, 32, 3584]
                x = ad.inp(tok.float()) + ad.type_emb()[None]                  # [B, T, 1024] pre-resampler
            x = x.float() * mask[..., None].float()                            # masked tokens -> 0
            pk, pv = x[:, kt], x[:, vt]                                        # [B,2,45,1024], [B,10,12,1024]
            res = res.float()
            n_nonfinite += int((~torch.isfinite(res)).sum() + (res.abs() > 65000).sum())
            i = idx.numpy()
            RES[i] = res.half().cpu().numpy()
            PK[i] = pk.half().cpu().numpy()
            PV[i] = pv.half().cpu().numpy()
            n_done += len(i)
            if n_done % (a.batch * 50) < a.batch or n_done == N:
                el = time.time() - t0
                print(f"{n_done}/{N} {el:.0f}s ({n_done / el:.1f} cases/s)", flush=True)
    RES.flush(), PK.flush(), PV.flush()
    info = {"n": N, "seconds": round(time.time() - t0, 1), "nonfinite_or_fp16_overflow": n_nonfinite,
            "res_shape": list(RES.shape), "pre_kid_shape": list(PK.shape), "pre_vert_shape": list(PV.shape),
            "n_train": int((split[sel] == "train").sum()), "n_val": int((split[sel] == "val").sum()),
            "res_abs_max_sample": float(np.abs(RES[: min(N, 64)].astype(np.float32)).max()),
            "run": str(run), "step": man.get("step"), "epoch": man.get("epoch")}
    (out / "extract_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))
    assert n_nonfinite == 0


if __name__ == "__main__":
    main()

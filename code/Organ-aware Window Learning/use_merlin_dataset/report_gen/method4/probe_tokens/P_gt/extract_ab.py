#!/usr/bin/env python3
"""probe_tokens / P_gt, steps (a)+(b) features (CT-rate, CPU or 3080).

(a) raw Pillar unit features of the P_gt store: units [52, 768] (vec16 | vec64) + uinfo [52, 3]  -> 771-d
(b) the same units after the trained P_gt projector (runs/P_gt/best/adapter.pt, unit branch of p_arm.PillarAdapter:
    present ? LN->Linear(feat) + Linear(info) : missing; + type; LN; MLP 1024 -> 3584) = the vectors that are scattered
    into the LLM input at image positions 256 + u.
Units used (pillar_units.UNITS order): kidney_right = 4, kidney_left = 3 (sides stored as [right, left] like the labels),
T8..L5 = 12..21 (separate per-level units, TS ids 36..27).
Also selects the step-(c) case subset (positives + sampled negatives, train in_raw_probe / val), seed fixed.
Writes <out>/feat_{a,b}_{kid,vert}.npy (fp16), <out>/cases.npz (ids, split, subset flag, neg-pool weights). ids stay on
the server.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

KID_U = [4, 3]                       # right, left
VERT_U = list(range(12, 22))         # T8..L5
LEVELS = ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]


class UnitBranch(nn.Module):
    """parameter names / forward identical to p_arm.PillarAdapter unit branch."""

    def __init__(self, hidden=3584, dim=1024, n_units=52, unit_dim=768, info_dim=3):
        super().__init__()
        self.u_inp = nn.Sequential(nn.LayerNorm(unit_dim), nn.Linear(unit_dim, dim))
        self.u_info = nn.Linear(info_dim, dim)
        self.u_type = nn.Parameter(torch.zeros(n_units, dim))
        self.u_missing = nn.Parameter(torch.zeros(dim))
        self.u_ln = nn.LayerNorm(dim)
        self.u_proj = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.unit_dim = unit_dim

    def forward(self, units):
        u = units.float()
        feat, info = u[..., :self.unit_dim], u[..., self.unit_dim:]
        present = info[..., :1] > 0.5
        x = torch.where(present, self.u_inp(feat) + self.u_info(info), self.u_missing.expand_as(self.u_type)[None])
        return self.u_proj(self.u_ln(x + self.u_type[None]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-neg-train", type=int, default=2000)
    ap.add_argument("--n-neg-val", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hy = pd.read_parquet(Path(a.labels) / "hydronephrosis_side.parquet")
    fx = pd.read_parquet(Path(a.labels) / "fracture_level.parquet")
    assert (hy.case_id.values == fx.case_id.values).all()
    keep = ((hy.split == "train") & hy.in_raw_probe) | (hy.split == "val")
    hy, fx = hy[keep].reset_index(drop=True), fx[keep].reset_index(drop=True)
    sids = (Path(a.store) / "ids.txt").read_text().split()
    sidx = {c: i for i, c in enumerate(sids)}
    done = np.load(Path(a.store) / "done.npy")
    row = np.array([sidx.get(c, -1) for c in hy.case_id])
    ok = (row >= 0)
    ok[ok] = done[row[ok]] == 1
    print(f"cases {len(hy)}, with Pillar features {ok.sum()}", flush=True)
    hy, fx, row = hy[ok].reset_index(drop=True), fx[ok].reset_index(drop=True), row[ok]
    ids, split = hy.case_id.to_numpy(), hy.split.to_numpy()

    # ---- step-(c) subset
    rng = np.random.default_rng(a.seed)
    pos = hy.side_eval.to_numpy() | fx.level_eval.to_numpy()
    negpool = (hy.hy_case.fillna(-1).to_numpy() == 0) & (fx.fx_case.fillna(-1).to_numpy() == 0)
    sub = pos.copy()
    w = np.ones(len(ids))
    for sp, nn_ in (("train", a.n_neg_train), ("val", a.n_neg_val)):
        cand = np.where(negpool & (split == sp) & ~pos)[0]
        pick = rng.choice(cand, size=min(nn_, len(cand)), replace=False)
        sub[pick] = True
        w[pick] = len(cand) / len(pick)
        print(f"{sp}: positives {int((pos & (split == sp)).sum())}, neg pool {len(cand)}, sampled {len(pick)}, "
              f"subset {int((sub & (split == sp)).sum())}", flush=True)
    np.savez(out / "cases.npz", ids=ids, split=split, subset=sub, negw=w, store_row=row)

    # ---- features
    U = np.load(Path(a.store) / "units.npy", mmap_mode="r")
    I = np.load(Path(a.store) / "uinfo.npy", mmap_mode="r")
    sel = KID_U + VERT_U
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    m = UnitBranch().to(dev)
    sd = {k: v for k, v in torch.load(a.adapter, map_location="cpu").items() if k.startswith("u_")}
    m.load_state_dict(sd, strict=True)
    m.eval()
    N = len(ids)
    FA = np.zeros((N, 12, 771), np.float16)
    FB = np.zeros((N, 12, 3584), np.float16)
    order = np.argsort(row)                                     # sequential mmap reads
    bs = 256
    with torch.no_grad():
        for s in range(0, N, bs):
            ix = order[s:s + bs]
            u = np.concatenate([np.asarray(U[row[ix]], np.float32), np.asarray(I[row[ix]], np.float32)], -1)  # [b,52,771]
            FA[ix] = u[:, sel].astype(np.float16)
            FB[ix] = m(torch.from_numpy(u).to(dev))[:, sel].float().cpu().numpy().astype(np.float16)
            if s % 5120 == 0:
                print(f"  {s}/{N}", flush=True)
    for nm, F in (("a", FA), ("b", FB)):
        np.save(out / f"feat_{nm}_kid.npy", F[:, :2])
        np.save(out / f"feat_{nm}_vert.npy", F[:, 2:])
    pres = FA[:, :, 768] > 0.5
    json.dump({"n": int(N), "subset_n": int(sub.sum()), "kidney_present": pres[:, :2].mean(0).round(4).tolist(),
               "vert_present": pres[:, 2:].mean(0).round(4).tolist(), "units": {"kid_right": 4, "kid_left": 3,
               "T8..L5": VERT_U}}, open(out / "extract_ab.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()

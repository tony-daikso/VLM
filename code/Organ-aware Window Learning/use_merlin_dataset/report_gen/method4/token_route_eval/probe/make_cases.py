#!/usr/bin/env python3
"""Case set for the layer probe (same selection as probe_tokens/P_gt/extract_ab.py, 11-23, seed 20261123):
train cases with in_raw_probe + all val cases (labels/*.parquet hold train/val only; test is never read), restricted to
cases that have features; the step-(c) subset = every side_eval / level_eval positive + 2,000 train / 1,000 val sampled
negatives (hy_case == 0 and fx_case == 0); negw = 1 / sampling rate (used by the F1 threshold).

Availability (pick one):
  --pillar-store DIR   ids.txt + done.npy of the P_gt Pillar store -> reproduces the 11-23 P_gt set exactly
                       (20,361 cases; subset train 3,885 / val 1,605)
  --avail-ids FILE     one case id per line (e.g. the token-route arm's prompt ids with OWL unit features)
Writes <out>/cases.npz (ids, split, subset, negw); ids stay on the server.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="probe_tokens/labels (hydronephrosis_side / fracture_level parquet)")
    ap.add_argument("--pillar-store", default="")
    ap.add_argument("--avail-ids", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-neg-train", type=int, default=2000)
    ap.add_argument("--n-neg-val", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261123)
    a = ap.parse_args()
    assert bool(a.pillar_store) != bool(a.avail_ids), "give exactly one of --pillar-store / --avail-ids"
    hy = pd.read_parquet(Path(a.labels) / "hydronephrosis_side.parquet")
    fx = pd.read_parquet(Path(a.labels) / "fracture_level.parquet")
    assert (hy.case_id.values == fx.case_id.values).all() and set(hy.split) <= {"train", "val"}
    keep = ((hy.split == "train") & hy.in_raw_probe) | (hy.split == "val")
    hy, fx = hy[keep].reset_index(drop=True), fx[keep].reset_index(drop=True)
    if a.pillar_store:
        sids = (Path(a.pillar_store) / "ids.txt").read_text().split()
        done = np.load(Path(a.pillar_store) / "done.npy")
        avail = {c for c, d in zip(sids, done) if d == 1}
    else:
        avail = set(Path(a.avail_ids).read_text().split())
    ok = hy.case_id.isin(avail).to_numpy()
    print(f"cases {len(hy)}, with features {ok.sum()}", flush=True)
    hy, fx = hy[ok].reset_index(drop=True), fx[ok].reset_index(drop=True)
    ids, split = hy.case_id.to_numpy(), hy.split.to_numpy()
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
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "cases.npz", ids=ids, split=split, subset=sub, negw=w)
    (out / "subset_ids.txt").write_text("\n".join(ids[sub]) + "\n")
    print(f"wrote {out}/cases.npz ({len(ids)} cases, subset {int(sub.sum())})", flush=True)


if __name__ == "__main__":
    main()

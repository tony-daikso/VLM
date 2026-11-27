#!/usr/bin/env python3
"""U6: are the 5 mm inputs complete?  prints one JSON line {emb, R4, fib, missing:[...]} ; exit 0 always.
A file counts as ready when it exists and has not been modified for --stable seconds (writer finished).
Only oof_scores.csv / dev_scores.csv / meta.json / the h5 are checked (stat only; the h5 is opened for its row count)."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import u6_cfg as UC  # noqa: E402

R4_OPT6 = ["nod_rflat2_age", "nod_rflat2_kg_age", "nod_rflat2_nodmass_weak", "nod_rflat2_nodsmall_dw", "nod_rflat2_nodsmall_dw_nodmass_weak",
           "nod_rflat2_unm05", "nod_rflat2_w0", "nod_rflat_lb_kg", "nod_rflat_lb_w0"]
FIB_OPT6 = ["ens8_mt_age", "mt6_rules", "fs_meanr2_w0"]
N_ROWS = 23868


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stable", type=int, default=600)
    UC.add_args(ap)
    a = ap.parse_args()
    UC.resolve(a)
    now = time.time()
    ok = lambda p: os.path.exists(p) and now - os.path.getmtime(p) > a.stable
    miss = {"emb": [], "radar": [], "owl": [], "opt6_nod": [], "opt6_fib": []}
    if not ok(a.radar_h5):
        miss["emb"].append(a.radar_h5)
    else:
        import h5py
        try:
            with h5py.File(a.radar_h5, "r") as h:
                n = len(h["volume_name"])
            if n < N_ROWS:
                miss["emb"].append(f"{a.radar_h5} rows {n} < {N_ROWS}")
        except Exception as e:  # noqa: BLE001
            miss["emb"].append(f"{a.radar_h5} unreadable: {e}")
    names, dirs, _ = UC.base8(a)
    for n, d in zip(names, dirs):
        for f in ("oof_scores.csv", "dev_scores.csv"):
            if not ok(os.path.join(d, f)):
                miss["radar" if n.startswith("radar:") else "owl"].append(os.path.join(d, f))
    for key, runs in (("opt6_nod", R4_OPT6), ("opt6_fib", FIB_OPT6)):
        for r in runs:
            for f in ("oof_scores.csv", "dev_scores.csv"):
                if not ok(os.path.join(a.opt6_runs, r, f)):
                    miss[key].append(os.path.join(a.opt6_runs, r, f))
    st = {"emb": not miss["emb"], "R4": not (miss["emb"] or miss["radar"] or miss["opt6_nod"]),
          "fib": not (miss["radar"] or miss["owl"] or miss["opt6_fib"]),
          "n_missing": {k: len(v) for k, v in miss.items()}, "first_missing": {k: v[:2] for k, v in miss.items() if v}}
    print(json.dumps(st, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

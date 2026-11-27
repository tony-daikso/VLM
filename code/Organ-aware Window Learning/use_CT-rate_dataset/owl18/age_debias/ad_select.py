#!/usr/bin/env python3
"""Pre-registered selection on the train 5-fold OOF only (v6 labels): per family, max OOF macro age-matched AUROC subject
to OOF macro AUROC >= baseline - .010 (reference family: max OOF macro AUROC). dev labels are never used here; dev
prediction arrays are only copied (feat -> sel composition) so that the F->S stack can use them later.
usage: ad_select.py feat | ad_select.py stack --level S"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import ad_common as C

FAM_F = {"add": ["add_joint_mlp", "add_joint_spline", "add_frozen_mlp", "add_frozen_spline"], "rubi": ["rubi_mlp", "rubi_spline"],
         "grl": ["grl_lam0.1", "grl_lam0.3", "grl_lam1", "grl_lam3"], "resid": ["resid"]}


def oof_stats(Y, P, age):
    return {"auroc": C.macro(Y, P), "age_matched": C.macro_matched(Y, P, age)}


def compose(cfg, key, which):
    """sel composition (baseline per-finding mean / MIL max map) for every checkpoint -> [ck, N, F]."""
    zs = {g: np.load(os.path.join(C.AD, "feat_runs", f"F_{cfg}__{g}", which), allow_pickle=True) for g in ("mean", "max")}
    ck = list(zs["mean"]["ckpts"])
    assert ck == list(zs["max"]["ckpts"]) and (zs["mean"]["vol"] == zs["max"]["vol"]).all()
    out = np.stack([zs[C.SEL_MAP[f]][key][:, :, i] for i, f in enumerate(C.FINDINGS)], -1)
    return ck, out, zs["mean"]["vol"]


def run_feat(a):
    D = C.load_rows()
    Y, age = D.Y[D.tr], D.age[D.tr]
    rows = []
    ck, Pb, vol = compose("base", "f", "oof.npz")
    assert (vol == D.vol[D.tr]).all()
    for i, e in enumerate(ck):
        rows.append({"family": "base", "cfg": "base", "ep": e, "key": "f", **oof_stats(Y, Pb[i], age)})
    base = [r for r in rows if r["ep"] == 60][0]
    for fam, cfgs in FAM_F.items():
        for cfg in cfgs:
            if not all(os.path.exists(os.path.join(C.AD, "feat_runs", f"F_{cfg}__{g}", "meta.json")) for g in ("mean", "max")):
                print("missing", cfg); continue
            ck, P, _ = compose(cfg, "f", "oof.npz")
            for i, e in enumerate(ck):
                rows.append({"family": fam, "cfg": cfg, "ep": e, "key": "f", **oof_stats(Y, P[i], age)})
            if fam == "add":
                ck, P, _ = compose(cfg, "fg", "oof.npz")
                for i, e in enumerate(ck):
                    rows.append({"family": "ref", "cfg": cfg, "ep": e, "key": "fg", **oof_stats(Y, P[i], age)})
            print(cfg, "scored", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(C.AD, "select_F_candidates.csv"), index=False)
    sel = {"baseline": {**base, "ok": True}}
    for fam in list(FAM_F) + ["ref"]:
        cands = T[T.family == fam].to_dict("records")
        if not cands:
            continue
        if fam == "ref":
            c, ok = max(cands, key=lambda r: r["auroc"]), True
        else:
            c, ok = C.select(cands, base["auroc"])
        sel[fam] = {**c, "ok": ok}
    os.makedirs(os.path.join(C.AD, "selected"), exist_ok=True)
    for fam, c in sel.items():
        ck, Po, vo = compose(c["cfg"], c["key"], "oof.npz")
        _, Pd, vd = compose(c["cfg"], c["key"], "dev_sealed.npz")
        i = ck.index(c["ep"])
        np.savez_compressed(os.path.join(C.AD, "selected", f"F_{fam}.npz"), oof=Po[i], dev=Pd[i], vol_oof=vo, vol_dev=vd,
                            name=f"F_{c['cfg']}_{c['key']}_ep{c['ep']}")
    json.dump({"rule": "max OOF macro age-matched AUROC s.t. OOF macro AUROC >= baseline - .010 (ref: max OOF macro AUROC)",
               "baseline_oof_auroc": base["auroc"], "selected": sel, "recommended": recommend(sel, base)},
              open(os.path.join(C.AD, "select_F.json"), "w"), indent=1, default=float)
    print(json.dumps(sel, indent=1, default=float))


def recommend(sel, base):
    cands = [{"fam": f, **c} for f, c in sel.items() if f not in ("baseline", "ref")]
    if not cands:
        return None
    c, ok = C.select(cands, base["auroc"])
    return {"family": c["fam"], "ok": ok}


def run_stack(a):
    D = C.load_rows()
    Y, age = D.Y[D.tr], D.age[D.tr]
    d0 = os.path.join(C.AD, "stack_runs", a.level)
    rows = []
    for nm in sorted(os.listdir(d0)):
        if not os.path.exists(os.path.join(d0, nm, "meta.json")):
            continue
        m = json.load(open(os.path.join(d0, nm, "meta.json")))
        z = np.load(os.path.join(d0, nm, "oof.npz"), allow_pickle=True)
        assert (z["vol"] == D.vol[D.tr]).all()
        meth = m["cfg"]["method"]
        rows.append({"family": meth, "cfg": nm, "key": "f", **oof_stats(Y, z["f"], age)})
        if meth == "add":
            rows.append({"family": "ref", "cfg": nm, "key": "fg", **oof_stats(Y, z["fg"], age)})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(C.AD, f"select_{a.level}_candidates.csv"), index=False)
    if a.level.startswith("FS"):
        # baseline = the current model (S level base__C0.1); FS 'base' configs = debiased E2 + plain stacker -> family 'plain'
        zb = np.load(os.path.join(C.AD, "stack_runs", "S", "base__C0.1", "oof.npz"))
        base = {"family": "baseline", "cfg": "S:base__C0.1", "key": "f", **oof_stats(Y, zb["f"], age)}
        T.loc[T.family == "base", "family"] = "plain"
        sel = {}
        fams = ("plain", "add", "rubi", "grl", "resid", "ref")
    else:
        base = T[(T.cfg == "base__C0.1")].iloc[0].to_dict()
        sel = {"baseline": {**base, "ok": True}}
        fams = ("add", "rubi", "grl", "resid", "ref")
    for fam in fams:
        cands = T[T.family == fam].to_dict("records")
        if not cands:
            continue
        c, ok = (max(cands, key=lambda r: r["auroc"]), True) if fam == "ref" else C.select(cands, base["auroc"])
        sel[fam] = {**c, "ok": ok}
    json.dump({"rule": "max OOF macro age-matched AUROC s.t. OOF macro AUROC >= baseline - .010 (ref: max OOF macro AUROC)",
               "level": a.level, "baseline_oof_auroc": base["auroc"], "selected": sel, "recommended": recommend(sel, base)},
              open(os.path.join(C.AD, f"select_{a.level}.json"), "w"), indent=1, default=float)
    print(T.sort_values("age_matched", ascending=False).to_string())
    print(json.dumps(sel, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["feat", "stack"])
    ap.add_argument("--level", default="S")
    a = ap.parse_args()
    {"feat": run_feat, "stack": run_stack}[a.cmd](a)


if __name__ == "__main__":
    main()

"""Single-study API check: for 3 val studies per disease, live_loader.score(disease, features) (one case, no batch dim,
nested crop dicts) must equal the batch result and the stored val score. usage: selftest_single.py [disease ...]"""
import sys, json, numpy as np, pandas as pd
DIS = sys.argv[1:] or ["hepatic_steatosis", "surgically_absent_gallbladder", "splenomegaly", "abdominal_aortic_aneurysm", "bowel_obstruction",
                       "hydronephrosis", "atherosclerosis", "ascites", "free_air", "appendicitis", "biliary_ductal_dilation", "osteopenia", "gallstones_N_U"]
sys.argv = sys.argv[:1]
import verify_other as VO, verify_tierA as VT
L = VO.L
_cr, _ur = VO.crop_rows, VT.units_rows                      # only the first 3 studies are needed (keeps I/O + RAM small)
VO.crop_rows = lambda d, ids: _cr(d, ids[:3]); VO.units_rows = lambda ids: _ur(ids[:3]); VT.units_rows = VO.units_rows


def one(F, i):
    out = {}
    for k, v in F.items():
        if k == "feat": out[k] = {c: (None if pd.isna(x) else float(x)) for c, x in v.iloc[i].items()}
        elif isinstance(v, dict):
            out[k] = {kk: (one(vv, i) if isinstance(vv, dict) and kk not in ("units",) and not isinstance(vv, list) else (vv if kk == "units" else np.asarray(vv)[i]))
                      for kk, vv in v.items()}
        else: out[k] = np.asarray(v)[i]
    return out


res = {}
for d in DIS:
    if d in VT.TA:
        sv = pd.read_csv(VT.IB + f"scores/{d}_val.csv").head(3); ids = list(sv.study_id); ref = sv["stack"].values
        F0, _ = VT.ib_feats(d); feat = pd.DataFrame({"study_id": ids}).merge(F0, on="study_id", how="left").drop(columns="study_id")
        F = dict(units=VT.units_rows(ids), feat=feat)
    else:
        ids, F, ref, _ = VO.build(d)
        k = list(range(3)); ids = ids[:3]; ref = np.asarray(ref)[:3]
        def cut(v):
            if isinstance(v, pd.DataFrame): return v.iloc[:3].reset_index(drop=True)
            if isinstance(v, dict): return {kk: (vv if kk == "units" else cut(vv)) for kk, vv in v.items()}
            return np.asarray(v)[:3]
        F = {kk: cut(vv) for kk, vv in F.items()}
    b = L.score_batch(d, F)["raw"]
    s = np.array([L.score(d, one(F, i))["raw"] for i in range(len(ids))])
    res[d] = dict(single_vs_batch=float(np.max(np.abs(s - b))), single_vs_stored=float(np.max(np.abs(s - ref))))
    print(d, res[d], flush=True)
json.dump(res, open("/media/daikso/Tony/owl_live/refit_work/selftest_single.json", "w"), indent=1)

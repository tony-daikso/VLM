"""A+ per-unit cues (kidney R/L hydronephrosis, vertebra T8..L5 fracture) for one live job, built exactly as the
training-time chain:
  1. m4 unit tokens   = report_gen/m4/code_f/pack_features.py token layout, rebuilt from this job's files
       kidney [2 sides (right, left), 45 tokens] = organ3 kidney_<side> x 5 windows (mean; work/base/emb/<win>/)
                                                  + ru_hydronephrosis k0 (right) / k1 (left) [4 regions x 5 windows x
                                                    {mean,max}] (work/crops/hn/emb/<cid>.npz, emb [2,4,5,896])
       vert   [10 levels T8..L5, 12 tokens]      = vert15 [3 windows x {mean,max}] (work/frac/v15/emb15/<cid>.npz)
                                                  + bone3 [3 windows x {mean,max}] (work/base/emb_bones/<win>/<cid>.npz)
       mask = present flags & token != 0 (pack_features rule); unit present = any token of that unit present
  2. peer OWL unit probes (report_gen/m4/improve/unit_probe.py, full-train fit, saved by the peer as
       kidney_logistic_trainfull.pt / vertebra_mlp_trainfull.pt; copied unchanged into models/report_cues/owl_unit_probe/)
       -> P(unit positive) per present unit, NaN for absent units
  3. models/report_cues stacks (report_cues_loader.cue "kidney" / "vertebra"): logit OWL + logit Pillar p64_16 unit
       probe (+ vertebra: signed-log M4 geometry per level = geom15 loss/loss_a/loss_m/loss_p/wedge/crush/bicon/hu_body
       from mw_exp/src/geom15.py on this job's seg15 + ml_nb/zext_nb from m4ext_units.py)
-> {"kid": [right, left], "vert": [T8..L5]} (None where the unit is absent), the build_one_prompt unit_scores format.
CPU only. usage: python unit_cues.py JOB_DIR   (prints the result; cues.run() calls unit_scores(job, pil, mx))
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_live import BK, MODELS, Job  # noqa: E402

PROBE_DIR = MODELS / "report_cues" / "owl_unit_probe"
WIN5 = ["baseline", "soft_tissue_L40_W400", "liver_L60_W150", "narrow_abd_L40_W250", "bone_L400_W1800"]
WIN3 = ["baseline", "soft_tissue_L40_W400", "bone_L400_W1800"]
LEVELS = ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]
GEOM15 = BK / "mw_exp/src/geom15.py"
G15_COLS = ["loss", "loss_a", "loss_m", "loss_p", "wedge", "crush", "bicon"]   # + hu_body; ml_nb / zext_nb from m4ext


def kidney_tokens(job: Job):
    cid, b = job.cid, job.base
    tok = np.zeros((2, 45, 448), np.float16)
    msk = np.zeros((2, 45), bool)
    org = [np.load(b / "emb" / w / f"{cid}.npz") for w in WIN5]
    names = [str(x) for x in org[0]["organ_names"]]
    hn = job.work / "crops/hn/emb" / f"{cid}.npz"
    zh = np.load(hn) if hn.exists() else None
    if zh is not None and "emb" not in zh.files:
        zh = None
    for s, (side, k) in enumerate((("kidney_right", 0), ("kidney_left", 1))):
        i = names.index(side)
        for wi, z in enumerate(org):
            tok[s, wi] = z["emb"][i]
            msk[s, wi] = bool(z["organ_present"][i])
        if zh is not None:
            e = np.asarray(zh["emb"]).reshape(2, 4, 5, 2, 448)
            pres = np.atleast_1d(zh["present"]).astype(bool)
            tok[s, 5:] = e[k].reshape(-1, 448)
            msk[s, 5:] = pres[k] if pres.size == 2 else bool(pres.all())
    msk &= np.abs(tok.astype(np.float32)).sum(-1) > 0
    return tok, msk


def vert_tokens(job: Job):
    cid, b = job.cid, job.base
    tok = np.zeros((10, 12, 448), np.float16)
    msk = np.zeros((10, 12), bool)
    p = job.work / "frac/v15/emb15" / f"{cid}.npz"
    if p.exists():
        z = np.load(p)
        lv = [str(x) for x in z["levels"]]
        assert lv == LEVELS, lv
        tok[:, :6] = np.stack([z["emb"], z["emb_max"]], 2).reshape(10, 6, 448)
        msk[:, :6] = np.asarray(z["present"], bool)[:, None]
    for wi, w in enumerate(WIN3):
        q = b / "emb_bones" / w / f"{cid}.npz"
        if not q.exists():
            continue
        z = np.load(q)
        names = [str(x) for x in z["organ_names"]]
        for li, lvl in enumerate(LEVELS):
            i = names.index(lvl)
            tok[li, 6 + 2 * wi] = z["emb"][i]
            tok[li, 7 + 2 * wi] = z["emb_max"][i]
            msk[li, 6 + 2 * wi: 8 + 2 * wi] = bool(z["organ_present"][i])
    msk &= np.abs(tok.astype(np.float32)).sum(-1) > 0
    return tok, msk


_P = {}


def _probe(task):
    if task not in _P:
        import torch
        sys.path.insert(0, str(MODELS / "report_cues"))
        import report_cues_loader as RL
        man = json.loads((PROBE_DIR / "manifest.json").read_text())[task]
        m = RL.UnitMLP(man["T"], man["D"], man["nU"], man["kind"])
        m.load_state_dict(torch.load(PROBE_DIR / man["file"], map_location="cpu"))
        m.eval()
        _P[task] = m
    return _P[task]


def owl_unit_prob(task, tok, msk):
    """[nU] peer OWL unit-probe prob (unit_probe.predict), NaN where the unit has no present token."""
    import torch
    m = _probe(task)
    nU = tok.shape[0]
    with torch.no_grad():
        p = torch.sigmoid(m(torch.from_numpy(np.ascontiguousarray(tok)), torch.arange(nU).long())).numpy().astype(float)
    return np.where(msk.any(-1), p, np.nan)


def geom_levels(job: Job, mx: dict):
    """[10 levels, 10] raw M4 geometry (report_cues_loader.M4_COLS['vertebra'] order), NaN where missing."""
    import importlib.util
    import pandas as pd
    spec = importlib.util.spec_from_file_location("geom15", str(GEOM15))
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    seg = job.work / "frac/v15/seg15" / f"{job.cid}.npz"
    out = np.full((10, 10), np.nan)
    gl = {}
    if seg.exists():
        rows = G.case_levels(seg)
        if rows:
            lv = G.add_ratios(pd.DataFrame(rows))
            gl = {r["level"]: r for r in lv.to_dict("records")}
    for li, lvl in enumerate(LEVELS):
        r = gl.get(lvl, {})
        vals = [r.get(c, np.nan) for c in G15_COLS] + [mx.get(f"{lvl}_ml_nb", np.nan), mx.get(f"{lvl}_zext_nb", np.nan),
                                                        r.get("hu_body", np.nan)]
        out[li] = [np.nan if v is None else float(v) for v in vals]
    # order = M4_COLS["vertebra"]: g15_loss, g15_loss_a, g15_loss_m, g15_loss_p, g15_wedge, g15_crush, g15_bicon,
    #                              ml_nb, zext_nb, g15_hu_body
    return out


def unit_scores(job: Job, pil: dict, mx: dict, detail: dict | None = None):
    sys.path.insert(0, str(MODELS / "report_cues"))
    import report_cues_loader as RL
    assert RL.M4_COLS["vertebra"] == ["g15_" + c for c in G15_COLS] + ["ml_nb", "zext_nb", "g15_hu_body"]
    kt, km = kidney_tokens(job)
    vt, vm = vert_tokens(job)
    ok = owl_unit_prob("kidney", kt, km)
    ov = owl_unit_prob("vertebra", vt, vm)
    geo = geom_levels(job, mx)
    kid = RL.cue("kidney", {"owl": ok, "pillar": pil})
    vert = RL.cue("vertebra", {"owl": ov, "pillar": pil, "m4": geo})
    f = lambda a: [None if np.isnan(v) else float(v) for v in np.asarray(a, float)]  # noqa: E731
    if detail is not None:                     # json-safe (NaN -> null)
        detail.update(owl_kidney=f(ok), owl_vertebra=f(ov), geom=[f(r) for r in geo],
                      kidney_tokens_present=km.sum(-1).tolist(), vert_tokens_present=vm.sum(-1).tolist())
    return {"kid": f(kid), "vert": f(vert)}


if __name__ == "__main__":
    job = Job(sys.argv[1])
    z = np.load(job.work / "pillar/feats" / f"{job.cid}.npz")
    import pandas as pd
    mx = pd.read_csv(job.work / "feat/m4ext_units.csv")
    mx = mx[mx.study_id.astype(str) == job.cid].iloc[0].to_dict()
    d = {}
    print(json.dumps({"unit_scores": unit_scores(job, {k: z[k] for k in ("vec64", "vec16", "w64", "w16")}, mx, d),
                      "detail": d}))

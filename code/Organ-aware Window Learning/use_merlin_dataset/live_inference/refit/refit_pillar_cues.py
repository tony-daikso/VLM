"""Refit + save the method-4 A+ cue models (pillar/optionA optA.py + build_aplus.py) on Merlin train, then verify by
RELOADING from models/report_cues/ (report_cues_loader.py) against probe_scores_pillar.csv val rows and the optA npz.
  kidney   'st_owl_p'    = unit_stack(logit OWL peer unit prob, logit Pillar p64_16 unit probe)       (optA.cmd_units)
  vertebra 'st_owl_p_m4' = unit_stack(logit OWL, logit Pillar p64_16, signed-log M4 geometry)
  Pillar p64_16 unit probe = peer unit_probe.train_model(kind chosen in optA = mlp, seed 99) on all train units
           (run_task full-train step; train OOF inputs of the stacks are the stored optA OOF scores, exactly as optA used)
  hs_grade / asc_amount / ath_grade = build_aplus.grade_scores: nested Pillar organ LR (optA.nested) + stack_lr (C=1)
Original functions are imported from the optA/peer code (BK copies); only the full-train fitted objects are captured.
Test is never read (optA inputs are train/val only). usage: refit_pillar_cues.py fit | verify"""
import os, sys, json, numpy as np, pandas as pd, joblib, torch

BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/"
W = os.environ.get("CUES_W", BK + "pillar_optA/"); PEER = BK + "report_gen/m4/code_f/"
REF = os.environ.get("CUES_REF", BK + "report_gen/m4/improve/probe_pillar/probe_scores_pillar.csv")
OUT = os.environ.get("CUES_OUT", "/media/daikso/Tony/owl_live/models/report_cues/"); HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, W + "code")
import optA as oa  # noqa: E402
oa.W = W; oa.PEER = PEER
LEV = oa.LEVELS


def peer():
    import types
    sys.path.insert(0, PEER + "improve"); sys.path.insert(1, PEER)
    try:
        import unit_probe as up
    except Exception:                                        # m4_common may need A6000-only paths; train_model needs none
        sys.modules["m4_common"] = types.SimpleNamespace(DISEASES=oa.D14, owl_binary=None)
        import unit_probe as up
    return up


def unit_stack_fit(Zu, Y, fold, split, present, C=1.0):
    """optA.unit_stack, full-train part, returning the fitted objects (identical code)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    N, nU, p = Zu.shape
    rn, ru = np.where(present)
    Z = np.c_[Zu[rn, ru], np.eye(nU)[ru]]
    tr = split[rn] == "train"; va = split[rn] == "val"; y = Y[rn, ru]
    med = np.nanmedian(Z[tr], 0)
    miss = np.isnan(Z[:, :p]).astype(float); keep = miss[tr].std(0) > 0
    Z = np.c_[np.where(np.isnan(Z), med, Z), miss[:, keep]]
    lab = ~np.isnan(y)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(Z[tr & lab], y[tr & lab])
    out = np.full((N, nU), np.nan); out[rn[va], ru[va]] = m.predict_proba(Z[va])[:, 1]
    return dict(med=med, miss_keep=keep, model=m, C=C, p=p, nU=nU), out


def fit_units(task, pf, up, info):
    key = "kidney" if task == "kidney" else "vert"
    ids, split, fold, Y, S_owl, mask, ycase = oa.unit_inputs(key, False)
    r, have = pf.rows(ids)
    present = mask & have[:, None] & ~np.isnan(S_owl)
    z = np.load(W + f"out/{key}_unit_scores.npz", allow_pickle=True)
    assert (z["ids"] == ids).all() and (z["present"] == present).all()
    ui = json.load(open(W + f"out/{key}_unit_info.json")); kind = ui["p64_16"]["model"]; assert ui["_stack_pillar_input"] == "p64_16"
    # ---- Pillar p64_16 unit probe: run_task full-train refit (seed 99, fixed HP), torch threads as optA (--workers 6)
    torch.set_num_threads(6)
    F = oa.unit_feats(pf, r, key, "p64_16")
    rn, ru = np.where(present); yr = Y[rn, ru]; tr = split[rn] == "train"
    fit_i = np.where(tr & ~np.isnan(yr))[0]; va_i = np.where(~tr)[0]
    m = up.train_model(F[rn[fit_i], ru[fit_i]], ru[fit_i], yr[fit_i], kind, seed=99)
    pv = up.predict(m, F[rn[va_i], ru[va_i]], ru[va_i])
    d = float(np.nanmax(np.abs(pv - z["s_p64_16"][rn[va_i], ru[va_i]])))
    info[f"{task}_pillar_unit_probe_refit_vs_optA_val_maxdiff"] = d; print(task, "pillar probe val max|d| vs optA", d, flush=True)
    torch.save(dict(state=m.state_dict(), kind=kind, T=int(F.shape[2]), D=int(F.shape[3]), nU=int(F.shape[1]), seed=99,
                    tokens="[64-res composite, 16-res composite] of the unit's TS labels", unit_labels=oa.VERT if task != "kidney" else {"right": 2, "left": 3}),
               OUT + f"{task}_pillar_unit_probe.pt")
    # ---- stack: inputs exactly as optA (stored OOF scores for train rows, refit val scores for val rows)
    L = lambda k: oa.logit(np.where(present, z[f"s_{k}"], np.nan))[..., None]  # noqa: E731
    parts = [L("owl"), L("p64_16")]
    if task == "vertebra":
        Zm, prim, cols = oa.m4_unit_feats(ids, key); parts.append(Zm); info["vertebra_m4_cols"] = cols
    S, out = unit_stack_fit(np.concatenate(parts, -1), Y, fold, split, present)
    nm = "st_owl_p" if task == "kidney" else "st_owl_p_m4"
    va = split == "val"
    dd = float(np.nanmax(np.abs(out[va] - z[f"s_{nm}"][va])))
    info[f"{task}_stack_refit_vs_optA_val_maxdiff"] = dd; print(task, "stack val max|d| vs optA", dd, flush=True)
    joblib.dump(dict(S, name=nm, inputs="[logit owl, logit pillar p64_16" + (", signed-log M4 geometry]" if task == "vertebra" else "]") + " + unit one-hot + kept missing indicators"),
                OUT + f"{task}_stack.joblib")


def fit_grades(pf, info):
    import build_aplus as ba
    C = pd.read_csv(W + "in/cases.csv")
    A = pd.read_csv(W + "in/attrs.csv", low_memory=False).set_index("study_id").reindex(C.study_id).reset_index()
    r, have = pf.rows(C.study_id.values); assert have.all()
    rec = []
    orig = oa._fit_path

    def rec_fit(X, y, Cs, kind="lr"):
        sc, ms = orig(X, y, Cs, kind); rec.append((sc, ms, list(Cs))); return sc, ms
    oa._fit_path = rec_fit
    ref = pd.read_csv(REF).set_index("case_id")
    for t, d in ba.GRADES.items():
        y = A[t].values.astype(float); fold = C[f"fold_{d}"].values
        tr_all = (C.split == "train").values; va_all = (C.split == "val").values
        ow = oa.logit(C[f"owl_{d}"].values)
        rec.clear()
        pu, pinfo = oa.nested(pf.unit_X(r, d), np.where(tr_all, y, np.nan), fold, tr_all, va_all, oa.CS, "lr")
        sc, ms, Cs = rec[-1]                                         # last _fit_path call = full-train refit (val)
        Z = np.c_[ow, pu]
        if t == "hs_grade": Z = np.c_[Z, -(A["liver_hu_med"].values - A["spleen_hu_med"].values)]
        st = oa.stack_lr(Z, np.where(tr_all, y, np.nan), fold, tr_all, va_all)
        # stack_lr full-train fit captured with identical code
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        yy = np.where(tr_all, y, np.nan); trm = tr_all & ~np.isnan(yy)
        med = np.nanmedian(Z[trm], 0); Zf = np.where(np.isnan(Z), med, Z)
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Zf[trm], yy[trm])
        dd = float(np.max(np.abs(mdl.decision_function(Zf[va_all]) - st[va_all])))
        dref = float(np.nanmax(np.abs(ba.sig(st[va_all]) - ref.loc[C.study_id[va_all], t].values)))
        info[f"{t}_capture_vs_optA_stack_maxdiff"] = dd; info[f"{t}_refit_vs_probe_scores_pillar_val_maxdiff"] = dref
        info[f"{t}_pillar_C_refit"] = pinfo["C_refit"]
        print(t, "C", pinfo["C_refit"], "capture diff", dd, "vs csv", dref, flush=True)
        joblib.dump(dict(pillar_scaler=sc, pillar_coef=ms[-1][0], pillar_intercept=ms[-1][1], pillar_C=pinfo["C_refit"], pillar_C_path=Cs,
                         units=oa.UNITS[d], stack_med=med, stack_model=mdl, disease=d,
                         stack_inputs=["logit(owl calibrated prob of " + d + ")", "pillar organ LR decision"] + (["-(liver_hu_med - spleen_hu_med)"] if t == "hs_grade" else []),
                         output="sigmoid(stack decision_function) = P(moderate or worse | disease reported)"), OUT + f"{t}.joblib")
    oa._fit_path = orig


def verify(info):
    """reload ONLY from OUT via report_cues_loader and recompute every val row of probe_scores_pillar.csv."""
    sys.path.insert(0, OUT)
    import report_cues_loader as RL
    pf = oa.PF(); ref = pd.read_csv(REF); refv = ref[ref.split == "val"].set_index("case_id")
    res = {}

    def pil(r):
        rr = np.where(r >= 0, r, 0)
        return dict(vec64=pf.vec64[rr], vec16=pf.vec16[rr], w64=pf.w64[rr], w16=pf.w16[rr])
    for task, key, cols in (("kidney", "kidney", ["kid_right", "kid_left"]), ("vertebra", "vert", LEV)):
        ids, split, fold, Y, S_owl, mask, ycase = oa.unit_inputs(key, False)
        va = split == "val"; idv = ids[va]
        r, have = pf.rows(idv)
        owl = np.where(mask[va] & have[:, None], S_owl[va], np.nan)
        x = dict(owl=owl, pillar=pil(r))
        if task == "vertebra":
            A = pd.read_csv(W + "in/attrs.csv", low_memory=False).set_index("study_id").reindex(idv)
            x["m4"] = np.stack([np.stack([A[f"{lv}_{c}"].values.astype(float) for c in RL.M4_COLS["vertebra"]], -1) for lv in LEV], 1)
        sl = lambda i: {k2: ({kk: vv[i:i + 512] for kk, vv in v.items()} if isinstance(v, dict) else v[i:i + 512]) for k2, v in x.items()}  # noqa: E731
        out = np.concatenate([RL.cue_batch(task, sl(i)) for i in range(0, len(idv), 512)])
        R = refv.loc[idv, cols].values
        z = np.load(W + f"out/{key}_unit_scores.npz", allow_pickle=True)
        nm = "s_st_owl_p" if task == "kidney" else "s_st_owl_p_m4"
        for j, c in enumerate(cols):
            a, b = out[:, j], R[:, j]
            both = ~np.isnan(a) & ~np.isnan(b)
            res[c] = dict(max_abs_diff_vs_csv=float(np.max(np.abs(a[both] - b[both]))) if both.any() else None,
                          max_abs_diff_vs_optA_npz=float(np.nanmax(np.abs(a - z[nm][va][:, j]))),
                          nan_mismatch=int((np.isnan(a) != np.isnan(b)).sum()), n=int(both.sum()))
    C = pd.read_csv(W + "in/cases.csv"); A = pd.read_csv(W + "in/attrs.csv", low_memory=False).set_index("study_id").reindex(C.study_id).reset_index()
    va = (C.split == "val").values; idv = C.study_id.values[va]; r, _ = pf.rows(idv)
    for t, d in (("hs_grade", "hepatic_steatosis"), ("asc_amount", "ascites"), ("ath_grade", "atherosclerosis")):
        outs = []
        for i in range(0, len(idv), 512):
            s = slice(i, i + 512); P = pil(r[s])
            x = dict(owl=C[f"owl_{d}"].values[va][s], pillar=P)
            if t == "hs_grade": x.update(liver_hu_med=A.liver_hu_med.values[va][s], spleen_hu_med=A.spleen_hu_med.values[va][s])
            outs.append(RL.cue_batch(t, x))
        a = np.concatenate(outs); b = refv.loc[idv, t].values
        both = ~np.isnan(a) & ~np.isnan(b)
        res[t] = dict(max_abs_diff_vs_csv=float(np.max(np.abs(a[both] - b[both]))), nan_mismatch=int((np.isnan(a) != np.isnan(b)).sum()), n=int(both.sum()))
    return res


SMALL_LABELS = [1, 5, 18, 20, 21, 52, 65, 66]          # every TS label used by the 3 grade cues (optA.UNITS)


class PFSmall(oa.PF):
    """optA.PF restricted to the grade-cue labels (same ids/order, same comp arithmetic) for the ARM (Spark) refit."""
    def __init__(self, f):
        z = np.load(f); self.ids = z["ids"]; self.idx = {c: i for i, c in enumerate(self.ids)}
        self.vec64, self.w64 = z["vec64"], z["w64"]; self.map = {lb: i for i, lb in enumerate(z["labels"])}

    def comp(self, r, labels, res="64"):
        assert res == "64"
        rr = np.where(r >= 0, r, 0)
        num = np.zeros((len(r), 384), np.float32); den = np.zeros(len(r), np.float32)
        for lb in labels:
            w = self.w64[rr, self.map[lb]].astype(np.float32)
            num += w[:, None] * self.vec64[rr, self.map[lb]].astype(np.float32); den += w
        out = np.where(den[:, None] > 0, num / np.maximum(den, 1e-9)[:, None], 0)
        out[r < 0] = 0
        return out.astype(np.float32), den


def make_small(f):
    pf = oa.PF(); L = SMALL_LABELS
    np.savez(f, ids=pf.ids, vec64=pf.vec64[:, L], w64=pf.w64[:, L], labels=np.array(L)); print("small", f, pf.vec64[:, L].shape)


def main(cmd):
    os.makedirs(OUT, exist_ok=True)
    import shutil; shutil.copy(os.path.join(HERE, "report_cues_loader.py"), OUT + "report_cues_loader.py")
    info_f = OUT + "refit_info.json"
    info = json.load(open(info_f)) if os.path.exists(info_f) else {}
    if cmd == "make_small":
        make_small(sys.argv[2]); return
    if cmd == "fit_grades_small":                       # ARM refit of the grade cues only (pf = PFSmall)
        fit_grades(PFSmall(sys.argv[2]), info); json.dump(info, open(info_f, "w"), indent=1); return
    if cmd == "fit":
        pf = oa.PF(); up = peer()
        fit_units("kidney", pf, up, info); json.dump(info, open(info_f, "w"), indent=1)
        fit_units("vertebra", pf, up, info); json.dump(info, open(info_f, "w"), indent=1)
        fit_grades(pf, info); json.dump(info, open(info_f, "w"), indent=1)
    else:
        res = verify(info)
        man = dict(
            kind="report_cues (method-4 A+ T_unit_gt_pil prompt cues)",
            source="pillar/optionA optA.py (cmd_units, nested, stack_lr) + build_aplus.py; refit_pillar_cues.py",
            components={
                "kidney": dict(files=["kidney_pillar_unit_probe.pt", "kidney_stack.joblib"], output_columns=["kid_right", "kid_left"],
                               inputs=dict(owl="peer OWL kidney unit probe prob [right, left] = report_gen/m4/improve/probe/kidney_logistic_trainfull.pt on organ3 kidney_<side> x5 + ru_hydronephrosis k0/k1 x40 tokens (meta.npz); NaN = unit absent",
                                           pillar="Pillar-0 per-case vec64/vec16 [118,384] + w64/w16 [118] (pillar/extract.py -> pack_feats keys); kidney right = TS label 2, left = 3")),
                "vertebra": dict(files=["vertebra_pillar_unit_probe.pt", "vertebra_stack.joblib"], output_columns=LEV,
                                 inputs=dict(owl="peer OWL vertebra unit probe prob [T8..L5] = vertebra_mlp_trainfull.pt on vert15 x6 + bone3 x6 tokens; NaN = absent",
                                             pillar="same Pillar arrays; level -> TS label " + json.dumps(oa.VERT),
                                             m4="[10 levels, 10] raw geometry per level, columns " + json.dumps(info.get("vertebra_m4_cols")) + " (attrs '<level>_<col>', m4ext geom15); loader applies sign*log1p|x|, NaN allowed")),
                **{t: dict(files=[f"{t}.joblib"], output_columns=[t],
                           inputs=dict(owl=f"calibrated production prob of {d} (Platt calib.json; optA used scores_trval_prob_complete)",
                                       pillar="Pillar vec64/w64 composites of TS label groups " + json.dumps(oa.UNITS[d]),
                                       **({"hu": "liver_hu_med, spleen_hu_med (bd_hu / measure_trval)"} if t == "hs_grade" else {})))
                   for t, d in (("hs_grade", "hepatic_steatosis"), ("asc_amount", "ascites"), ("ath_grade", "atherosclerosis"))}},
            loader="report_cues_loader.py: cue(name, inputs) -> prob; cue_batch for arrays",
            thresholds_note="cue display thresholds stay in report_gen/m4/improve/probe_pillar/unit_cue_pillar.json (kid .29, vert .24, hs .32, asc .37, ath .45)",
            refit_info=info, val_reproduction=res,
            val_pass=bool(all((v.get("max_abs_diff_vs_csv") or 0) < 1e-4 and v["nan_mismatch"] == 0 for v in res.values())),
            note_csv_rounding="probe_scores_pillar.csv stores 5 decimals (rounding error up to 5e-6)")
        json.dump(man, open(OUT + "manifest.json", "w"), indent=1, ensure_ascii=False)
        print(json.dumps(res, indent=1)); print("val_pass", man["val_pass"])


if __name__ == "__main__":
    main(sys.argv[1])

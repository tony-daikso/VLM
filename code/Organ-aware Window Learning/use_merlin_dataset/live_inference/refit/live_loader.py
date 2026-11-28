"""OWL live loader: score(disease, features) -> calibrated probability, using ONLY files under MODELS (default: the
directory of this file's sibling models/, or $OWL_LIVE_MODELS). Every component was refit on Merlin train with the
original scripts, saved to disk and val-reproduced from disk (see models/<disease>/manifest.json).

features (one study; arrays without the batch dimension) — see models/MANIFEST.md for the full spec:
  units : dict(E=[29,5,448] float16/32, P=[29] bool, units=[29 names])  OWL TS297 main+bone unit matrix row
  feat  : dict{column: float}                                              handcrafted feature-script columns (union)
  crop  : dict{code: dict(emb=[K,R,W,D], present=[K], region_vox=[K,R])}  region-unit crop embeddings (hn fa asc ath gs)
  rlq   : dict(emb=[4,W,896], present=bool, region_vox=[4])               appendicitis RLQ crop embedding
  porta : dict(...)  biliary BD5 porta crop (see MANIFEST) ; v15 : osteopenia L1-L4 1.5 mm emb ; gs5 : gallbladder gs5 crop
  gs15  : dict(emb=[1,5,6,896] f16, present=[1], region_vox=[1,5], ft=float logit (NaN if absent))  gallstones gs15_ft
score_batch(disease, F) takes the same keys with a leading batch dimension (feat = DataFrame); used for val checks."""
import os, sys, json, numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("OWL_LIVE_MODELS", HERE if os.path.exists(os.path.join(HERE, "MANIFEST.md")) else "/media/daikso/Tony/owl_live/models")
sys.path.insert(0, os.path.join(MODELS, "lib"))
from probe import Probe          # noqa: E402  (verbatim copy of mw_exp/src/probe.py)
import ib_core                   # noqa: E402  (verbatim copy; needed to unpickle Prep)

UNITS29 = ["liver", "spleen", "pancreas", "kidney_left", "kidney_right", "gallbladder", "stomach", "adrenal", "aorta",
           "small_bowel", "colon", "lumbar_spine", "T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5",
           "ribs_left", "ribs_right", "sacrum", "hip_left", "hip_right", "femur_left", "femur_right"]
MAIN12 = UNITS29[:12]
_CACHE = {}


def _load(path):
    p = os.path.join(MODELS, path)
    if p not in _CACHE:
        if p.endswith(".pt"): _CACHE[p] = torch.load(p, map_location="cpu", weights_only=False)
        elif p.endswith(".joblib"):
            import joblib; _CACHE[p] = joblib.load(p)
        elif p.endswith(".json"): _CACHE[p] = json.load(open(p))
    return _CACHE[p]


def _probe_forward(H, X, P, out_idx=0, chunk=4096):
    """mean over seeds of Probe(...)(X, P)[:, out_idx] (exactly as the training scripts predict val)."""
    outs = []
    for st in H["states"]:
        m = Probe(*H["ctor"][1], **H["ctor"][2]); m.load_state_dict(st); m.eval()
        with torch.no_grad():
            o = torch.cat([m(X[i:i + chunk], P[i:i + chunk]) for i in range(0, len(X), chunk)])
        outs.append(o[:, out_idx].float().numpy() if np.ndim(out_idx) == 0 else o.float().numpy())
    return np.mean(outs, 0)


# ---------------------------------------------------------------- tier-A unit-matrix heads (analysis *_oof.py recipes)
# std: pooled = one (mu, sd) for all listed units (stats[0]); per_unit = stats[i] for unit i
HEADS = {
    "hs__E3_late": dict(units=["liver"], std="pooled", out=0),
    "hs_cd__E3_late_concat_diff": dict(units=["liver", "spleen"], std="pooled", view="concat_diff", out=0),
    "sp__E3_late": dict(units=["spleen"], std="pooled", out=0),
    "hn__E3_late": dict(units=["kidney_left", "kidney_right"], std="pooled", out=0),
    "hn__E3_late_max": dict(units=["kidney_left", "kidney_right"], std="pooled", out=0),
    "asc__E3_late": dict(units=MAIN12, std="pooled", out=0),
    "asc__E3_late_all12": dict(units=MAIN12, std="pooled", out=0),
    "sbo__E3_late": dict(units=["small_bowel", "colon", "stomach"], std="per_unit", sub=[0, 1], out=0),
    "sbo__E3_late_st": dict(units=["small_bowel", "colon", "stomach"], std="per_unit", sub=[0, 1, 2], out=0),
    **{f"op__{h}": dict(units=["lumbar_spine", "L1"], std="per_unit", sub=[0], out=0)
       for h in ("E3_late", "E0", "E1_soft_tissue", "E1_liver", "E1_narrow_abd", "E1_bone")},
    "aaa__E3_late": dict(units=["aorta"], std="pooled", out=1),
    "ath__E3_late": dict(units=["aorta"], std="pooled", out=0),
    "ag__E3_late": dict(units=["gallbladder"], std="pooled", out=1),          # y_chole (absent GB); out 0 = y_gs
    "gs__E3_late": dict(units=["gallbladder"], std="pooled", out=0),
    "fa__E3_late": dict(units=["small_bowel", "colon", "stomach"], std="per_unit", out=0),
    "bd__E0": dict(units=MAIN12, std="pooled", view="mean", vunits=["liver", "pancreas"], out=0),
    "bd__E3_late": dict(units=MAIN12, std="pooled", view="mean", vunits=["liver", "pancreas"], out=0),
    "bd__E3late_cat_+gb_duod": dict(units=MAIN12, std="pooled", view="cat", vunits=["liver", "pancreas", "gallbladder", "small_bowel"], out=0),
}


def unit_head(path, key, U):
    """U = dict(E [N,29,W,D], P [N,29], units). Returns [N] head logits."""
    H = _load(path); r = HEADS[key]
    names = [str(u) for u in U.get("units", UNITS29)]
    idx = [names.index(u) for u in r["units"]]
    E = torch.from_numpy(np.asarray(U["E"])[:, idx].astype(np.float16).astype(np.float32))
    P = torch.from_numpy(np.asarray(U["P"])[:, idx].astype(np.float32))
    st = H["stats"]
    if r["std"] == "pooled":
        mu, sd = st[0]["mu"], st[0]["sd"]
        E = ((E - mu) / sd) * (P[..., None, None] > 0)
    else:
        for u in range(len(idx)):
            mu, sd = st[u]["mu"], st[u]["sd"]
            E[:, u] = ((E[:, u] - mu) / sd) * (P[:, u, None, None] > 0)
    v = r.get("view")
    if v == "concat_diff":
        E = torch.cat([E[:, 0], E[:, 0] - E[:, 1]], -1)[:, None]; P = P[:, :1]
    elif v in ("mean", "cat"):
        vi = [r["units"].index(u) for u in r["vunits"]]
        if v == "mean":
            E, P = E[:, vi], P[:, vi]
        else:
            E = E[:, vi].permute(0, 2, 1, 3).reshape(E.shape[0], 1, E.shape[2], -1); P = P[:, vi].max(1, keepdim=True).values
    if "sub" in r:
        E, P = E[:, r["sub"]], P[:, r["sub"]]
    return _probe_forward(H, E, P, r["out"])


# ---------------------------------------------------------------- integrated_best stacks (ib_stack.derive, ib_apply rules)
IB_DERIVE = {"hydronephrosis": dict(lr_pairs=True), "hepatic_steatosis": dict(derive="steatosis")}


def ib_derive(F, fd):
    c = IB_DERIVE.get(fd, {}); F = F.copy(); cols = [x for x in F.columns if x != "study_id"]
    if c.get("lr_pairs"):
        for x in [x for x in cols if x.startswith("l_") and "r_" + x[2:] in cols]:
            a, b = F[x], F["r_" + x[2:]]; F["max_" + x[2:]] = np.fmax(a, b); F["min_" + x[2:]] = np.fmin(a, b); F["ad_" + x[2:]] = (a - b).abs()
    if c.get("derive") == "steatosis":
        F["L_minus_S"] = F.liver_p50 - F.spleen_med; F["L_over_S"] = F.liver_p50 / F.spleen_med.where(F.spleen_med.abs() > 1)
        F["L_minus_aorta"] = F.liver_p50 - F.aorta_med; F["L_minus_portal"] = F.liver_p50 - F.portal_med
    return F


def ib_stack_score(path, fd, heads_df, feat_df):
    """heads_df / feat_df: DataFrames aligned by row (same order)."""
    M = _load(path)
    F = ib_derive(feat_df.reset_index(drop=True), fd)
    X = pd.concat([heads_df.reset_index(drop=True), F[[c for c in F.columns if c not in heads_df.columns]]], axis=1)
    for c in M["cols"]:
        if c not in X: X[c] = np.nan                     # missing feature -> Prep median (as ib_apply would after merge)
    return ib_core.score(M["model"], M["prep"].transform(X[M["cols"]]).values)


# ---------------------------------------------------------------- crop / region-unit heads
def _np_std(X, Pr, stats, ncall_shape=None):
    """ru_probe/nu_probe standardize(): numpy float32, per (u, r) captured stats; regions without stats stay 0."""
    out = np.zeros(X.shape, np.float32)
    for st in stats:
        u, r = st["tag"]["u"], st["tag"]["r"]
        x = X[:, u, r].astype(np.float32); mu, sd = st["mu"].numpy(), st["sd"].numpy()
        out[:, u, r] = ((x - mu) / sd) * (Pr[:, u, r] > 0)[:, None, None]
    return out


RU_MAIN = {"hn": ["kidney_right", "kidney_left"], "fa": ["small_bowel", "colon", "stomach"], "asc": ["liver", "spleen"],
           "gs": ["gallbladder", "liver"], "ath": ["aorta"]}


def ru_head(path, code, F):
    """region-unit head (Exp M ru_probe.py / Exp N nu_probe.py). F['crop'][code] = dict(emb [N,K,R,W,896] f16,
    present [N,K] bool, region_vox [N,K,R]); main organ units from F['units']."""
    H = _load(path); h = H["head"]; C = F["crop"][code]
    EP = np.asarray(C["emb"]).astype(np.float16); N, K, Rn, W, D = EP.shape
    RP = ((np.asarray(C["region_vox"]) > 0) & np.asarray(C["present"], bool)[:, :, None]).astype(np.float32)
    st = H["stats"]; shp0 = st[0]["tag"]["X_shape"]
    s_crop = [x for x in st if x["tag"]["X_shape"] == shp0]; s_main = [x for x in st if x["tag"]["X_shape"] != shp0]
    Us = _np_std(EP, RP, s_crop)
    names = [str(u) for u in F["units"].get("units", UNITS29)]; ui = [names.index(u) for u in RU_MAIN[code]]
    Mo = np.asarray(F["units"]["E"])[:, ui].astype(np.float16).astype(np.float32); Mp = np.asarray(F["units"]["P"])[:, ui].astype(np.float32)
    Ms = _np_std(Mo[:, :, None], Mp[:, :, None], s_main)[:, :, 0]
    if Ms.shape[2] < W:
        Ms = np.concatenate([Ms, np.zeros((N, Ms.shape[1], W - Ms.shape[2], Ms.shape[3]), np.float32)], 2)
    org = "org" in h
    if code == "hn":
        X = Us.transpose(0, 1, 3, 2, 4).reshape(N, K, W, Rn * D); P = (RP.max(2) > 0).astype(np.float32)
        if org: X = np.concatenate([X, Ms], 3); P = np.maximum(P, Mp)
    else:
        X = Us.transpose(0, 3, 1, 2, 4).reshape(N, W, K * Rn * D); P = (RP.max((1, 2)) > 0).astype(np.float32)
        if org: X = np.concatenate([X, Ms.transpose(0, 2, 1, 3).reshape(N, W, -1)], 2); P = np.maximum(P, Mp.max(1))
        X, P = X[:, None], P[:, None]
        if h in ("U_std5", "U_noair"): X = np.ascontiguousarray(X[:, :, :5])
    return _probe_forward(H, torch.from_numpy(np.ascontiguousarray(X)), torch.from_numpy(P), 0, chunk=512)


def _t_std(X, Pm, stats):
    """rlq_probe / bd5_probe standardize(): torch, per-unit captured stats."""
    X = torch.as_tensor(X); Pm = torch.as_tensor(Pm); out = torch.zeros_like(X)
    for u, st in enumerate(stats):
        out[:, u] = ((X[:, u] - st["mu"]) / st["sd"]) * (Pm[:, u, None, None] > 0)
    return out, Pm


def _cat_view(parts):
    N, W = parts[0][0].shape[0], parts[0][0].shape[2]
    X = torch.cat([x.permute(0, 2, 1, 3).reshape(N, W, -1) for x, _ in parts], 2)[:, None]
    Pm = torch.cat([p for _, p in parts], 1).max(1, keepdim=True).values
    return X, Pm


def _crop_arrays(C, nreg):
    pres = np.asarray(C["present"], bool).reshape(-1)
    EP = np.where(pres[:, None, None, None], np.asarray(C["emb"]).astype(np.float32), 0).astype(np.float32)
    PP = np.where(pres[:, None], (np.asarray(C["region_vox"]) > 0).astype(np.float32), 0).astype(np.float32)
    return EP, PP


def rlq_head(path, F):
    """appendicitis_rlq_unit rlq_probe.py: main [colon, small_bowel] + 4 RLQ regions. F['rlq'] = dict(emb [N,4,W,896],
    present [N], region_vox [N,4])."""
    H = _load(path); v = H["head"].split("__")[1]; st = H["stats"]
    names = [str(u) for u in F["units"].get("units", UNITS29)]; ui = [names.index("colon"), names.index("small_bowel")]
    E = np.asarray(F["units"]["E"])[:, ui].astype(np.float16).astype(np.float32); P = np.asarray(F["units"]["P"])[:, ui].astype(np.float32)
    Em, Pm = _t_std(torch.from_numpy(E), torch.from_numpy(P), st[:2])
    EP, PP = _crop_arrays(F["rlq"], 4); Ep, Pp = _t_std(torch.from_numpy(EP), torch.from_numpy(PP), st[2:6])
    parts = {"E3_late": [(Em[:, 1:2], Pm[:, 1:2])], "E3cs": [(Em, Pm)], "U_rlq_cs": [(Em, Pm), (Ep, Pp)]}[v]
    X, Pv = _cat_view(parts)
    return _probe_forward(H, X, Pv, 0)


def bd5_head(path, F):
    """biliary bd5_probe.py: main [liver, pancreas, gallbladder, small_bowel] + 4 porta regions. F['porta'] like rlq."""
    H = _load(path); v = H["head"]; st = H["stats"]
    names = [str(u) for u in F["units"].get("units", UNITS29)]; ui = [names.index(u) for u in ("liver", "pancreas", "gallbladder", "small_bowel")]
    E = np.asarray(F["units"]["E"])[:, ui].astype(np.float16).astype(np.float32); P = np.asarray(F["units"]["P"])[:, ui].astype(np.float32)
    Em, Pm = _t_std(torch.from_numpy(E), torch.from_numpy(P), st[:4])
    EP, PP = _crop_arrays(F["porta"], 4); Ep, Pp = _t_std(torch.from_numpy(EP), torch.from_numpy(PP), st[4:8])
    X, Pv = _cat_view([(Ep, Pp)] if v == "P5_porta" else [(Em, Pm), (Ep, Pp)])
    return _probe_forward(H, X, Pv, 0)


def gbx_head(path, F):
    """gallstones_improve gs5_probe.py: GB crop [3 regions, 5 windows, 896]. F['gs5'] like rlq (region_vox [N,3])."""
    H = _load(path); v = H["head"]; st = H["stats"]
    EP, PP = _crop_arrays(F["gs5"], 3)
    X = torch.from_numpy(EP); Pm = torch.from_numpy(PP)
    for u in range(3):
        X[:, u] = ((X[:, u] - st[u]["mu"]) / st[u]["sd"]) * (Pm[:, u, None, None] > 0)
    us = {"gbx_r0": [0], "gbx_r1": [1], "gbx_cat": [0, 1, 2]}[v]
    V = torch.cat([X[:, u] for u in us], 2)[:, None]; Pv = Pm[:, us].max(1, keepdim=True).values
    return _probe_forward(H, V, Pv, 0)


def g3b_head(path, F, g1_vox):
    """gs3b_oof.py g3b_livfb: GB unit, liver embedding (liver stats) in the GB slot when GB missing (P=0 or g1_vox<100)
    + indicator dim. g1_vox = gs1_feat3mm g1_vox (NaN -> 0)."""
    H = _load(path); st = H["stats"]
    names = [str(u) for u in F["units"].get("units", UNITS29)]; ui = [names.index("gallbladder"), names.index("liver")]
    E = torch.from_numpy(np.asarray(F["units"]["E"])[:, ui].astype(np.float16).astype(np.float32))
    P = torch.from_numpy(np.asarray(F["units"]["P"])[:, ui].astype(np.float32))
    for u in range(2):
        E[:, u] = ((E[:, u] - st[u]["mu"]) / st[u]["sd"]) * (P[:, u, None, None] > 0)
    gbv = np.nan_to_num(np.asarray(g1_vox, float), nan=0.0)
    miss = torch.from_numpy((P[:, 0].numpy() == 0) | (gbv < 100))
    Xa = E[:, :1].clone(); Pa = P[:, :1].clone(); use_l = miss & (P[:, 1] > 0)
    Xa[use_l, 0] = E[use_l, 1]; Pa[use_l, 0] = 1.0
    ind = use_l.float()[:, None, None, None].expand(-1, 1, Xa.shape[2], 1)
    return _probe_forward(H, torch.cat([Xa, ind], 3), Pa, 0)


def v15_score(path, F):
    """osteopenia_v15 ov_run.py v15_LR_levelcat. F['v15'] = dict(E [N,4,3,448] f16 mean-pooled L1-L4 (baseline|soft|bone),
    P [N,4] bool)."""
    M = _load(path)
    E = np.asarray(F["v15"]["E"]).astype(np.float16).astype(np.float32).reshape(-1, 4, 3 * 448); P = np.asarray(F["v15"]["P"], bool)
    X = ((E - M["std_mu"]) / M["std_sd"]) * P[..., None]
    return M["model"].decision_function(X.reshape(len(X), -1))


# ---------------------------------------------------------------- disease registry (filled per disease, see manifest.json)
def _manifest(d):
    return _load(f"{d}/manifest.json")


def tierA(disease, F):
    man = _manifest(disease); hd = {}
    for h in man["heads"]:
        hd[h["column"]] = unit_head(h["file"], h["key"], F["units"])
    H = pd.DataFrame(hd)
    feat = F["feat"] if isinstance(F["feat"], pd.DataFrame) else pd.DataFrame(F["feat"])
    return ib_stack_score(man["stack"]["file"], disease, H, feat), H


def _feat(F):
    return F["feat"].reset_index(drop=True) if isinstance(F["feat"], pd.DataFrame) else pd.DataFrame(F["feat"])


# region-unit diseases: REF (integrated_best columns: unit-matrix heads + ib features) + ru_ unit heads (+ HU) -> stack.joblib
REGION = {"hydronephrosis": ("hn", {"E3_late": "hn__E3_late", "E3_late_max": "hn__E3_late_max"}),
          "atherosclerosis": ("ath", {"E3_late": "ath__E3_late"}),
          "ascites": ("asc", {"E3_late": "asc__E3_late", "E3_late_all12": "asc__E3_late_all12"}),
          "free_air": ("fa", {"E3_late": "fa__E3_late"})}


def region(disease, F):
    code, ref_heads = REGION[disease]; M = _load(f"{disease}/stack.joblib")
    hd = {}
    for col, key in ref_heads.items():
        if col in M["cols"]: hd[col] = unit_head(f"{disease}/heads/{key}.pt", key, F["units"])
    for c in M["unit_heads"]:
        if c in M["cols"]: hd[c] = ru_head(f"{disease}/heads/{code}__{c[3:]}.pt", code, F)
    H = pd.DataFrame(hd); feat = ib_derive(_feat(F), disease)
    X = pd.concat([H, feat[[c for c in feat.columns if c not in H.columns]]], axis=1)
    for c in M["cols"]:
        if c not in X: X[c] = np.nan
    for h in M["unit_heads"]:
        if h in M["cols"]: X[h] = X[h].fillna(M["unit_fill"][h])
    for h in M["hu_cols"]:
        v = X[h].astype(float)
        X[h] = (np.log1p(v.clip(lower=0)) if h.endswith(("_n300", "_n130")) else v).fillna(M["unit_fill"][h])
    return ib_core.score(M["model"], M["prep"].transform(X[M["cols"]]).values), H


def appendicitis(F):
    M = _load("appendicitis/stack_appendicitis.joblib")
    H = pd.DataFrame({f"y_ap__{v}": rlq_head(f"appendicitis/heads/rlq__y_ap__{v}.pt", F) for v in ("E3_late", "E3cs", "U_rlq_cs")})
    feat = _feat(F); X = pd.concat([H, feat[[c for c in M["cols"] if c not in H.columns]]], axis=1)
    return M["model"].decision_function(X[M["cols"]].astype(float).fillna(M["median"])), H


def gallstones_N_U(F):
    """Exp N N_U (region_units/gallstones/stack/stack_N_U.joblib). feat must hold gs_hu columns, absent_gb feature columns
    prefixed 'ag_' (gb_vox dropped from the ag set, the hu gb_vox is used), gs1_feat g1_* columns."""
    import gs_feats
    M = _load("gallstones/N_U/stack_N_U.joblib"); feat = _feat(F)
    H = pd.DataFrame({
        "chole_logit": unit_head("gallstones/N_U/heads/ag__E3_late.pt", "ag__E3_late", F["units"]),
        "E3_late": unit_head("gallstones/N_U/heads/gs__E3_late.pt", "gs__E3_late", F["units"]),
        "g3b_livfb": g3b_head("gallstones/N_U/heads/g3b__g3b_livfb.pt", F, feat["g1_vox"].values if "g1_vox" in feat else np.full(len(feat), np.nan)),
        **{c: gbx_head(f"gallstones/N_U/heads/gbx__{c}.pt", F) for c in ("gbx_r0", "gbx_r1", "gbx_cat")},
        "gbn_U": ru_head("gallstones/N_U/heads/gs__U.pt", "gs", F)})
    d = pd.concat([feat[[c for c in feat.columns if c not in H.columns]], H], axis=1)
    X = gs_feats.feats(d, M["sets"])[M["columns"]].fillna(M["medians"])
    return gs_feats.score(M["model"], X.values), H


_GS15 = {}


def _gs15_scorer():
    """models/gallstones/score_case.py Scorer on CPU without the FT encoders (the FT logit arrives precomputed in F['gs15']['ft'],
    GPU, from live_features.gs15_unit / score_case.py ft)."""
    if "sc" not in _GS15:
        import importlib.util
        spec = importlib.util.spec_from_file_location("gs15_score_case", os.path.join(MODELS, "gallstones", "score_case.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        _GS15["sc"] = mod.Scorer(os.path.join(MODELS, "gallstones"), device="cpu", load_ft=False)
    return _GS15["sc"]


def gallstones(F):
    """膽結石 production = gs15_ft full-train L2_h15cnn: LR on [Exp N N_U score, h15_U, h15_U_org, h15_U_gb3 (gs15 frozen-
    encoder probe heads, mean of 2 final seeds), cnn (gs15 FT encoder logit, mean of 2 final seeds)]; NaN -> train median."""
    nu, Hn = gallstones_N_U(F)
    sc = _gs15_scorer(); G = F["gs15"]
    names = [str(u) for u in F["units"].get("units", UNITS29)]; ui = [names.index("gallbladder"), names.index("liver")]
    mE = np.asarray(F["units"]["E"])[:, ui].astype(np.float32); mP = np.asarray(F["units"]["P"])[:, ui].astype(np.float32)
    h = sc.probe_scores(G["emb"], G["present"], G["region_vox"], mE, mP)
    ok = np.asarray(G.get("emb_ok", np.ones(len(mE), bool)), bool).reshape(-1)
    for k in h: h[k] = np.where(ok, h[k], np.nan)
    ft = np.asarray(G["ft"], float).reshape(-1)
    s = sc.combine(np.asarray(nu, float), h, ft)
    H = Hn.copy(); H["nu_off"] = np.asarray(nu, float)
    for k in ("U", "U_org", "U_gb3"): H[f"h15_{k}"] = h[k]
    H["cnn"] = ft
    return s, H


def biliary(F):
    M = _load("biliary_ductal_dilation/stack_bd5.joblib")
    H = pd.DataFrame({
        "E3late_cat_+gb_duod": unit_head("biliary_ductal_dilation/heads/bd__E3late_cat_+gb_duod.pt", "bd__E3late_cat_+gb_duod", F["units"]),
        "E3_late": unit_head("biliary_ductal_dilation/heads/bd__E3_late.pt", "bd__E3_late", F["units"]),
        "E0": unit_head("biliary_ductal_dilation/heads/bd__E0.pt", "bd__E0", F["units"]),
        "P5_porta": bd5_head("biliary_ductal_dilation/heads/bd5__P5_porta.pt", F),
        "P5_cat4_porta": bd5_head("biliary_ductal_dilation/heads/bd5__P5_cat4_porta.pt", F)})
    feat = _feat(F); X = pd.concat([H, feat[[c for c in feat.columns if c not in H.columns]]], axis=1)
    for c in M["cols"]:
        if c not in X: X[c] = np.nan
    X = X[M["cols"]].copy().astype(float)                      # bd_stack.prep (verbatim rule)
    for c in X.columns:
        if c.endswith(("_n", "_vox", "_maxcc", "_ncc", "_ml", "_vol", "_skel", "_branch", "_ends")) or "maxcc" in c:
            X[c] = np.log1p(X[c].clip(lower=0))
    miss = X.isna().any(axis=1).astype(float)
    X = X.fillna(M["med"]).assign(miss_any=miss)[M["Xcols"]]
    m = M["model"]
    return (m.decision_function(X) if hasattr(m, "decision_function") else m.predict_proba(X)[:, 1]), H


OP_WIN = ["E3_late", "E0", "E1_soft_tissue", "E1_liver", "E1_narrow_abd", "E1_bone"]


def osteopenia(F):
    S = _load("osteopenia/stack_5win_v15.joblib")
    H = pd.DataFrame({c: unit_head(f"osteopenia/heads/op__{c}.pt", f"op__{c}", F["units"]) for c in OP_WIN})
    H["v15_LR_levelcat"] = v15_score("osteopenia/v15_lr_levelcat.joblib", F)
    return ib_core.score(S["model"], S["prep"].transform(H[S["cols"]]).values), H


SCORERS = {**{d: (lambda F, d=d: region(d, F)) for d in REGION}, "appendicitis": appendicitis, "biliary_ductal_dilation": biliary,
           "osteopenia": osteopenia, "gallstones_N_U": gallstones_N_U, "gallstones": gallstones}   # disease -> fn(F) -> (raw score array, heads DataFrame)


def raw_batch(disease, F):
    fn = SCORERS.get(disease)
    if fn is None:
        if _manifest(disease)["kind"] == "tierA": return tierA(disease, F)
        raise KeyError(disease)
    return fn(F)


def calibrate(disease, s):
    cal = _load("calib.json")
    if os.path.exists(os.path.join(MODELS, disease, "calib.json")):     # model-dir Platt wins (gallstones -> gs15_ft)
        cal = {disease: _load(f"{disease}/calib.json")}
    if disease not in cal: return np.full(np.shape(s), np.nan)      # e.g. gallstones_N_U (component of gs15_ft, not calibrated)
    c = cal[disease]
    return 1.0 / (1.0 + np.exp(-(c["a"] * np.asarray(s, float) + c["b"])))


def score_batch(disease, F):
    s, H = raw_batch(disease, F)
    return dict(raw=np.asarray(s, float), prob=calibrate(disease, s), heads=H)


def _add_batch(v, key=None):
    """recursively add a leading batch dim of 1 (nested dicts such as crop={code: {...}} supported; name lists untouched)."""
    if isinstance(v, dict):
        return {k: _add_batch(x, k) for k, x in v.items()}
    if key == "units" and isinstance(v, (list, tuple)) and v and isinstance(v[0], str):
        return list(v)
    return np.asarray(v)[None]


def _batch1(f):
    out = {}
    for k, v in f.items():
        if k == "feat": out[k] = v.reset_index(drop=True) if isinstance(v, pd.DataFrame) else pd.DataFrame([v])
        else: out[k] = _add_batch(v)
    return out


def score(disease, features):
    """single study -> dict(prob=float, raw=float, heads={col: float})"""
    r = score_batch(disease, _batch1(features))
    return dict(prob=float(r["prob"][0]), raw=float(r["raw"][0]), heads={c: float(r["heads"][c].iloc[0]) for c in r["heads"].columns})

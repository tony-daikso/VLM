"""Single-case / batch scorer for the 膽結石 production model (gs15_ft full-train, L2_h15cnn), loading ONLY saved files from
MODELS (= /media/daikso/Tony/owl_live/models/gallstones).  Inputs per case:
  hu64   int16 [64,64,64]  central 64^3 of the gs15 96^3 x 1.5 mm crop (gs15_crop.py -> crops/<id>.npz 'hu'[0])
  gb64   uint8 [64,64,64]  GB-dilated-3mm region r0 of the same crop ('regions' bits [0,0])
  emb    float16 [K=1,R=5,W=6,896], present [K], region_vox [K,R]   (gs15_extract.py -> emb/<id>.npz)
  mainE  float [2,Wm=5,448], mainP [2]  main OWL TS units gallbladder, liver (as in region_units/probe_inputs/main_gs.npz)
  nu     float  Exp N N_U score (region_units/gallstones/stack/stack_N_U.joblib; a separate production component)
Output: logit (LR decision function), and flag logit > thr_spec90_trainoof.
Also: python score_case.py verify WORK MODELS -> recompute all val scores from saved models and compare with the pipeline.
      python score_case.py ft CROP_NPZ OUT_JSON [MODELS] -> FT logit of one gs15 96^3 crop (GPU; used by the live driver).
Live loader (models/live_loader.py 'gallstones'): Scorer(MODELS, device="cpu", load_ft=False) for the probe heads + L2."""
import sys, os, glob, json, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, joblib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SRC = os.environ.get("OWL_SRC", "/media/daikso/Tony/OWL/mw_exp/src")


class FTNet(nn.Module):
    def __init__(s, encoder, NW, head_in):
        super().__init__(); s.enc = encoder; s.NW = NW; s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(head_in, 1))
    def forward(s, x, g):
        B = g.shape[0]; out = []; h = x
        for i, st in enumerate(s.enc.stages):
            h = st(h)
            if i >= 3: out.append(h)
        f3, f4 = out
        g3 = F.adaptive_max_pool3d(g, f3.shape[2:]).repeat_interleave(s.NW, 0)
        gm = (f3 * g3).sum((2, 3, 4)) / g3.sum((2, 3, 4)).clamp(min=1)
        v = torch.cat([f3.mean((2, 3, 4)), f3.amax((2, 3, 4)), gm, f4.mean((2, 3, 4)), f4.amax((2, 3, 4))], 1)
        v = F.layer_norm(v.float(), v.shape[1:]).view(B, -1)
        return s.head(v)[:, 0]


def _probe_cls():
    """Probe of the probe.py the heads were trained with (gs15_probe_full.py imports the copy next to it = models/lib/probe.py,
    md5 734f2aef...; NOT mw_exp/src/probe.py, whose Probe has no finding_sites argument)."""
    if "probe" in sys.modules and hasattr(sys.modules["probe"], "Probe") and \
            "finding_sites" in sys.modules["probe"].Probe.__init__.__code__.co_varnames:
        return sys.modules["probe"].Probe
    import importlib.util
    for f in (os.path.join(HERE, "probe.py"), os.path.join(HERE, "..", "lib", "probe.py")):
        if os.path.exists(f):
            spec = importlib.util.spec_from_file_location("gs15_probe", f); mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod); return mod.Probe
    raise ImportError("gs15 probe.py not found")


class Scorer:
    def __init__(s, models, device="cuda", load_ft=True):
        sys.path.insert(0, SRC)
        Probe = _probe_cls()
        s.dev = torch.device(device); s.M = models
        s.ft = []
        if load_ft:
            from encoder import NnUNetEncoder
            from windowing import apply_window
            s.apply_window = apply_window
        for f in (sorted(glob.glob(f"{models}/ft/final_seed*.pt")) if load_ft else []):
            ck = torch.load(f, map_location="cpu", weights_only=False)
            enc = NnUNetEncoder(ck["ts"], device=device); s.norm = enc.norm; s.wins = ck["windows"]
            m = FTNet(enc.encoder, len(ck["windows"]), ck["head_in"]); m.load_state_dict(ck["state_dict"]); s.ft.append(m.to(s.dev).eval())
        st = np.load(f"{models}/h15_probe/standardize_stats.npz"); s.st = {k: st[k] for k in st.files}
        s.pr = {}
        for v in ("U", "U_org", "U_gb3"):
            ms = []
            for f in sorted(glob.glob(f"{models}/h15_probe/{v}_final_seed*.pt")):
                ck = torch.load(f, map_location="cpu", weights_only=False); pa = ck["probe_args"]
                m = Probe("late", pa["U"], pa["W"], pa["D"], [list(range(pa["U"]))], None, finding_sites=None)
                m.load_state_dict(ck["state_dict"]); ms.append(m.to(s.dev).eval())
            s.pr[v] = ms
        s.l2 = joblib.load(f"{models}/l2/l2_final.joblib")

    @torch.no_grad()
    def ft_score(s, hu64, gb64, bs=8):
        out = []
        for i in range(0, len(hu64), bs):
            h = torch.from_numpy(np.asarray(hu64[i:i + bs])).to(s.dev).float(); g = torch.from_numpy(np.asarray(gb64[i:i + bs])).to(s.dev).float()[:, None]
            C = h.shape[-1]; x = torch.stack([s.apply_window(h, w, s.norm) for w in s.wins], 1).reshape(-1, 1, C, C, C)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(np.mean([m(x, g).float().cpu().numpy() for m in s.ft], 0))
        return np.concatenate(out)

    @torch.no_grad()
    def probe_scores(s, emb, present, region_vox, mainE, mainP):
        """emb [N,K,R,W,D], present [N,K], region_vox [N,K,R], mainE [N,2,Wm,448], mainP [N,2] -> dict variant -> [N]"""
        emb = np.asarray(emb, np.float16).astype(np.float32); N, K, Rn, W, D = emb.shape
        RP = ((np.asarray(region_vox) > 0) & np.asarray(present, bool)[:, :, None]).astype(np.float32)
        mu, sd, used = s.st["crop_mu"], s.st["crop_sd"], s.st["crop_used"]
        Us = ((emb - mu[None]) / sd[None]) * RP[:, :, :, None, None] * used[None, :, :, None, None]
        Mo = np.asarray(mainE, np.float32)[:, :, None]; Mp = np.asarray(mainP, np.float32)
        Ms = (((Mo - s.st["main_mu"][None]) / s.st["main_sd"][None]) * Mp[:, :, None, None, None] * s.st["main_used"][None, :, :, None, None])[:, :, 0]
        Wm = Ms.shape[2]
        if Wm < W: Ms = np.concatenate([Ms, np.zeros((N, Ms.shape[1], W - Wm, Ms.shape[3]), np.float32)], 2)
        XU = Us.transpose(0, 3, 1, 2, 4).reshape(N, W, K * Rn * D); PU = RP.max((1, 2))
        views = {"U": (XU, PU), "U_org": (np.concatenate([XU, Ms.transpose(0, 2, 1, 3).reshape(N, W, -1)], 2), np.maximum(PU, Mp.max(1))),
                 "U_gb3": (XU.reshape(N, W, K, Rn, D)[:, :, :, :3].reshape(N, W, -1), PU)}
        out = {}
        for v, (X, P) in views.items():
            Xt = torch.from_numpy(np.ascontiguousarray(X))[:, None].to(s.dev); Pt = torch.from_numpy(P)[:, None].to(s.dev)
            out[v] = np.mean([np.concatenate([m(Xt[i:i + 2048], Pt[i:i + 2048])[:, 0].float().cpu().numpy() for i in range(0, N, 2048)]) for m in s.pr[v]], 0)
        return out

    def combine(s, nu, h, ft):
        X = pd.DataFrame({"nu_off": nu, "h15_U": h["U"], "h15_U_org": h["U_org"], "h15_U_gb3": h["U_gb3"], "cnn": ft})[s.l2["columns"]]
        return s.l2["model"].decision_function(X.fillna(s.l2["medians"]))


def verify(W, MODELS, D="/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL/mw_exp/outputs_final"):
    from sklearn.metrics import roc_auc_score as auc
    sc = Scorer(MODELS); v = pd.read_csv(f"{W}/l2_val_scores.csv")
    ids = list(v.study_id); pids = np.load(f"{W}/pack/ids.npy"); pok = np.load(f"{W}/pack/ok.npy"); pos = {x: i for i, x in enumerate(pids) if pok[i]}
    HU = np.load(f"{W}/pack/hu.npy", mmap_mode="r"); GB = np.load(f"{W}/pack/gb.npy", mmap_mode="r")
    r = np.array([pos.get(x, -1) for x in ids]); ok = r >= 0
    ft = np.full(len(ids), np.nan); hu = np.asarray(HU[r[ok]]); gb = np.unpackbits(np.asarray(GB[r[ok]]), axis=1).reshape(-1, 64, 64, 64)
    ft[ok] = sc.ft_score(hu, gb)
    z = np.load(f"{D}/region_units/probe_inputs/main_gs.npz"); mpos = {x: i for i, x in enumerate(z["ids"])}; units = list(z["units"])
    ui = [units.index(u) for u in ("gallbladder", "liver")]; mk = [mpos[x] for x in ids]
    mE = z["E"][mk][:, ui].astype(np.float32); mP = z["P"][mk][:, ui].astype(np.float32)
    E = np.zeros((len(ids), 1, 5, 6, 896), np.float16); PR = np.zeros((len(ids), 1), bool); RV = np.zeros((len(ids), 1, 5)); eok = np.zeros(len(ids), bool)
    for i, x in enumerate(ids):
        f = f"{D}/gallstones15/emb/{x}.npz"
        if os.path.exists(f):
            q = np.load(f); E[i] = q["emb"]; PR[i] = q["present"]; RV[i] = q["region_vox"]; eok[i] = True
    h = sc.probe_scores(E, PR, RV, mE, mP)
    for k in h: h[k] = np.where(eok, h[k], np.nan)
    s = sc.combine(v.nu_off.values, h, ft)
    ref_ft = pd.read_csv(f"{W}/cnn_full/val_scores.csv").set_index("study_id").cnn.reindex(ids).values
    ref_h = pd.read_csv(f"{W}/out/val_scores.csv").set_index("study_id").reindex(ids)
    rep = dict(n=len(ids), max_abs_diff_final=float(np.nanmax(np.abs(s - v.L2_full.values))),
               max_abs_diff_ft=float(np.nanmax(np.abs(ft - ref_ft))),
               max_abs_diff_h15={k: float(np.nanmax(np.abs(h[k] - ref_h[k].values))) for k in h},
               auc_reload=float(auc(v.y, s)), auc_pipeline=float(auc(v.y, v.L2_full)), corr=float(np.corrcoef(s, v.L2_full)[0, 1]))
    d = np.abs(s - v.L2_full.values); dft = np.abs(ft - ref_ft)
    rep.update(n_rows_final_gt_1e4=int((d > 1e-4).sum()), n_rows_ft_diff=int((dft > 0).sum()),
               ft_diff_values=sorted({float(x) for x in np.unique(dft[dft > 0])})[:8])
    cf = f"{MODELS}/calib.json"
    if os.path.exists(cf):
        c = json.load(open(cf)); sg = lambda x: 1 / (1 + np.exp(-(c["a"] * x + c["b"])))
        rep["max_abs_diff_prob"] = float(np.max(np.abs(sg(s) - sg(v.L2_full.values))))
    pd.DataFrame({"study_id": ids, "y": v.y, "pipeline": v.L2_full, "reload": s, "ft_pipeline": ref_ft, "ft_reload": ft}).to_csv(f"{W}/verify_reload_rows.csv", index=False)
    json.dump(rep, open(f"{W}/verify_reload.json", "w"), indent=1); print(json.dumps(rep, indent=1)); print("VERIFY_DONE")


def crop_inputs(npz):
    """gs15 crop npz (gs15_crop.py) -> hu64 int16 [64,64,64], gb64 uint8 [64,64,64] exactly as gs15_pack_mm.py; None if no crop."""
    z = np.load(npz)
    if "hu" not in z: return None
    C, S0 = 64, 96; o = (S0 - C) // 2; sl = (slice(o, o + C),) * 3
    rs = tuple(z["rshape"]); Rg = np.unpackbits(z["regions"])[:int(np.prod(rs))].reshape(rs)
    return np.asarray(z["hu"][0][sl]), np.asarray(Rg[0, 0][sl], np.uint8)


def ft_one(npz, out_json, models="/media/daikso/Tony/owl_live/models/gallstones"):
    r = crop_inputs(npz)
    if r is None:
        json.dump(dict(ft=None, reason="no gs15 crop hu"), open(out_json, "w")); return
    sc = Scorer(models)
    ft = float(sc.ft_score(r[0][None], r[1][None])[0])
    json.dump(dict(ft=ft, models=sorted(os.path.basename(f) for f in glob.glob(f"{models}/ft/final_seed*.pt")), crop=npz), open(out_json, "w"))
    print(json.dumps(dict(ft=ft)))


if __name__ == "__main__" and sys.argv[1] == "verify":
    verify(sys.argv[2], sys.argv[3])
elif __name__ == "__main__" and sys.argv[1] == "ft":
    ft_one(*sys.argv[2:])

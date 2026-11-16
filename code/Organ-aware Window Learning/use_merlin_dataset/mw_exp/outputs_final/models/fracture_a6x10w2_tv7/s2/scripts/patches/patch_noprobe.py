import sys
src, dst = sys.argv[1:3]
t = open(src).read()
def rep(o, n):
    global t
    assert t.count(o) == 1, (o[:60], t.count(o)); t = t.replace(o, n)
rep('"""Exp O (copy', '"""S2 full-train copy of Exp O no_probe.py: the 5-fold OOF loop is skipped (as cg_bprobe.py did; the val refit is\n'
    'fold-independent), the refit (rng(0) permutation, 15 % early-stop holdout, seeds 42/43) now scores ALL rows (train +\n'
    'val + cg) and SAVES each seed\'s state_dict + the train-row standardisation stats; --score-only DIR re-applies them.\n'
    'Exp O (copy')
rep('ap.add_argument("--vram-gb", type=float, default=10.0)',
    'ap.add_argument("--vram-gb", type=float, default=10.0)\nap.add_argument("--score-only", default=None, help="models dir of a previous run (stats.pt + <view>_s<seed>.pt)")')
rep('assert set(lab.split) <= {"train", "val"}', 'assert set(lab.split) <= {"train", "val", "cg"}')
rep('''def standardize(X, Pr):
    """X [N,U,R,W,D] (float16 ok), Pr [N,U,R] -> float32 standardised, zero where absent"""
    out = np.zeros(X.shape, np.float32)
    for u in range(X.shape[1]):
        for r in range(X.shape[2]):
            m = tr & (Pr[:, u, r] > 0)
            if m.sum() < 10:
                continue
            x = X[:, u, r].astype(np.float32)
            mu, sd = x[m].mean(0), np.maximum(x[m].std(0), 1e-6)
            out[:, u, r] = ((x - mu) / sd) * (Pr[:, u, r] > 0)[:, None, None]
    return out
''', '''STATS_IN = torch.load(a.score_only + "/stats.pt") if a.score_only else None
STATS = {}


def standardize(X, Pr, tag):
    """X [N,U,R,W,D] (float16 ok), Pr [N,U,R] -> float32 standardised, zero where absent
    (S2: stats of present TRAIN rows saved under `tag`; with --score-only the saved stats are applied)"""
    out = np.zeros(X.shape, np.float32)
    if STATS_IN is not None:
        MU, SD, OK = (STATS_IN[tag + k].numpy() for k in ("_mu", "_sd", "_ok"))
    else:
        MU = np.zeros(X.shape[1:], np.float32); SD = np.ones(X.shape[1:], np.float32); OK = np.zeros(X.shape[1:3], bool)
    for u in range(X.shape[1]):
        for r in range(X.shape[2]):
            if STATS_IN is None:
                m = tr & (Pr[:, u, r] > 0)
                if m.sum() < 10:
                    continue
                x = X[:, u, r].astype(np.float32)
                mu, sd = x[m].mean(0), np.maximum(x[m].std(0), 1e-6)
                MU[u, r], SD[u, r], OK[u, r] = mu, sd, True
            else:
                if not OK[u, r]:
                    continue
                x = X[:, u, r].astype(np.float32); mu, sd = MU[u, r], SD[u, r]
            out[:, u, r] = ((x - mu) / sd) * (Pr[:, u, r] > 0)[:, None, None]
    STATS[tag + "_mu"], STATS[tag + "_sd"], STATS[tag + "_ok"] = torch.from_numpy(MU), torch.from_numpy(SD), torch.from_numpy(OK)
    return out
''')
rep('Us = standardize(EP, RP); del EP', 'Us = standardize(EP, RP, "crop"); del EP')
rep('Ms = standardize(Mo[:, :, None], Mp[:, :, None])[:, :, 0]', 'Ms = standardize(Mo[:, :, None], Mp[:, :, None], "main")[:, :, 0]\n'
    'MD = a.out + "/models"; os.makedirs(MD, exist_ok=True)\n'
    'if not a.score_only:\n'
    '    torch.save({**STATS, "unit": a.unit, "crop_shape": list(Us.shape[1:]), "main_units": ui}, MD + "/stats.pt")')
rep('    best, bst, bad = -1, None, 0\n', '    best, bst, bad, bep = -1, None, 0, 0\n')
rep('        if sc > best + 1e-5: best, bad, bst = sc, 0, {k: v.clone() for k, v in m.state_dict().items()}',
    '        if sc > best + 1e-5: best, bad, bst, bep = sc, 0, {k: v.clone() for k, v in m.state_dict().items()}, ep')
rep('    del Et, Pt, Ee, Pe, m, opt\n', '    LAST.update(state={k: v.cpu() for k, v in bst.items()}, ep=bep, es=best)\n    del Et, Pt, Ee, Pe, m, opt\n')
rep('''fo, fv = a.out + "/oof_train.csv", a.out + "/val_scores.csv"''', '''LAST = {}


def predict_all(m, X, P):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, N, 2048):
            out.append(m(X[i:i + 2048].to(dev), P[i:i + 2048].to(dev))[:, 0].float().cpu().numpy())
    return np.concatenate(out)


if a.score_only:                         # S2 score-only: saved stats (applied above) + saved seed models -> all rows
    res = pd.DataFrame({"study_id": ids, "split": lab.split.values})
    for vname, (mk, mil) in VIEWS.items():
        fs = sorted(f for f in os.listdir(a.score_only) if f.startswith(vname + "_s") and f.endswith(".pt"))
        if not fs:
            continue
        X, P = mk(); pp = []
        for f in fs:
            ck = torch.load(a.score_only + "/" + f, map_location="cpu")
            m = Probe("late", ck["U"], ck["W"], ck["D"], [list(range(ck["U"]))], None,
                      finding_sites=[[list(range(ck["U"]))]] if ck["mil"] else None).to(dev)
            m.load_state_dict(ck["state_dict"]); pp.append(predict_all(m, X, P))
        res[vname] = np.mean(pp, 0); print(vname, len(fs), "models", flush=True)
    res.to_csv(a.out + "/scores_all.csv", index=False); print("RU_SCORE_DONE", flush=True); sys.exit()

fo, fv = a.out + "/oof_train.csv", a.out + "/val_scores.csv"
fa = a.out + "/scores_all.csv"
full = pd.read_csv(fa) if os.path.exists(fa) else pd.DataFrame({"study_id": ids, "split": lab.split.values})''')
rep('    if vname in oof.columns and vname in val.columns:', '    if vname in oof.columns and vname in val.columns and vname in full.columns:')
rep('    for k in sorted(np.unique(fid)):', '    for k in []:  # S2: OOF skipped (the refit below is fold-independent)')
rep('''    vv = np.mean([fit(X, P, Y, mil, tri[rr[nes:]], tri[rr[:nes]], vai, s) for s in (42, 43)], 0)
    oof[vname] = cc; val[vname] = vv''', '''    pp = []
    for s in (42, 43):
        pp.append(fit(X, P, Y, mil, tri[rr[nes:]], tri[rr[:nes]], np.arange(N), s))
        torch.save({"state_dict": LAST["state"], "view": vname, "unit": a.unit, "mode": "late", "U": int(X.shape[1]),
                    "W": int(X.shape[2]), "D": int(X.shape[3]), "mil": bool(mil), "seed": s, "best_ep": int(LAST["ep"]),
                    "es_auc": float(LAST["es"]), "n_fit": int(len(rr) - nes), "n_es": int(nes), "lr": 1e-3, "wd": 1e-4,
                    "hold": "np.random.default_rng(0).permutation(labelled train rows); first 15 % = early stop",
                    "script": "no_probe_full.py (copy of Exp O no_probe.py)"}, f"{MD}/{vname}_s{s}.pt")
        print(f"  {vname} seed {s}: best_ep {LAST['ep']} es {LAST['es']:.4f}", flush=True)
    pa = np.mean(pp, 0); vv = pa[vai]
    oof[vname] = cc; val[vname] = vv; full[vname] = pa''')
rep('    oof.to_csv(fo, index=False); val.to_csv(fv, index=False)', '    oof.to_csv(fo, index=False); val.to_csv(fv, index=False); full.to_csv(fa, index=False)')
open(dst, "w").write(t); print("wrote", dst)

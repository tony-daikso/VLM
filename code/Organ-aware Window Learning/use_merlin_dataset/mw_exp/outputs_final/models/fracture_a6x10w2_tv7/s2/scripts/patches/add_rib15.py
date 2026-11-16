

# =============================================================================================== S2 full-train refit
# (added to the copy; above = original rib15_probe.py except RIBPOS path (rib_targets) and main() stages / args)
import s2common as C  # noqa: E402


def _setup(a, variant, z, merlin=True):
    cfg = parse_variant(variant)
    ids_all, S_all = [str(i) for i in z["ids"]], z["split"].astype(str)
    keep = np.ones(len(ids_all), bool)
    T = None
    if merlin:
        assert set(S_all) <= {"train", "val"}
        C.assert_trval(ids_all, S_all)
        if a.require15:
            keep = z["has15"].copy()
        lab = B.load_labels(B.LABELS, ids_all).loc[ids_all]
        T = B.targets(lab)
        keep &= ~np.isnan(T["any"])
    rows = np.where(keep)[0]
    E, P, sites, grp, names, rib_site = assemble(cfg, z, rows)
    contra = None
    if cfg["lrc"]:
        ci = [sites[rib_site][RIBU.index(u.replace("left", "T").replace("right", "left").replace("T", "right"))] for u in RIBU]
        contra = (rib_site, torch.tensor(ci))
    return cfg, ids_all, S_all, T, rows, E, P, sites, grp, names, rib_site, contra


def _model(ck):
    contra = None if ck["contra"] is None else (ck["contra"][0], torch.tensor(ck["contra"][1]))
    m = KLate(ck["W"], ck["D"], ck["U"], ck["sites"], contra); m.load_state_dict(ck["state_dict"]); m.eval()
    return m


def score_matrix(model_files, mat, dev, merlin=False, a=None):
    """saved full-train models -> logit / site_logit / inst on any l_matrix-layout file (rows = all, or Merlin keep rows)."""
    z = np.load(mat, allow_pickle=True)
    out, cache = [], {}
    for f in model_files:
        ck = torch.load(f, map_location="cpu")
        if ck["variant"] not in cache:
            cache.clear(); cache[ck["variant"]] = _setup(a, ck["variant"], z, merlin)
        cfg, ids_all, S_all, T, rows, E, P, sites, grp, names, rib_site, contra = cache[ck["variant"]]
        X = torch.from_numpy(C.apply_stats(E, P, ck["mu"].numpy(), ck["sd"].numpy()))
        m = _model(ck).to(dev)
        av, sv, iv = predict(m, X, torch.from_numpy(P), np.arange(len(rows)), dev, rib_site)
        r = {"ids": np.array(ids_all)[rows], "split": S_all[rows], "logit": av, "site_logit": sv}
        if rib_site is not None:
            iv = iv.copy(); iv[~P[:, sites[rib_site]]] = np.nan; r["inst"] = iv
        out.append(r)
        del X
    return out


def full_run(a, variant, seeds, dev):
    from sklearn.model_selection import train_test_split
    out = Path(a.out)
    z = np.load(out / "l_matrix.npz", allow_pickle=True)
    cfg, ids_all, S_all, T, rows, E, P, sites, grp, names, rib_site, contra = _setup(a, variant, z, True)
    ids, S = [ids_all[i] for i in rows], S_all[rows]
    y = T["any"][rows]
    tmap = {"v": T["vertebra"], "r": T["rib"], "p": T["pelvic"]}
    ys = np.stack([tmap[g][rows] for g in grp], 1)
    YL, YSd = rib_targets(cfg, ids, S, y, names, sites, rib_site, P)
    M = torch.from_numpy(P)
    hp = {"lr": a.lr, "wd": a.wd}
    tr_all = np.where(S == "train")[0]
    N = len(ids)
    fitm = np.zeros(N, bool); fitm[tr_all] = True
    mu, sd = C.fit_stats(E, P, fitm)
    X = torch.from_numpy(C.apply_stats(E, P, mu, sd))
    inner, es = train_test_split(tr_all, test_size=0.1, stratify=y[tr_all], random_state=C.HOLD_SEED)
    args = (X.shape[2], X.shape[3], X.shape[1], sites, contra)
    od = Path(a.full_out); (od / "models").mkdir(parents=True, exist_ok=True)
    print(f"[full] {variant}: cfg={cfg} U={E.shape[1]} sites={[len(s) for s in sites]} grp={grp} train {len(tr_all)} "
          f"(inner {len(inner)} / es {len(es)})" + (f" inst pos={int(np.nansum(YL[tr_all] == 1))} side-MIL={int(np.nansum(YSd[tr_all] == 1))}" if YL is not None else ""), flush=True)
    vt = variant.replace("+", "-")
    for so in seeds:
        mf, sf = od / f"models/{vt}_s{so}.pt", od / f"scores_s{so}.npz"
        if sf.exists():
            continue
        t0 = time.time()
        m, s, ep = train_l(cfg, args, X, M, y, ys, YL, YSd, rib_site, inner, es, hp["lr"], hp["wd"], 42 + 100 * so, dev)
        torch.save({"state_dict": {k: v.cpu() for k, v in m.state_dict().items()}, "variant": variant, "cfg": cfg,
                    "W": int(args[0]), "D": int(args[1]), "U": int(args[2]), "sites": [[int(u) for u in s] for s in sites], "site_grp": [str(g) for g in grp], "names": [str(n) for n in names],
                    "rib_site": rib_site, "contra": None if contra is None else [int(contra[0]), contra[1].tolist()],
                    "mu": torch.from_numpy(mu), "sd": torch.from_numpy(sd), "hp": hp, "seed": 42 + 100 * so, "best_ep": int(ep),
                    "es_auc": float(s), "hold_seed": C.HOLD_SEED, "n_train": int(len(tr_all)), "n_inner": int(len(inner)),
                    "n_es": int(len(es)), "input": "l_matrix.npz layout (rib15_probe build: b17/Pb, r3/Pr3, v15/Pv, r15/r15x/nvox15/has15)",
                    "script": "rib15_full.py (copy of rib15_probe.py, stage full)"}, mf)
        av, sv, iv = predict(m, X, M, np.arange(N), dev, rib_site)
        r = {"ids": np.array(ids), "split": S.astype(str), "logit": av, "site_logit": sv}
        if rib_site is not None:
            iv = iv.copy(); iv[~P[:, sites[rib_site]]] = np.nan; r["inst"] = iv
        parts = [r]
        if a.cg_matrix:
            parts += score_matrix([mf], a.cg_matrix, dev, False, a)
        C.save_scores(sf, parts)
        np.savez(od / "meta.npz", site_grp=np.array(grp), inst_units=np.array([names[u] for u in sites[rib_site]] if rib_site is not None else []))
        print(f"[full] {variant} s{so}: best_ep {ep} es {s:.4f} ({time.time() - t0:.0f}s)", flush=True)


def repro0(a, variant, dev):
    """fold 0 of seed 0 exactly as run() (data/label check vs the stored OOF 'folds' info)."""
    from sklearn.model_selection import StratifiedKFold, train_test_split
    z = np.load(Path(a.out) / "l_matrix.npz", allow_pickle=True)
    cfg, ids_all, S_all, T, rows, E, P, sites, grp, names, rib_site, contra = _setup(a, variant, z, True)
    ids, S = [ids_all[i] for i in rows], S_all[rows]; y = T["any"][rows]
    tmap = {"v": T["vertebra"], "r": T["rib"], "p": T["pelvic"]}
    ys = np.stack([tmap[g][rows] for g in grp], 1)
    YL, YSd = rib_targets(cfg, ids, S, y, names, sites, rib_site, P)
    M = torch.from_numpy(P); N = len(ids)
    tr_all = np.where(S == "train")[0]
    fp, hpos = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(tr_all, y[tr_all])))
    fit, hold = tr_all[fp], tr_all[hpos]
    X = make_X(E, P, np.isin(np.arange(N), fit))
    inner, es = train_test_split(fit, test_size=0.1, stratify=y[fit], random_state=42)
    args = (X.shape[2], X.shape[3], X.shape[1], sites, contra)
    m, s, ep = train_l(cfg, args, X, M, y, ys, YL, YSd, rib_site, inner, es, a.lr, a.wd, 42, dev)
    print(f"REPRO0 {variant}: es {s:.6f} ep {ep} held {auroc(y[hold], predict(m, X, M, hold, dev, rib_site)[0]):.6f}", flush=True)

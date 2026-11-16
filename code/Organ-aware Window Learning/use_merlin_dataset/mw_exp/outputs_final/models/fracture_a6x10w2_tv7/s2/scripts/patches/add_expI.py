

# =============================================================================================== S2 full-train refit
# (added to the copy; above = original bone_expI.py except data paths (B / meta / E3_late hp / rib positives),
#  unit_setup(base=...) and main() args)
import s2common as C  # noqa: E402


def _prep(variant):
    cfg = parse_variant(variant)
    ids, S, Eb, Pb, units, lab, T = load(B)
    ids = [str(i) for i in ids]
    C.assert_trval(ids, S)
    y, ys = T["any"], site_targets(T)
    meta = pd.read_csv(META, index_col=0, keep_default_na=False, na_values=[""]).reindex(ids)
    assert (meta.split.values == S).all()
    for c in [c for c in meta.columns if c.startswith("hn_") or c in ("fov_out",)]:
        meta[c] = meta[c].astype(str).eq("True")
    meta["levels"] = meta["levels"].fillna("")
    E, P, sites, names, contra, order, grp = unit_setup(cfg, ids, Eb, Pb)
    del Eb
    YL, WL, YSd, side_cols, gcol = instance_targets(cfg, ids, y, meta, names, order, P)
    hp = json.loads(HPJ.read_text())["hp"]
    return cfg, ids, S, y, ys, meta, E, P, sites, names, contra, order, YL, WL, YSd, side_cols, gcol, hp


def _model(ck):
    contra = None if ck["contra"] is None else (ck["contra"][0], torch.tensor(ck["contra"][1]))
    m = LateModel(ck["W"], ck["D"], ck["U"], ck["sites"], contra); m.load_state_dict(ck["state_dict"]); m.eval()
    return m


def score_matrix(model_files, base, dev):
    """saved full-train models -> logit / site_logit [vert, rib, pel] / inst on bone_matrix(+rib_matrix) files in `base`."""
    base = Path(base)
    zb = np.load(base / "bone_matrix.npz", allow_pickle=True)
    ids, S, Eb, Pb = [str(i) for i in zb["ids"]], zb["split"].astype(str), zb["E"], zb["P"]
    out = []
    for f in model_files:
        ck = torch.load(f, map_location="cpu")
        E, P, sites, names, contra, order, grp = unit_setup(parse_variant(ck["variant"]), ids, Eb, Pb, base=base)
        assert [str(n) for n in names] == ck["names"]
        X = torch.from_numpy(C.apply_stats(E, P, ck["mu"].numpy(), ck["sd"].numpy()))
        m = _model(ck).to(dev)
        a, st, li = predict_i(m, X, torch.from_numpy(P), np.arange(len(ids)), dev)
        li = li.copy(); li[~P[:, order]] = np.nan
        out.append({"ids": np.array(ids), "split": S, "logit": a, "site_logit": st, "inst": li})
        del X
    return out


def full_run(variant, seeds, dev, outdir, cg_base=None):
    from sklearn.model_selection import train_test_split
    cfg, ids, S, y, ys, meta, E, P, sites, names, contra, order, YL, WL, YSd, side_cols, gcol, hp = _prep(variant)
    M = torch.from_numpy(P)
    tr_all = np.where(S == "train")[0]
    N, U = len(ids), len(order)
    fitm = np.zeros(N, bool); fitm[tr_all] = True
    mu, sd = C.fit_stats(E, P, fitm)
    X = torch.from_numpy(C.apply_stats(E, P, mu, sd))
    inner, es = train_test_split(tr_all, test_size=0.1, stratify=y[tr_all], random_state=C.HOLD_SEED)
    w, t = sample_weights(cfg, y, meta, np.isin(np.arange(N), inner))
    args = (X.shape[2], X.shape[3], U, sites, contra)
    od = Path(outdir); (od / "models").mkdir(parents=True, exist_ok=True)
    vt = variant.replace("+", "-")
    print(f"[full] {variant}: cfg={cfg} units={U} train {len(tr_all)} (inner {len(inner)} / es {len(es)}) hp={hp}", flush=True)
    for so in seeds:
        mf, sf = od / f"models/{vt}_s{so}.pt", od / f"scores_s{so}.npz"
        if sf.exists():
            continue
        t0 = time.time()
        m, s, ep = train_i(cfg, args, X, M, y, t, w, ys, YL, WL, YSd, side_cols, gcol, meta.age.values.astype(float),
                           inner, es, hp["lr"], hp["wd"], 42 + 100 * so, dev)
        torch.save({"state_dict": {k: v.cpu() for k, v in m.state_dict().items()}, "variant": variant, "cfg": cfg,
                    "W": int(args[0]), "D": int(args[1]), "U": int(U), "sites": sites, "names": [str(n) for n in names], "order": [int(o) for o in order],
                    "contra": None if contra is None else [int(contra[0]), contra[1].tolist()],
                    "mu": torch.from_numpy(mu), "sd": torch.from_numpy(sd), "hp": hp, "seed": 42 + 100 * so, "best_ep": int(ep),
                    "es_auc": float(s), "hold_seed": C.HOLD_SEED, "n_train": int(len(tr_all)), "n_inner": int(len(inner)),
                    "n_es": int(len(es)), "site_order": ["vert", "rib", "pel"],
                    "input": "bone_matrix.npz (E[N,17,3,1|2,448], mean pool used) [+ rib_matrix.npz for r18]",
                    "script": "bone_expI_full.py (copy of bone_expI.py, --full)"}, mf)
        a_, st, li = predict_i(m, X, M, np.arange(N), dev)
        li = li.copy(); li[~P[:, order]] = np.nan
        parts = [{"ids": np.array(ids), "split": S.astype(str), "logit": a_, "site_logit": st, "inst": li}]
        if cg_base:
            parts += score_matrix([mf], cg_base, dev)
        C.save_scores(sf, parts)
        np.savez(od / "meta.npz", inst_units=np.array([names[u] for u in order]), site_order=np.array(["vert", "rib", "pel"]))
        print(f"[full] {variant} s{so}: best_ep {ep} es {s:.4f} ({time.time() - t0:.0f}s)", flush=True)


def repro0(variant, dev):
    """fold 0 of seed 0 exactly as run() (data/label check vs the stored OOF 'folds' info)."""
    from sklearn.model_selection import StratifiedKFold, train_test_split
    cfg, ids, S, y, ys, meta, E, P, sites, names, contra, order, YL, WL, YSd, side_cols, gcol, hp = _prep(variant)
    M = torch.from_numpy(P); tr_all = np.where(S == "train")[0]; N, U = len(ids), len(order)
    fp, hpos = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(tr_all, y[tr_all])))
    fit, hold = tr_all[fp], tr_all[hpos]
    X = make_X(E, P, np.isin(np.arange(N), fit))
    inner, es = train_test_split(fit, test_size=0.1, stratify=y[fit], random_state=42)
    w, t = sample_weights(cfg, y, meta, np.isin(np.arange(N), inner))
    m, s, ep = train_i(cfg, (X.shape[2], X.shape[3], U, sites, contra), X, M, y, t, w, ys, YL, WL, YSd, side_cols, gcol,
                       meta.age.values.astype(float), inner, es, hp["lr"], hp["wd"], 42, dev)
    print(f"REPRO0 {variant}: es {s:.6f} ep {ep} held {auroc(y[hold], predict_i(m, X, M, hold, dev)[0]):.6f}", flush=True)



# =============================================================================================== S2 full-train refit
# (added to the copy; everything above is the original vert15_probe.py except the main() stage list / args)
import s2common as C  # noqa: E402


def _ck_model(ck):
    B.SITES = ck["sites"]; B.ModeModel = KModel; NU[0] = ck["U"]
    m = KModel(None, ck["W"], ck["D"]); m.load_state_dict(ck["state_dict"]); m.eval()
    return m


def score_matrix(model_files, mat, dev):
    """saved full-train models (+ their train-row standardisation) -> per-model logit / site_logit on a v15 matrix."""
    z = np.load(mat, allow_pickle=True)
    out = []
    for f in model_files:
        ck = torch.load(f, map_location="cpu")
        Ec, Pc = cfg_data(ck["cfg"], z["E"], z["P"])
        X = torch.from_numpy(C.apply_stats(Ec[:, :, :, 0], Pc, ck["mu"].numpy(), ck["sd"].numpy()))
        m = _ck_model(ck).to(dev)
        a, s = B.predict(m, X, torch.from_numpy(Pc), np.arange(len(X)), dev)
        out.append({"ids": z["ids"].astype(str), "split": z["split"].astype(str), "logit": a, "site_logit": s})
        del X
    return out


def full_stage(a, out, dev):
    from sklearn.model_selection import train_test_split
    ids, S, E, P, T, keep = load(out, None)
    C.assert_trval(ids, S)
    cfg = a.cfgs[0]
    hp = json.loads(Path(a.hp_json).read_text())["hp"]
    B.SITES = CFG_SITES[cfg]; B.ModeModel = KModel
    Ec, Pc = cfg_data(cfg, E, P)
    NU[0] = Ec.shape[1]
    y, ys = T["any"], site_y(cfg, T)
    M = torch.from_numpy(Pc)
    tr_all = np.where((S == "train") & keep)[0]
    fitm = np.zeros(len(S), bool); fitm[tr_all] = True          # all train rows (fold fit rows in the OOF version)
    mu, sd = C.fit_stats(Ec[:, :, :, 0], Pc, fitm)
    X = torch.from_numpy(C.apply_stats(Ec[:, :, :, 0], Pc, mu, sd))
    inner, es = train_test_split(tr_all, test_size=0.1, stratify=y[tr_all], random_state=C.HOLD_SEED)
    od = Path(a.full_out); (od / "models").mkdir(parents=True, exist_ok=True)
    print(f"[full] {cfg} train {len(tr_all)} (inner {len(inner)} / es {len(es)}) hp={hp}", flush=True)
    for so in a.seeds:
        mf, sf = od / f"models/{cfg}_s{so}.pt", od / f"scores_s{so}.npz"
        if sf.exists():
            continue
        t0 = time.time()
        m, s, ep = B.train_m({"mode": "late"}, X, M, y, ys, inner, es, hp["lr"], hp["wd"], 42 + 100 * so, dev, None)
        torch.save({"state_dict": {k: v.cpu() for k, v in m.state_dict().items()}, "cfg": cfg, "sites": CFG_SITES[cfg],
                    "U": int(NU[0]), "W": int(X.shape[2]), "D": int(X.shape[3]), "mu": torch.from_numpy(mu), "sd": torch.from_numpy(sd),
                    "hp": hp, "seed": 42 + 100 * so, "best_ep": int(ep), "es_auc": float(s), "hold_seed": C.HOLD_SEED,
                    "n_train": int(len(tr_all)), "n_inner": int(len(inner)), "n_es": int(len(es)),
                    "input": "v15_matrix.npz layout (E[N,27,3,1,448] fp16: 17 bone units 3 mm mean + v15 T8..L5 1.5 mm mean; P[N,27])",
                    "script": "vert15_full.py (copy of vert15_probe.py, stage full)"}, mf)
        rows = np.arange(len(S))
        a_, s_ = B.predict(m, X, M, rows, dev)
        parts = [{"ids": np.array(ids), "split": S.astype(str), "logit": a_, "site_logit": s_}]
        if a.cg_matrix:
            parts += score_matrix([mf], a.cg_matrix, dev)
        C.save_scores(sf, parts)
        va = (S == "val") & keep
        print(f"[full] {cfg} s{so}: best_ep {ep} es {s:.4f} ({time.time() - t0:.0f}s)", flush=True)


def repro0_stage(a, out, dev):
    """fold 0 of seed 0 exactly as run_oof (data/label check vs the stored OOF 'folds' info)."""
    from sklearn.model_selection import StratifiedKFold, train_test_split
    ids, S, E, P, T, keep = load(out, None)
    cfg = a.cfgs[0]; hp = json.loads(Path(a.hp_json).read_text())["hp"]
    B.SITES = CFG_SITES[cfg]; B.ModeModel = KModel
    Ec, Pc = cfg_data(cfg, E, P); NU[0] = Ec.shape[1]
    y, ys = T["any"], site_y(cfg, T); M = torch.from_numpy(Pc)
    tr_all = np.where((S == "train") & keep)[0]
    fp, hpos = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(tr_all, y[tr_all])))
    fit, hold = tr_all[fp], tr_all[hpos]
    S2 = np.where(np.isin(np.arange(len(S)), fit), "train", "other")
    X, _ = B.mode_X(Ec, Pc, S2, True, None)
    inner, es = train_test_split(fit, test_size=0.1, stratify=y[fit], random_state=42)
    m, s, ep = B.train_m({"mode": "late"}, X, M, y, ys, inner, es, hp["lr"], hp["wd"], 42, dev, None)
    print(f"REPRO0 {cfg}: es {s:.6f} ep {ep} held {auroc(y[hold], B.predict(m, X, M, hold, dev)[0]):.6f}", flush=True)

"""S2 assembly: seed-mean member scores from the full-train models -> s2_scores_merlin_cg.csv (+ sanity tables, manifest).
Sanity: Merlin val agreement vs the stored 5-fold-mean val scores (same definitions as sitewise.build_frame), CG
agreement vs the previous CG fold-mean run (cg_frac.py / cg_bprobe.py)."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parent))
from probe import auroc
import s2common as C

S2 = C.S2; O = S2 / "out"; REF = S2 / "ref"
GROUPS = ["hn_b2", "lv1", "age_full", "hn_m3", "r18"]
nanmax = lambda a: np.nanmax(np.where(np.isnan(a), -np.inf, a), 1)


def series(files, key="logit", col=None, fn=None, cg_only=False):
    S = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        v = np.asarray(z[key], float)
        if col is not None: v = v[:, col]
        if fn is not None: v = fn(v)
        s = pd.Series(v, index=[str(i) for i in z["ids"]])
        if cg_only: s = s[~s.index.str.startswith(("AC", "D_"))]
        S.append(s)
    return pd.concat(S, axis=1).mean(1).replace([np.inf, -np.inf], np.nan)


def new(m, *a, **k):
    fs = sorted(glob.glob(str(O / m / "scores_s*.npz"))); assert fs, m
    return series(fs, *a, **k), len(fs)


# ---- new (full-train) columns
cols, nseeds, split = {}, {}, None
z = np.load(O / "J_add/scores_s0.npz"); split = pd.Series(z["split"].astype(str), index=z["ids"].astype(str))
cols["J_add"], nseeds["J_add"] = new("J_add")
cols["L"], nseeds["L"] = new("L")
for k, n in enumerate(["v3", "p", "v15", "r"]):
    cols[f"L_{n}"], _ = new("L", "site_logit", k)
    cols[f"LJ_{n}"], nseeds["LJ"] = new("LJ", "site_logit", k)
cols["L_rinst"], _ = new("L", "inst", fn=nanmax)
for m in ("L", "LJ"):
    assert list(np.load(O / m / "meta.npz")["site_grp"]) == ["v", "p", "v", "r"]
for g in GROUPS:
    for k, n in enumerate(["v", "r", "p"]):
        cols[f"I{g}_{n}"], nseeds[f"expI_{g}"] = new(f"expI_{g}", "site_logit", k)
    cols[f"expI_logit_{g}"], _ = new(f"expI_{g}")
import os; UD = Path(os.environ.get("U_DIR", str(O)))
up = pd.read_csv(UD / "U_frpp/scores_all.csv").set_index("study_id"); uo = pd.read_csv(UD / "U_frp/scores_all.csv").set_index("study_id")
cols["U_pel"], cols["U_org_pel"], cols["U_org_out"] = up["U"], up["U_org"], uo["U_org"]
order = ["J_add", "L", "L_v3", "L_p", "L_v15", "L_r", "L_rinst", "LJ_v3", "LJ_p", "LJ_v15", "LJ_r"] + \
    [f"I{g}_{n}" for g in GROUPS for n in "vrp"] + [f"expI_logit_{g}" for g in GROUPS] + ["U_pel", "U_org_pel", "U_org_out"]
T = pd.DataFrame({c: cols[c] for c in order}).reindex(split.index)
T.insert(0, "split", split); T.index.name = "study_id"
C.assert_trval(T.index[T.split != "cg"], T.split[T.split != "cg"])
OUTD = Path(os.environ.get("OUT_DIR", str(O))); OUTD.mkdir(exist_ok=True)
T.to_csv(OUTD / "s2_scores_merlin_cg.csv", float_format="%.6g")
print("table", T.shape, T.split.value_counts().to_dict(), "NaN per col:", T.isna().sum()[T.isna().sum() > 0].to_dict())

# ---- references
R = REF / "mw_exp"
J10 = sorted(glob.glob(str(R / "outputs_vert15/final_eval/oof/full/oof_v15_add_s*.npz")))
Lf = sorted(glob.glob(str(R / "outputs_fracture/expL/oof/full/oof_L_L_repl-rl03-lrc_s*.npz")))
LJf = sorted(glob.glob(str(R / "outputs_fracture/expL/oof/full/oof_L_Jadd_s*.npz")))
assert len(J10) == 10 and len(Lf) == 5 and len(LJf) == 5
ref = {"J_add": series(J10), "L": series(Lf), "L_rinst": series(Lf, "inst", fn=nanmax)}
for k, n in enumerate(["v3", "p", "v15", "r"]):
    ref[f"L_{n}"] = series(Lf, "site_logit", k); ref[f"LJ_{n}"] = series(LJf, "site_logit", k)
for g in GROUPS:
    fs = sorted(glob.glob(str(R / f"outputs_fracture/bones/expI/members/oof_bone_E_{g}_s*.npz"))); assert fs
    for k, n in enumerate("vrp"):
        ref[f"I{g}_{n}"] = series(fs, "site_logit", k)
    ref[f"expI_logit_{g}"] = series(fs)
for c in ("U_pel", "U_org_pel", "U_org_out"):
    ref[c] = series([R / f"outputs_fracture/final_combo/members/{c}.npz"])
CR = REF / "cg10k_best"
cref = {"J_add": series(sorted(glob.glob(str(CR / "frac/v15/oof/full/oof_v15_add_s*.npz"))), cg_only=True)}
cLf = sorted(glob.glob(str(CR / "frac/L/oof/full/oof_L_L_repl-rl03-lrc_s*.npz")))
cref["L"] = series(cLf, cg_only=True); cref["L_rinst"] = series(cLf, "inst", fn=nanmax, cg_only=True)
for k, n in enumerate(["v3", "p", "v15", "r"]):
    cref[f"L_{n}"] = series(cLf, "site_logit", k, cg_only=True)
for g in GROUPS:
    fs = sorted(glob.glob(str(CR / f"frac/bones/expI/members/oof_bone_E_{g}_s*.npz")))
    for k, n in enumerate("vrp"):
        cref[f"I{g}_{n}"] = series(fs, "site_logit", k, cg_only=True)
    cref[f"expI_logit_{g}"] = series(fs, cg_only=True)
for c, (code, v) in {"U_pel": ("frpp", "U"), "U_org_pel": ("frpp", "U_org"), "U_org_out": ("frp", "U_org")}.items():
    s = pd.read_csv(CR / f"bprobe/{code}/out/val_scores.csv").set_index("study_id")[v]; cref[c] = s[~s.index.str.startswith(("AC", "D_"))]

# ---- labels (train/val only)
lab = pd.read_csv(C.LABELS, index_col=0, keep_default_na=False, dtype={"sites": str})
y = pd.to_numeric(lab.y, errors="coerce"); sites = lab.sites.str.split(";")
def site_t(f):
    s = sites.apply(f); return pd.Series(np.where(y == 0, 0.0, np.where((y == 1) & s, 1.0, np.nan)), index=lab.index)
TGT = {"any": y, "vert": site_t(lambda s: "vertebra" in s), "rib": site_t(lambda s: "rib" in s),
       "pel": site_t(lambda s: any(x in s for x in ("pelvis", "sacrum", "hip_femur")))}
def tgt(c):
    if c in ("J_add", "L", "U_org_out") or c.startswith("expI_logit"): return "any"
    if c.endswith(("_v3", "_v15", "_v")): return "vert"
    if c.endswith(("_r", "_rinst")): return "rib"
    return "pel"

va = T.index[T.split == "val"]; cg = T.index[T.split == "cg"]
rows, crow = [], []
for c in order:
    a, b = T.loc[va, c], ref[c].reindex(va)
    ok = a.notna() & b.notna(); a, b = a[ok], b[ok]; t = tgt(c)
    rows.append({"column": c, "target": t, "n_val": int(ok.sum()), "pearson_r": float(np.corrcoef(a, b)[0, 1]),
                 "mean_abs_diff": float((a - b).abs().mean()), "max_abs_diff": float((a - b).abs().max()),
                 "auc_target_full": auroc(TGT[t].reindex(a.index).values, a.values), "auc_target_foldmean": auroc(TGT[t].reindex(a.index).values, b.values),
                 "auc_any_full": auroc(y.reindex(a.index).values, a.values), "auc_any_foldmean": auroc(y.reindex(a.index).values, b.values)})
    if c in cref:
        a, b = T.loc[cg, c], cref[c].reindex(cg); ok = a.notna() & b.notna()
        crow.append({"column": c, "n_cg": int(ok.sum()), "n_cg_new_nonmissing": int(a.notna().sum()), "pearson_r": float(np.corrcoef(a[ok], b[ok])[0, 1]),
                     "mean_abs_diff": float((a[ok] - b[ok]).abs().mean()), "mean_new": float(a[ok].mean()), "mean_old": float(b[ok].mean())})
V = pd.DataFrame(rows); CGT = pd.DataFrame(crow)
V.to_csv(OUTD / "sanity_val_agreement.csv", index=False); CGT.to_csv(OUTD / "sanity_cg_agreement.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(V.round(4).to_string(index=False)); print(CGT.round(4).to_string(index=False))

# ---- best epochs / manifest
eps = {}
for m in ["J_add", "L", "LJ"] + [f"expI_{g}" for g in GROUPS]:
    eps[m] = []
    for f in sorted(glob.glob(str(O / m / "models/*.pt"))):
        ck = torch.load(f, map_location="cpu"); eps[m].append({"file": Path(f).name, "seed": ck["seed"], "best_ep": ck["best_ep"], "es_auc": round(ck["es_auc"], 4)})
for m in ("U_frp", "U_frpp"):
    eps[m] = []
    for f in sorted(glob.glob(str(UD / m / "models/U*_s*.pt"))):
        ck = torch.load(f, map_location="cpu"); eps[m].append({"file": Path(f).name, "seed": ck["seed"], "best_ep": ck["best_ep"], "es_auc": round(ck["es_auc"], 4)})
json.dump(eps, open(OUTD / "best_epochs.json", "w"), indent=1)
for m, e in eps.items(): print(m, [(x["file"], x["best_ep"]) for x in e])

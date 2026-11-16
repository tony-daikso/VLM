"""Fine-tune pilot evaluation (A6000, CPU) on the CT-FM pilot rows (3000 train 5-fold OOF / 500 dev), same code as probe_ctfm.py.

Models: FT runs given on the command line (name=run_dir with oof_train.csv / dev_scores.csv logits), the 3k probes already
computed by the CT-FM pilot (owl3k, radar3k, ctfm3k = ctfm:units_s4), stacks (LR on logits, kind 'same', C=0.1, nested by fold):
  Q0 = owl3k + radar3k;  Q0+<FT>;  Q1 = Q0 + ctfm3k (recomputed);  S0 = 8 full-model bases;  S0+<FT>.
CI: patient bootstrap 1000 (radar_models.boot_weights, seed 0 OOF / 1 dev), deltas paired. Age-matched AUROC = radar_probe.matched_auc
(positive vs negatives within +-2 y), macro over classes.
Pre-registered gate (OOF only): FT alone OOF lung-6 >= .737  OR  (Q0+FT) - Q0 OOF macro >= .010 with 95% CI > 0.
dev is reported once, never used for a choice.  test_locked never read.
usage: python ft_eval.py --out DIR ts_C=runs/pilot_ts_C [ctfm_A=runs/pilot_ctfm_A]
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path.home() / "Desktop/Tony/VLM/ctrate_owl18"
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "ctfm/src"))
import probe_ctfm as PC  # noqa: E402
import radar_models as RM  # noqa: E402
from radar_probe import matched_auc  # noqa: E402
from make_labels_split import FINDINGS, ZH  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("runs", nargs="+")
a = ap.parse_args(); od = Path(a.out); od.mkdir(parents=True, exist_ok=True)
NF = len(FINDINGS); LUNG = PC.LUNG; li = [FINDINGS.index(f) for f in LUNG]
RES = ROOT / "ctfm/pilot/results"
lab = pd.read_csv(ROOT / "ctfm/pilot/labels_pilot.csv").set_index("volume")
sp = pd.read_csv(ROOT / "data/split.csv", usecols=["volume", "split", "fold", "patient_id", "age"]).set_index("volume")
assert set(sp.loc[lab.index, "split"]) <= {"train", "dev"}
runs = dict(r.split("=", 1) for r in a.runs)
FT = {}
for nm, d in runs.items():
    o = pd.read_csv(Path(d) / "oof_train.csv").set_index("volume"); v = pd.read_csv(Path(d) / "dev_scores.csv").set_index("volume")
    FT[nm] = (o, v)
vt = [x for x in lab.index[lab.split == "train"] if all(x in FT[n][0].index for n in FT)]
vd = [x for x in lab.index[lab.split == "dev"] if all(x in FT[n][1].index for n in FT)]
n_miss = dict(train=int((lab.split == "train").sum() - len(vt)), dev=int((lab.split == "dev").sum() - len(vd)))
Yt, Yd = lab.loc[vt, FINDINGS].values.astype(float), lab.loc[vd, FINDINGS].values.astype(float)
fold = lab.loc[vt, "fold"].values.astype(int)
sig = lambda z: 1 / (1 + np.exp(-z))
R = {}
for nm, (o, v) in FT.items():
    R[f"FT_{nm}"] = dict(oof=sig(o.loc[vt, FINDINGS].values), dev=sig(v.loc[vd, FINDINGS].values))
rd = lambda f, vols: pd.read_csv(RES / f).set_index("volume").loc[vols, FINDINGS].values.astype(float)
for k, f in (("owl3k", "owl3k"), ("radar3k", "radar3k"), ("ctfm3k", "ctfm_units_s4")):
    R[k] = dict(oof=rd(f"oof_{f}.csv", vt), dev=rd(f"dev_{f}.csv", vd))
for d in PC.BASES:
    R[f"full:{d.split('/')[-1]}"] = dict(oof=PC.read_scores(d, "oof", vt), dev=PC.read_scores(d, "dev", vd))
lg = RM.logit
Z = lambda ks, s: np.stack([lg(R[k][s]) for k in ks], 1)
fulls = [f"full:{d.split('/')[-1]}" for d in PC.BASES]
STK = {"Q0": ["owl3k", "radar3k"], "Q1": ["owl3k", "radar3k", "ctfm3k"], "S0": fulls}
for nm in FT:
    STK[f"Q0+{nm}"] = ["owl3k", "radar3k", f"FT_{nm}"]; STK[f"S0+{nm}"] = fulls + [f"FT_{nm}"]
if len(FT) > 1:
    STK["Q0+allFT"] = ["owl3k", "radar3k"] + [f"FT_{n}" for n in FT]; STK["S0+allFT"] = fulls + [f"FT_{n}" for n in FT]
for k, ks in STK.items():
    Po, Pd, _ = PC.stack(Z(ks, "oof"), Z(ks, "dev"), Yt, fold); R[k] = dict(oof=Po, dev=Pd)
Wo = RM.boot_weights(sp.loc[vt, "patient_id"].values, 1000, 0, "cpu"); Wd = RM.boot_weights(sp.loc[vd, "patient_id"].values, 1000, 1, "cpu")
show = [k for k in R if not k.startswith("full:")]
BO = {k: RM.boot_all(Yt, R[k]["oof"], Wo) for k in show}; BD = {k: RM.boot_all(Yd, R[k]["dev"], Wd) for k in show}
age_t, age_d = sp.loc[vt, "age"].values.astype(float), sp.loc[vd, "age"].values.astype(float)
au = PC.auroc
rows = []
for k in show:
    r = {"model": k}
    for s, Y, BB, ag in (("oof", Yt, BO, age_t), ("dev", Yd, BD, age_d)):
        P = R[k][s]
        pc = np.array([au(Y[:, f], P[:, f]) for f in range(NF)])
        r[f"{s}_macro"] = float(np.nanmean(pc)); r[f"{s}_lung6"] = float(pc[li].mean())
        r[f"{s}_macro_ci"] = np.percentile(np.nanmean(BB[k], 1), [2.5, 97.5]).round(4).tolist()
        r[f"{s}_lung6_ci"] = np.percentile(BB[k][:, li].mean(1), [2.5, 97.5]).round(4).tolist()
        r[f"{s}_age_matched"] = float(np.nanmean([matched_auc(Y[:, f], P[:, f], ag) for f in range(NF)]))
        for f in range(NF): r[f"{s}_{FINDINGS[f]}"] = float(pc[f])
    rows.append(r)
res = pd.DataFrame(rows).set_index("model"); res.to_csv(od / "results.csv")
pairs = []
for nm in FT:
    pairs += [(f"Q0+{nm}", "Q0"), (f"S0+{nm}", "S0"), (f"FT_{nm}", "ctfm3k"), (f"FT_{nm}", "owl3k"), (f"FT_{nm}", "radar3k"), (f"Q0+{nm}", "Q1")]
if len(FT) > 1: pairs += [("Q0+allFT", "Q0"), ("S0+allFT", "S0")]
pairs += [("Q1", "Q0")]
dl = []
for x, y in pairs:
    for s, BB in (("oof", BO), ("dev", BD)):
        d = BB[x] - BB[y]
        row = {"pair": f"{x} - {y}", "set": s, "macro": res.loc[x, f"{s}_macro"] - res.loc[y, f"{s}_macro"],
               "macro_ci": np.percentile(np.nanmean(d, 1), [2.5, 97.5]).round(4).tolist(),
               "lung6": res.loc[x, f"{s}_lung6"] - res.loc[y, f"{s}_lung6"],
               "lung6_ci": np.percentile(d[:, li].mean(1), [2.5, 97.5]).round(4).tolist(),
               "age_matched": res.loc[x, f"{s}_age_matched"] - res.loc[y, f"{s}_age_matched"]}
        for f in range(NF):
            row[FINDINGS[f]] = res.loc[x, f"{s}_{FINDINGS[f]}"] - res.loc[y, f"{s}_{FINDINGS[f]}"]
            row[f"ci_{FINDINGS[f]}"] = np.percentile(d[:, f], [2.5, 97.5]).round(4).tolist()
        dl.append(row)
dlt = pd.DataFrame(dl); dlt.to_csv(od / "deltas.csv", index=False)
gate = {}
for nm in FT:
    q = dlt[(dlt.pair == f"Q0+{nm} - Q0") & (dlt.set == "oof")].iloc[0]
    c1 = res.loc[f"FT_{nm}", "oof_lung6"] >= .737
    c2 = (q.macro >= .010) and (q.macro_ci[0] > 0)
    gate[nm] = dict(ft_oof_lung6=round(float(res.loc[f"FT_{nm}", "oof_lung6"]), 4), cond1_lung6_ge_737=bool(c1),
                    q0ft_minus_q0_oof_macro=round(float(q.macro), 4), ci=q.macro_ci, cond2=bool(c2), PASS=bool(c1 or c2))
json.dump(dict(gate=gate, n_train=len(vt), n_dev=len(vd), missing=n_miss, runs=runs), open(od / "gate.json", "w"), indent=1)

# ---- report (Traditional Chinese)
f3 = lambda v: f"{v:.3f}".replace("0.", ".", 1) if v >= 0 else f"−{abs(v):.3f}".replace("0.", ".", 1)
sg = lambda v: ("+" if v >= 0 else "−") + f"{abs(v):.3f}".replace("0.", ".", 1)
ci = lambda c: f"[{sg(c[0])}, {sg(c[1])}]"
L = ["# 端到端微調 pilot（3,000 train 5-fold OOF／500 dev）", "",
     f"列數：train {len(vt)}、dev {len(vd)}（缺分數：{n_miss}）。dev 只報告一次；選擇只看 OOF；test_locked 未讀。", "",
     "## 閘門（事先寫定，只看 OOF）", "", "| 模型 | FT 單獨 OOF 肺部 6 類 | ≥ .737 | Q0+FT − Q0 OOF macro [95% CI] | ≥ .010 且 CI>0 | 結果 |", "|---|---|---|---|---|---|"]
for nm, g in gate.items():
    L.append(f"| {nm} | {f3(g['ft_oof_lung6'])} | {'是' if g['cond1_lung6_ge_737'] else '否'} | {sg(g['q0ft_minus_q0_oof_macro'])} {ci(g['ci'])} | {'是' if g['cond2'] else '否'} | **{'通過' if g['PASS'] else '未通過'}** |")
L += ["", "## macro（95% CI）與年齡配對 AUROC", "", "| 模型 | OOF macro | dev macro | OOF 肺部 6 類 | dev 肺部 6 類 | OOF 年齡配對 | dev 年齡配對 |", "|---|---|---|---|---|---|---|"]
for k in show:
    r = res.loc[k]
    L.append(f"| {k} | {f3(r.oof_macro)} [{f3(r.oof_macro_ci[0])}, {f3(r.oof_macro_ci[1])}] | {f3(r.dev_macro)} [{f3(r.dev_macro_ci[0])}, {f3(r.dev_macro_ci[1])}] | "
             f"{f3(r.oof_lung6)} | {f3(r.dev_lung6)} | {f3(r.oof_age_matched)} | {f3(r.dev_age_matched)} |")
L += ["", "## 配對 Δ（95% CI）", "", "| 比較 | 集合 | macro | 肺部 6 類 | 年齡配對 macro |", "|---|---|---|---|---|"]
for _, r in dlt.iterrows():
    L.append(f"| {r.pair} | {r.set} | {sg(r.macro)} {ci(r.macro_ci)} | {sg(r.lung6)} {ci(r.lung6_ci)} | {sg(r.age_matched)} |")
cols = [f"FT_{n}" for n in FT] + ["ctfm3k", "owl3k", "radar3k", "Q0"] + [f"Q0+{n}" for n in FT] + ["S0"] + [f"S0+{n}" for n in FT]
for s in ("oof", "dev"):
    L += ["", f"## 逐類 {s.upper()} AUROC", "", "| 疾病 | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for f in FINDINGS:
        L.append(f"| {ZH[f]} | " + " | ".join(f3(res.loc[c, f'{s}_{f}']) for c in cols) + " |")
(od / "report.md").write_text("\n".join(L) + "\n")
print(json.dumps(gate, ensure_ascii=False, indent=1))
print("DONE")

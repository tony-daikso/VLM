#!/usr/bin/env python3
"""Atelectasis 5 mm ladder (2026-11-25, Notion new format).  CPU only, reads existing 5 mm scores; the only new fit is the
ablation 'stkSev without lobe' (binary LR on log R3 + logit s5, same folds / C / weighting as stkSev_lobe).
Rows: base(OWL)=all5mm U4 E0 (atelectasis column of E0__sel = E0 mean run, verified), base(RADAR)=all5mm U3 lin_gate,
stack_radar5_owl3, opt6 final s5, R3 v2, lobe GBM alone, stack without lobe (ablation), final stkSev_lobe.
Labels: atel3 v2 (S1 main, S2, S3), v7_atel binary.  OOF = train 5-fold, dev = full refit (direction only).
Patient bootstrap 1000 (same seeds as atel5_pure: OOF 0, dev 1), age-matched +-2 y.  test_locked / official valid never read."""
import os, sys, json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore")
O = "/media/daikso/Tony/CT-rate/owl18"; A5 = O + "/all5mm"; R5 = O + "/redo5mm/atelectasis"
sys.path.insert(0, O + "/atelectasis_analysis/src")
from at_common import auroc, boot_counts, logit  # noqa: E402

NB = 1000
SP = pd.read_csv(O + "/split.csv", index_col="volume"); SP = SP[SP.split.isin(["train", "dev"])]
vols = SP.index.values; assert len(vols) == 23868
trm = (SP.split == "train").values; dvm = (SP.split == "dev").values
fold = np.where(trm, SP.fold.fillna(-1).values, -1).astype(int); folds = sorted(set(fold[trm]))
age = SP.age.values.astype(float); pid = SP.patient_id.values
A3 = pd.read_csv(O + "/atelectasis_relabel/atel3/labels_atel3_v2.csv", index_col="volume").reindex(vols)
y3 = A3.atel3.values.astype(float)
L7 = pd.read_csv(O + "/atelectasis_relabel/labels/labels_disease18_v7_atel.csv", index_col="volume").reindex(vols)
y7 = L7["atelectasis"].values.astype(float)


def rs(p, col="atelectasis"):
    o = pd.read_csv(p + "/oof_scores.csv").set_index("volume"); d = pd.read_csv(p + "/dev_scores.csv").set_index("volume")
    assert set(o.index) == set(vols[trm]) and set(d.index) == set(vols[dvm]), p
    return pd.concat([o[col], d[col]]).reindex(vols).values.astype(float)


U4 = A5 + "/heads/U4_owl_probe/out5mm"
owl = rs(U4 + "/E0__sel__stdunit")
meta = json.load(open(U4 + "/E0__sel__stdunit/meta.json")); assert meta["chosen"]["atelectasis"] == "mean"
match = {}
for v in ("v6", "v61", "v61own"):
    try:
        match[v] = float(np.nanmax(np.abs(rs(f"{U4}/{v}/runs/E0__mean__stdunit") - owl)))
    except Exception as e:
        match[v] = str(e)[:60]
print("E0 sel atelectasis vs E0 mean runs, max |diff|:", match, flush=True)
rad = rs(A5 + "/heads/U3_radar_base/out5mm/lin_gate")
fin = R5 + "/opt6_5mm/final"
o = pd.read_csv(fin + "/stack_radar5_owl3_oof_scores.csv").set_index("volume")["atelectasis"]
d = pd.read_csv(fin + "/stack_radar5_owl3_dev_scores.csv").set_index("volume")["atelectasis"]
stk = pd.concat([o, d]).reindex(vols).values.astype(float)
W = pd.read_csv(R5 + "/work/scores_5mm.csv", index_col=0).reindex(vols)
assert (W.split.values == SP.split.values).all()
s5 = W.s5.values; R3 = W[["r3_p0", "r3_p1", "r3_p2"]].values; g3 = W.lobeG3_p2.values; g3a = W.lobeG3_any.values; fs = W["stack"].values
for a in (owl, rad, stk, s5, g3, fs):
    assert np.isfinite(a).all()

# ablation: stkSev without lobe inputs (same recipe as stkSev_lobe minus the 3 lobe logits)
Xn = np.c_[np.log(R3 + 1e-6), logit(s5)]; sn = np.isin(y3, [0, 2]); NOL = np.full(len(vols), np.nan)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=4000))


for k in folds:
    fr = trm & (fold != k) & sn; rr = trm & (fold == k)
    NOL[rr] = lr().fit(Xn[fr], (y3[fr] == 2).astype(int)).predict_proba(Xn[rr])[:, 1]
NOL[dvm] = lr().fit(Xn[trm & sn], (y3[trm & sn] == 2).astype(int)).predict_proba(Xn[dvm])[:, 1]

ROWS = [("1", "base(OWL)", {"sev": owl, "any": owl, "bin": owl}),
        ("2", "base(RADAR)", {"sev": rad, "any": rad, "bin": rad}),
        ("3", "stack_radar5_owl3", {"sev": stk, "any": stk, "bin": stk}),
        ("4", "opt6 final（s5）", {"sev": s5, "any": s5, "bin": s5}),
        ("5", "R3 v2 三類", {"sev": R3[:, 2], "any": R3[:, 1] + R3[:, 2], "bin": R3[:, 1] + R3[:, 2]}),
        ("6", "肺葉 GBM（單獨）", {"sev": g3, "any": g3a, "bin": g3a}),
        ("7a", "堆疊不含肺葉（消融）", {"sev": NOL, "any": NOL, "bin": NOL}),
        ("7", "最終 stkSev_lobe", {"sev": fs, "any": fs, "bin": fs})]
PAIRS = [("3", "1"), ("3", "2"), ("4", "3"), ("5", "4"), ("7", "5"), ("7", "7a"), ("7a", "5"), ("7", "6"), ("7", "1"), ("7", "2"), ("1", "2")]


class AgeM:
    def __init__(self, y, s, age, tol=2):
        ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(age); self.idx = np.where(ok)[0]
        y, s, age = y[ok], s[ok], age[ok].astype(int); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]; self.g = []
        for a in np.unique(age[pos]):
            p = pos[age[pos] == a]; n = neg[np.abs(age[neg] - a) <= tol]
            if len(n):
                n = n[np.argsort(s[n], kind="mergesort")]; sv = s[n]
                self.g.append((p, n, np.searchsorted(sv, s[p], "left"), np.searchsorted(sv, s[p], "right")))

    def __call__(self, w=None):
        w = np.ones(len(self.idx)) if w is None else np.asarray(w, float)[self.idx]; num = den = 0.0
        for p, n, lo, hi in self.g:
            cw = np.r_[0.0, np.cumsum(w[n])]; wp = w[p]
            num += (wp * (cw[lo] + .5 * (cw[hi] - cw[lo]))).sum(); den += wp.sum() * cw[-1]
        return num / den if den else np.nan


Y6 = pd.read_csv(A5 + "/heads/U5_opt6/data5mm/labels_traindev.csv", index_col="volume").reindex(vols)
nope = Y6["pleural_effusion"].values != 1
PAS = {"detail type＝passive_compressive", "字眼：被動／壓迫性"}
LOBAR = (~A3.reason.isin(PAS).values) & (A3.v2_change.fillna("").values == "")


def targets(msk):
    a = y3[msk]; npe = nope[msk]; lob = LOBAR[msk]
    return [("S1b", "sev", np.where((a == 2) & npe, 1, np.where((a == 0) & npe, 0, np.nan))),
            ("lobar_noPE", "sev", np.where((a == 2) & npe & lob, 1, np.where((a == 0) & npe, 0, np.nan)))]


out, dl = [], []
for split, msk, seed in (("OOF", trm, 0), ("dev", dvm, 1)):
    Wb = boot_counts(pid[msk], NB, seed); ag = age[msk]
    for met, key, yy in targets(msk):
        bs = {}
        for rid, nm, sc in ROWS:
            s = sc[key][msk]; ba = np.array([auroc(yy, s, w) for w in Wb]); bs[rid] = ba
            r = {"split": split, "metric": met, "row": rid, "model": nm, "pos": int(np.nansum(yy == 1)), "neg": int(np.nansum(yy == 0)),
                 "auroc": auroc(yy, s), "lo": np.nanpercentile(ba, 2.5), "hi": np.nanpercentile(ba, 97.5)}
            if met == "S1b":
                am = AgeM(yy, s, ag); bm = np.array([am(w) for w in Wb])
                r.update(agem=am(), agem_lo=np.nanpercentile(bm, 2.5), agem_hi=np.nanpercentile(bm, 97.5))
            out.append(r)
        for a_, b_ in PAIRS:
            dd = bs[a_] - bs[b_]
            dl.append({"split": split, "metric": met, "pair": f"{a_}-{b_}", "delta_point": [r for r in out if r["split"] == split and r["metric"] == met and r["row"] == a_][0]["auroc"]
                       - [r for r in out if r["split"] == split and r["metric"] == met and r["row"] == b_][0]["auroc"],
                       "delta_boot_mean": float(np.nanmean(dd)), "lo": np.nanpercentile(dd, 2.5), "hi": np.nanpercentile(dd, 97.5)})
        print(split, met, "done", flush=True)
R = pd.DataFrame(out); D = pd.DataFrame(dl)
os.makedirs(R5 + "/tables", exist_ok=True)
R.to_csv(R5 + "/tables/ladder_5mm_s1b.csv", index=False, float_format="%.6f")
D.to_csv(R5 + "/tables/ladder_5mm_s1b_deltas.csv", index=False, float_format="%.6f")
pd.set_option("display.width", 250)
print(R.round(3).to_string()); print(D.round(3).to_string())

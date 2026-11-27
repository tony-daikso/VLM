"""Full-data fold-0 fine-tune evaluation (A6000, CPU).  Pre-registered (logs/full_fold0_protocol.md); test_locked never read.
Rows: fold-0 train rows (OOF of the fold-0 model, never trained on) and all dev rows (reported once).
Stacks (LR on logits, kind 'same', C=0.1, as the official stack) fitted with a patient-grouped 5-fold CV *inside* the fold-0
rows (rng 11) -> nested OOF on fold-0 rows; dev = stacker fitted on all fold-0 rows.
  S0 = the 8 official bases (stack_radar5_owl3 inputs; 21k-trained OOF / dev scores);  S0+FT = S0 + fine-tuned TS297 logits.
  Context only: official stack_radar5_owl3 scores on the same rows (stacker fitted on 21k).
CI: patient bootstrap 1000 (radar_models.boot_weights, seed 0 fold-0 rows / 1 dev), paired deltas.
Criterion (fold-0 OOF rows only): (S0+FT) - S0 macro >= +.005 with 95% CI > 0, OR any class >= +.02 with 95% CI > 0.
usage: python ft_eval_fold0.py --run runs/full_ts_C_f0 --out runs/eval_full_f0
ft_eval_all.py (Nano5 5-fold run): identical code, rows = ALL train rows (OOF of the 5 fold models: oof_train.csv) and dev
(dev_scores.csv = mean of the 5 fold models' dev logits); nested stacking = patient-grouped 5-fold inside all train rows (rng 11)."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import os
ROOT = Path(os.environ.get("FT_ROOT", str(Path.home() / "Desktop/Tony/VLM/ctrate_owl18")))   # A6000 default; CT-rate: FT_ROOT=/media/daikso/Tony/CT-rate/owl18
for d in os.environ.get("FT_SRC", f"{ROOT / 'src'}:{ROOT / 'ctfm/src'}").split(":"): sys.path.insert(0, d)
SPLIT = os.environ.get("FT_SPLIT", str(ROOT / "data/split.csv"))
import probe_ctfm as PC  # noqa: E402
PC.ROOT = ROOT  # base score paths (PC.read_scores) are relative to ROOT
import radar_models as RM  # noqa: E402
from radar_probe import matched_auc  # noqa: E402
from make_labels_split import FINDINGS, ZH  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--labels", default="ft_labels_full.csv")
a = ap.parse_args(); od = Path(a.out); od.mkdir(parents=True, exist_ok=True)
NF = len(FINDINGS); li = [FINDINGS.index(f) for f in PC.LUNG]; FOCUS = ["consolidation", "lung_opacity"]
lab = pd.read_csv(a.labels).set_index("volume"); assert set(lab.split) <= {"train", "dev"}
sp = pd.read_csv(SPLIT, usecols=["volume", "split", "patient_id", "age"]).set_index("volume")
o = pd.read_csv(Path(a.run) / "oof_train.csv").set_index("volume"); v = pd.read_csv(Path(a.run) / "dev_scores.csv").set_index("volume")
vt = [x for x in lab.index[lab.split == "train"]]; vd = list(lab.index[lab.split == "dev"])
assert set(vt) == set(o.index) and set(vd) <= set(v.index), "FT scores do not cover train / dev rows"
Yt, Yd = lab.loc[vt, FINDINGS].values.astype(float), lab.loc[vd, FINDINGS].values.astype(float)
pid = sp.loc[vt, "patient_id"].values; up = np.unique(pid)
gmap = dict(zip(np.random.default_rng(11).permutation(up), np.arange(len(up)) % 5)); ifold = np.array([gmap[p] for p in pid])
sig = lambda z: 1 / (1 + np.exp(-z)); lg = RM.logit
R = {"FT": dict(oof=sig(o.loc[vt, FINDINGS].values), dev=sig(v.loc[vd, FINDINGS].values))}
fulls = []
for d in PC.BASES:
    k = "base:" + d.split("/")[-1]; fulls.append(k); R[k] = dict(oof=PC.read_scores(d, "oof", vt), dev=PC.read_scores(d, "dev", vd))
R["official_stack"] = dict(oof=PC.read_scores(PC.STACK_REF, "oof", vt), dev=PC.read_scores(PC.STACK_REF, "dev", vd))
Z = lambda ks, s: np.stack([lg(R[k][s]) for k in ks], 1)
for nm, ks in (("S0", fulls), ("S0+FT", fulls + ["FT"])):
    Po, Pd, _ = PC.stack(Z(ks, "oof"), Z(ks, "dev"), Yt, ifold); R[nm] = dict(oof=Po, dev=Pd)
show = ["FT", "S0", "S0+FT", "official_stack"] + fulls
np.savez(od / "row_scores.npz", vt=np.array(vt), vd=np.array(vd), **{f"{k}|{s_}": R[k][s_] for k in ["FT", "S0", "S0+FT", "official_stack"] for s_ in ("oof", "dev")})
Wo = RM.boot_weights(pid, 1000, 0, "cpu"); Wd = RM.boot_weights(sp.loc[vd, "patient_id"].values, 1000, 1, "cpu")
BO = {k: RM.boot_all(Yt, R[k]["oof"], Wo) for k in show}; BD = {k: RM.boot_all(Yd, R[k]["dev"], Wd) for k in show}
age_t, age_d = sp.loc[vt, "age"].values.astype(float), sp.loc[vd, "age"].values.astype(float)
res = {}
for k in show:
    r = {}
    for s, Y, BB, ag in (("oof", Yt, BO, age_t), ("dev", Yd, BD, age_d)):
        pc = np.array([PC.auroc(Y[:, f], R[k][s][:, f]) for f in range(NF)])
        r.update({f"{s}_macro": float(np.nanmean(pc)), f"{s}_lung6": float(pc[li].mean()),
                  f"{s}_macro_ci": np.percentile(np.nanmean(BB[k], 1), [2.5, 97.5]).round(4).tolist(),
                  f"{s}_age_matched": float(np.nanmean([matched_auc(Y[:, f], R[k][s][:, f], ag) for f in range(NF)]))})
        for f in range(NF): r[f"{s}_{FINDINGS[f]}"] = float(pc[f])
    res[k] = r
pd.DataFrame(res).T.to_csv(od / "results.csv")
D = {}
for s, BB in (("oof", BO), ("dev", BD)):
    d = BB["S0+FT"] - BB["S0"]
    D[s] = dict(macro=res["S0+FT"][f"{s}_macro"] - res["S0"][f"{s}_macro"], macro_ci=np.percentile(np.nanmean(d, 1), [2.5, 97.5]).round(4).tolist(),
                age_matched=res["S0+FT"][f"{s}_age_matched"] - res["S0"][f"{s}_age_matched"],
                cls={FINDINGS[f]: dict(d=res["S0+FT"][f"{s}_{FINDINGS[f]}"] - res["S0"][f"{s}_{FINDINGS[f]}"],
                                       ci=np.percentile(d[:, f], [2.5, 97.5]).round(4).tolist()) for f in range(NF)})
c1 = D["oof"]["macro"] >= .005 and D["oof"]["macro_ci"][0] > 0
hit = [f for f, x in D["oof"]["cls"].items() if x["d"] >= .02 and x["ci"][0] > 0]
gate = dict(cond_macro=bool(c1), classes_ge_02=hit, PASS=bool(c1 or hit), n_fold0=len(vt), n_dev=len(vd))
json.dump(dict(gate=gate, delta=D), open(od / "gate.json", "w"), indent=1)
f3 = lambda x: f"{x:.3f}".replace("0.", ".", 1)
sg = lambda x: ("+" if x >= 0 else "−") + f"{abs(x):.3f}".replace("0.", ".", 1)
ci = lambda c: f"[{sg(c[0])}, {sg(c[1])}]"
L = ["# 全量 TS297 微調 5 fold（OOF＝全部 train 列；dev 為 5 個 fold 模型平均，只報一次）", "",
     f"全部 train 列 {len(vt)}、dev {len(vd)}。堆疊在全部 train 列內做依病人 5-fold 巢狀擬合（C=0.1，kind same）；dev 用全部 train 列擬合的堆疊器。test_locked 未讀。", "",
     "## 判準（事先寫定，同一套判準套用到全部 OOF 列）", "",
     f"- S0+FT − S0 macro：{sg(D['oof']['macro'])} {ci(D['oof']['macro_ci'])}（門檻 ≥ +.005 且 CI>0）→ {'是' if c1 else '否'}",
     f"- 任一類 ≥ +.02 且 CI>0：{'、'.join(ZH[f] for f in hit) if hit else '無'}",
     f"- **結果：{'通過' if gate['PASS'] else '未通過'}**", "",
     "## macro 與年齡配對", "", "| 模型 | 全部 OOF macro [95% CI] | dev macro [95% CI] | OOF 肺部 6 類 | OOF 年齡配對 | dev 年齡配對 |", "|---|---|---|---|---|---|"]
for k in ["FT", "S0", "S0+FT", "official_stack"]:
    r = res[k]
    L.append(f"| {k} | {f3(r['oof_macro'])} [{f3(r['oof_macro_ci'][0])}, {f3(r['oof_macro_ci'][1])}] | {f3(r['dev_macro'])} [{f3(r['dev_macro_ci'][0])}, {f3(r['dev_macro_ci'][1])}] | "
             f"{f3(r['oof_lung6'])} | {f3(r['oof_age_matched'])} | {f3(r['dev_age_matched'])} |")
L += ["", f"dev：S0+FT − S0 macro {sg(D['dev']['macro'])} {ci(D['dev']['macro_ci'])}；年齡配對 Δ OOF {sg(D['oof']['age_matched'])}、dev {sg(D['dev']['age_matched'])}", "",
      "## 逐類（重點：實質化、肺浸潤）", "", "| 疾病 | FT 單獨 OOF | S0 OOF | S0+FT OOF | Δ OOF [95% CI] | S0 dev | S0+FT dev | Δ dev [95% CI] |", "|---|---|---|---|---|---|---|---|"]
for f in FOCUS + [x for x in FINDINGS if x not in FOCUS]:
    L.append(f"| {'**' + ZH[f] + '**' if f in FOCUS else ZH[f]} | {f3(res['FT']['oof_' + f])} | {f3(res['S0']['oof_' + f])} | {f3(res['S0+FT']['oof_' + f])} | "
             f"{sg(D['oof']['cls'][f]['d'])} {ci(D['oof']['cls'][f]['ci'])} | {f3(res['S0']['dev_' + f])} | {f3(res['S0+FT']['dev_' + f])} | {sg(D['dev']['cls'][f]['d'])} {ci(D['dev']['cls'][f]['ci'])} |")
(od / "report.md").write_text("\n".join(L) + "\n")
print(json.dumps(gate, ensure_ascii=False)); print("DONE")

#!/usr/bin/env python3
"""Builds a label root for re-running the EXISTING base-model code (radar_probe.py organ_gate, radar_models.py nn / xgb /
stack, owl_probe.py E2 + stack) on the two cumulative nodule heads instead of the 18 findings:
  task nod_any = head A (可能+確定 vs 陰性), task nod_def = head B (確定 vs 可能+陰性); uncertain = NaN (masked).
The code is copied from the A6000 backup unchanged except for these patches (each asserted):
  make_labels_split.py   -> FINDINGS = [nod_any, nod_def] (+ ZH); nothing else is imported from it
  radar_models.py        -> ROOT from env N3_ROOT; load_data: test_locked rows dropped (te = empty) and only the
                            train/dev rows of the h5 are read (sorted index read instead of reading all rows)
  owl_probe.py           -> load_rows takes the volume list from the cached emb_matrix.npz instead of listing the
                            per-window emb directories (those directories also hold test_locked files)
  finding_organ_map_chest.yaml -> nod_any / nod_def = the lung_nodule entry (5 lobes, agg max)
labels_disease18.csv of the root holds train/dev rows only: volume, official_split, nod_any, nod_def, off_nod_any,
off_nod_def (off_* = official CT-RATE lung nodule label, both columns; reporting only).
"""
import os
import shutil
import sys

import pandas as pd
import yaml

B = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18"
O3 = "/media/daikso/Tony/CT-rate/owl18/nodule3"
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(O3, "root")
for d in ("src", "data", "owl_probe/config", "owl_probe/full/cache", "radar_models", "radar_probe"):
    os.makedirs(os.path.join(R, d), exist_ok=True)


def patch(src, dst, reps):
    s = open(src).read()
    for a, b in reps:
        assert s.count(a) == 1, (src, a[:60], s.count(a))
        s = s.replace(a, b)
    open(dst, "w").write(s)


open(os.path.join(R, "src", "make_labels_split.py"), "w").write(
    '"""nodule3 root: the two cumulative lung-nodule heads replace the 18 findings."""\n'
    'ZH = {"nod_any": "肺結節（任何：可能＋確定）", "nod_def": "肺結節（確定 ≥5 mm）"}\nFINDINGS = list(ZH)\n')
shutil.copy(os.path.join(B, "src", "radar_probe.py"), os.path.join(R, "src", "radar_probe.py"))
patch(os.path.join(B, "src", "radar_models.py"), os.path.join(R, "src", "radar_models.py"), [
    ('ROOT = os.path.expanduser("~/Desktop/Tony/VLM/ctrate_owl18")',
     'ROOT = os.environ.get("N3_ROOT") or os.path.expanduser("~/Desktop/Tony/VLM/ctrate_owl18")'),
    ('te = spl[spl["split"] == "test_locked"].reset_index(drop=True)                 # labels never read',
     'te = spl.iloc[:0].copy()   # nodule3: test_locked rows are NOT loaded at all (no features, no inference)'),
    ('''            Pall = h["organ_present"][:]
            D.W = h["whole_emb"][:][pos].astype(np.float32)
            Pm = Pall[pos]
            keep = np.where(Pm[D.tr].mean(0) >= 0.5)[0]
            D.E = h["organ_emb"][:][pos][:, keep].astype(np.float32)''',
     '''            o = np.argsort(pos); sp = pos[o]          # nodule3: read only these rows (sorted), never the others
            D.W = np.empty((len(pos), h["whole_emb"].shape[1]), np.float32); D.W[o] = h["whole_emb"][sp]
            Pm = np.empty((len(pos), h["organ_present"].shape[1]), bool); Pm[o] = h["organ_present"][sp]
            keep = np.where(Pm[D.tr].mean(0) >= 0.5)[0]
            D.E = np.empty((len(pos), len(keep), h["organ_emb"].shape[2]), np.float32)
            for i in range(0, len(sp), 2048):
                D.E[o[i:i + 2048]] = h["organ_emb"][sp[i:i + 2048]][:, keep]'''),
    ('''    model.eval()
    return torch.cat([torch.sigmoid(model(feat(idx[i:i + 2048]))) for i in range(0, len(idx), 2048)]).cpu().numpy()''',
     '''    model.eval()
    if len(idx) == 0:          # nodule3: no test_locked rows
        return np.zeros((0, NF), np.float32)
    return torch.cat([torch.sigmoid(model(feat(idx[i:i + 2048]))) for i in range(0, len(idx), 2048)]).cpu().numpy()'''),
    ('''    ddv, dte = dmat(pf(D.W, D.E, D.Pm, D.dv), D.dv), dmat(pf(D.W, D.E, D.Pm, D.te), D.te)''',
     '''    ddv = dmat(pf(D.W, D.E, D.Pm, D.dv), D.dv)   # nodule3: no test_locked rows'''),
    ('''        p_dev[:, f], p_te[:, f] = b.predict(ddv), b.predict(dte)''',
     '''        p_dev[:, f] = b.predict(ddv)'''),
])
bo = os.path.join(R, "data", "baseline_organ_gate")
if not os.path.exists(bo):
    os.symlink(os.path.join(R, "radar_probe", "organ_gate"), bo)
patch(os.path.join(B, "owl_probe", "owl_probe.py"), os.path.join(R, "owl_probe", "owl_probe.py"), [
    ('''    have = None
    for k in wkeys:
        s = {f[:-4] for f in os.listdir(os.path.join(emb_dir, k)) if f.endswith(".npz") and not f.endswith(".tmp.npz")}
        have = s if have is None else have & s''',
     '''    # nodule3: the volume list comes from the cached matrix (train+dev only); the emb dirs are not listed
    have = set(np.load(os.path.join(OP, "full", "cache", "emb_matrix.npz"))["vol"].astype(str))'''),
])
for f in ("organ_map_chest.yaml", "windows_chest.yaml"):
    shutil.copy(os.path.join(B, "owl_probe", "config", f), os.path.join(R, "owl_probe", "config", f))
fm = yaml.safe_load(open(os.path.join(B, "owl_probe", "config", "finding_organ_map_chest.yaml")))
yaml.safe_dump({"nod_any": fm["lung_nodule"], "nod_def": fm["lung_nodule"]},
               open(os.path.join(R, "owl_probe", "config", "finding_organ_map_chest.yaml"), "w"), allow_unicode=True)
cache = os.path.join(R, "owl_probe", "full", "cache", "emb_matrix.npz")
if not os.path.exists(cache):
    os.symlink(os.path.join(B, "owl_probe", "full", "cache", "emb_matrix.npz"), cache)
for f in ("ctrate_radar.h5", "split.csv"):
    p = os.path.join(R, "data", f)
    if not os.path.exists(p):
        os.symlink(os.path.join(B, "data", f), p)

L = pd.read_csv(os.path.join(O3, "labels", "labels_nodule3_train_dev.csv"))
keep = set(L.volume)
lp = os.path.join(B, "data", "labels_disease18.csv")
vcol = pd.read_csv(lp, usecols=["volume"])["volume"]
off = pd.read_csv(lp, skiprows=[i + 1 for i, v in enumerate(vcol) if v not in keep],
                  usecols=["volume", "official_split", "lung_nodule", "off_lung_nodule"]).set_index("volume").loc[L.volume]
assert ((off.lung_nodule.values == L.y_any.values) | (off.lung_nodule.isna().values & L.y_any.isna().values)).all()
out = pd.DataFrame({"volume": L.volume.values, "official_split": off.official_split.values,
                    "nod_any": L.y_any.values, "nod_def": L.y_def.values,
                    "off_nod_any": off.off_lung_nodule.values, "off_nod_def": off.off_lung_nodule.values})
for c in ("nod_any", "nod_def", "off_nod_any", "off_nod_def"):
    out[c] = out[c].astype("Int64")
out.to_csv(os.path.join(R, "data", "labels_disease18.csv"), index=False)
print("root ready", R, out.shape, out[["nod_any", "nod_def"]].mean().round(3).to_dict())

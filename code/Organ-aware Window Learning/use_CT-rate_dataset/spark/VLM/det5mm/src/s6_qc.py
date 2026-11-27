"""det5mm step 6: QC of the thin-slice answers and the nnU-Net raw dataset.
  stats   : per case (labels15 npz) -> qc/mask_stats.csv ; summary -> qc/mask_summary.json
            n comps of mask (P>.5) and of argmax==nodule (nodule_feats definition), max equivalent diameter (eqd, mm),
            max extent (mm); share of cases with >=1 nodule, count / size distributions
  native  : 10 ids also in owl18/nodule_feats (native-resolution TS run) -> qc/native_cmp.csv (n comps, n>=3 mm, max eqd)
            needs qc/native_ref/<id>.npz (copied from CT-rate nodule_feats/cases, read only)
  roundtrip: imagesTr / labelsTr read back with Dataset913's reader (NibabelIOWithReorient) == thick_slab(C) / label
  png     : 6 cases with nodules (sizes spread), 2 rows (axial + coronal through the largest nodule) x 3 columns
            (thin 1.5 mm C | simulated 5 mm (imagesTr) | thin + labelsTr overlay) -> qc/case_<id>.png
usage: python s6_qc.py lists/batch1_5k.csv [--native-ids-out lists/qc_native10.txt]
"""
import json
import os
import sys
from pathlib import Path

D = Path(os.environ.get("DET5", str(Path.home() / "Desktop/Tony/VLM/det5mm")))
os.environ.setdefault("NE_CACHE", str(D / "cache"))
os.environ.setdefault("NE_OUT", str(D))
os.environ.setdefault("NE_SPLIT", "/nonexistent")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import ne_stage2_copy as NE  # noqa: E402

DS = "Dataset951_CTRATE5mmNod"
RAW, LAB, QC = D / "nnUNet_raw" / DS, D / "labels15", D / "qc"
QC.mkdir(exist_ok=True)
sel = pd.read_csv(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "all"


def summ(c):
    c = c.reshape(-1, 12)
    eq, ex = c[:, 2], c[:, 8]
    return dict(n=len(c), n3=int((eq >= 3).sum()), n5=int((eq >= 5).sum()), n10=int((eq >= 10).sum()),
                maxd=float(eq.max()) if len(c) else 0.0, maxext=float(ex.max()) if len(c) else 0.0)


# ---------------------------------------------------------------- stats
rows = []
for v in sel.volume:
    p = LAB / f"{v}.npz"
    if not p.exists():
        continue
    z = np.load(p)
    r = dict(volume=v)
    r.update({"p05_" + k: x for k, x in summ(z["comps_p05"]).items()})
    r.update({"am_" + k: x for k, x in summ(z["comps"]).items()})
    e = json.loads(str(z["extra"]))
    r.update(pmax=e["pmax_all"], n_mask_vox=e["n_mask"], lung_ml=e["n_lung"] * 1.5 ** 3 / 1000)
    rows.append(r)
S = pd.DataFrame(rows)
S.to_csv(QC / "mask_stats.csv", index=False)
n = len(S)
summary = dict(n_cases=n)
for pre in ("p05", "am"):
    pos = S[S[f"{pre}_n"] > 0]
    summary[pre] = dict(
        cases_with_nodule=int(len(pos)), frac=round(len(pos) / max(n, 1), 4),
        cases_with_ge3mm=int((S[f"{pre}_n3"] > 0).sum()), cases_with_ge5mm=int((S[f"{pre}_n5"] > 0).sum()),
        cases_with_ge10mm=int((S[f"{pre}_n10"] > 0).sum()),
        count_per_case_hist={str(k): int(v) for k, v in S[f"{pre}_n"].clip(upper=10).value_counts().sort_index().items()},
        count_per_pos_case=dict(mean=round(float(pos[f"{pre}_n"].mean()), 2) if len(pos) else None,
                                median=float(pos[f"{pre}_n"].median()) if len(pos) else None,
                                p90=float(pos[f"{pre}_n"].quantile(.9)) if len(pos) else None, max=int(pos[f"{pre}_n"].max()) if len(pos) else None),
        max_eqd_mm_pos_cases={q: round(float(pos[f"{pre}_maxd"].quantile(x)), 2) for q, x in
                              (("p10", .1), ("p25", .25), ("median", .5), ("p75", .75), ("p90", .9), ("max", 1.0))} if len(pos) else None,
        max_eqd_bins={b: int(c) for b, c in pd.cut(pos[f"{pre}_maxd"], [0, 3, 5, 8, 10, 15, 20, 30, 1e9],
                                                     labels=["<3", "3-5", "5-8", "8-10", "10-15", "15-20", "20-30", ">=30"]).value_counts().sort_index().items()} if len(pos) else None,
        total_components=int(S[f"{pre}_n"].sum()))
summary["mask_voxels_per_pos_case_median"] = float(S[S.p05_n > 0].n_mask_vox.median()) if (S.p05_n > 0).any() else None
json.dump(summary, open(QC / "mask_summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(summary, indent=1, ensure_ascii=False))

if mode == "stats":
    sys.exit(0)

# ---------------------------------------------------------------- native comparison
nat_dir = QC / "native_ref"
if nat_dir.exists():
    out = []
    for p in sorted(nat_dir.glob("*.npz")):
        v = p.stem
        if not (LAB / f"{v}.npz").exists():
            continue
        zn, zo = np.load(p), np.load(LAB / f"{v}.npz")
        a, b, c = summ(zn["comps"]), summ(zo["comps"]), summ(zo["comps_p05"])
        r = dict(volume=v, **{"nat_" + k: x for k, x in a.items() if k in ("n", "n3", "n5", "maxd")},
                 **{"thin_" + k: x for k, x in b.items() if k in ("n", "n3", "n5", "maxd")},
                 **{"thinP05_" + k: x for k, x in c.items() if k in ("n", "maxd")})
        try:
            r["nat_pmax_lung"] = round(json.loads(str(zn["extra"]))["pmax_lung"], 3)
        except Exception:  # noqa: BLE001
            pass
        r["thin_pmax"] = round(json.loads(str(zo["extra"]))["pmax_all"], 3)
        out.append(r)
    if out:
        Cm = pd.DataFrame(out)
        Cm.to_csv(QC / "native_cmp.csv", index=False)
        pd.set_option("display.width", 250)
        print(Cm.round(2).to_string(index=False))
        print("n equal:", int((Cm.nat_n == Cm.thin_n).sum()), "/", len(Cm), "| n>=3mm equal:", int((Cm.nat_n3 == Cm.thin_n3).sum()),
              "| mean |d maxd| mm:", round(float(np.abs(Cm.nat_maxd - Cm.thin_maxd).mean()), 2),
              "| corr maxd:", round(float(np.corrcoef(Cm.nat_maxd, Cm.thin_maxd)[0, 1]), 3) if len(Cm) > 2 else "")

# ---------------------------------------------------------------- reader round trip + PNGs
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from nnunetv2.imageio.reader_writer_registry import recursive_find_reader_writer_by_name  # noqa: E402

RW = recursive_find_reader_writer_by_name("NibabelIOWithReorient")()
have = S[(S.p05_n > 0)].copy()
have = have[[(RAW / "labelsTr" / f"{v}.nii.gz").exists() for v in have.volume]].sort_values("p05_maxd")
if len(have) >= 6:
    pick = list(have.volume.iloc[np.linspace(0, len(have) - 1, 6).round().astype(int)])
else:
    pick = list(have.volume)
rt = []
for v in pick:
    C = NE.unpack(NE.CACHE / "C" / f"{v}.b2")
    img, prop = RW.read_images([str(RAW / "imagesTr" / f"{v}_0000.nii.gz")])
    seg, _ = RW.read_seg(str(RAW / "labelsTr" / f"{v}.nii.gz"))
    x5, seg = img[0], seg[0]
    ref5 = np.clip(NE.thick_slab(C, NE.RS, 5.0)[0], -32768, 32767).astype(np.int16)
    z = np.load(LAB / f"{v}.npz")
    rt.append(dict(volume=v, img_equal=bool(np.array_equal(x5, ref5)), lab_nod_equal=bool(np.array_equal(seg == 2, z["mask"] > 0)),
                   spacing=list(map(float, prop["spacing"])), shape=list(x5.shape)))
    c = z["comps_p05"].reshape(-1, 12)
    j = int(np.argmax(c[:, 2]))
    cz, cy, cx = (int(round(c[j, k] / NE.RS)) for k in (9, 10, 11))
    m = seg == 2
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.6))
    W = dict(cmap="gray", vmin=-1350, vmax=150)
    for r_, (sl, lab_) in enumerate(((np.s_[cz], f"axial z={cz}"), (np.s_[:, cy], f"coronal y={cy}"))):
        th, fv, mk = C[sl], x5[sl], m[sl]
        o = "lower"
        ax[r_, 0].imshow(th, origin=o, **W)
        ax[r_, 1].imshow(fv, origin=o, **W)
        ax[r_, 2].imshow(th, origin=o, **W)
        ov = np.zeros((*mk.shape, 4))
        ov[mk] = (1, 0.1, 0.1, 0.55)
        ax[r_, 2].imshow(ov, origin=o)
        ax[r_, 2].contour(mk, levels=[0.5], colors="red", linewidths=0.6, origin=o)
        for k, t in enumerate(("thin 1.5 mm (C)", "simulated 5 mm -> 1.5 mm (imagesTr)", "thin + nodule mask (labelsTr)")):
            ax[r_, k].set_title(f"{t}\n{lab_}", fontsize=9)
            ax[r_, k].axis("off")
    fig.suptitle(f"{v}: {int(c.shape[0])} nodule(s) P>.5, largest eqd {c[j, 2]:.1f} mm, ext {c[j, 8]:.1f} mm, pmax {c[j, 3]:.2f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(QC / f"case_{v}.png", dpi=110)
    plt.close(fig)
json.dump(rt, open(QC / "roundtrip.json", "w"), indent=1)
print("roundtrip:", rt)
print("png:", [str(QC / f"case_{v}.png") for v in pick])

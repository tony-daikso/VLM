"""d117_5mm_ft QC gate (Spark CPU) on the 150 held-out QC volumes (50 bronchiectasis+ / 100 other; patient-disjoint, never trained on).
Everything is on the 5 mm side: inputs = 5.0 mm slabs (stage_c), crop / lung / lobe / central-vs-peripheral regions = 5 mm-TS masks.
The ONLY thin-derived object is the teacher segmentation (thin Dataset117 on the same 5 mm-derived crop), used as the reference
for teacher-agreement metrics (Dice vs teacher; BA>1-rate agreement with the teacher), exactly the kind of metric used for training
validation.  No thin-slice AUROC, no thin input to any model.
Compared on the SAME 5 mm input (s5): before = Dataset117 as released (untrained on 5 mm), after = 5 mm fine-tuned.
layout qc/{before,after}/seg5/<id>.b2 (from nano5 seg5_qc_{orig,ft}), qc/teacher/seg_thin/<id>.b2 (from nano5 teach/),
       qc/<v>/stage5 and qc/teacher/stagethin -> ../../stage_c (ae5_quant reads slab5 -> 5 mm HU / 5 mm lobes)
modes: --layout, --voxel before after, --report"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

R = Path(os.environ.get("D1_ROOT", str(Path.home() / "Desktop/Tony/d117_5mm_ft")))
sys.path.insert(0, str(R / "src"))
import d117_mat as MT  # noqa: E402

Q = R / "qc"
VS = MT.VS
vml = float(np.prod(VS)) / 1000
ids = [l.strip() for l in open(R / "lists/ids_qc.txt") if l.strip()]


def ld(p):
    import blosc2
    return blosc2.unpack_array2(Path(p).read_bytes())


def layout():
    for v, st, sg in (("teacher", "stagethin", "seg_thin"), ("before", "stage5", "seg5"), ("after", "stage5", "seg5")):
        (Q / v / "logs").mkdir(parents=True, exist_ok=True)
        (Q / v / sg).mkdir(exist_ok=True)
        if not (Q / v / st).exists():
            (Q / v / st).symlink_to(R / "stage_c")
    import blosc2
    n = 0
    for i in ids:
        p = Q / "teach" / f"{i}.npz"
        if p.exists() and not (Q / "teacher" / "seg_thin" / f"{i}.b2").exists():
            s = MT.unpack(np.load(p)["seg"])
            (Q / "teacher" / "seg_thin" / f"{i}.b2").write_bytes(blosc2.pack_array2(s, cparams={"codec": blosc2.Codec.ZSTD, "clevel": 5}))
            n += 1
    print("teacher segs written", n)


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else np.nan


def voxel(v):
    """per-case metrics as airway_emb_5mm/src/ae5_qc_seg.py (5 mm seg of variant v vs teacher), regions from the 5 mm-TS lobes."""
    import pandas as pd
    from scipy import ndimage as ndi
    rows = []
    for cid in ids:
        p5, pt = Q / v / "seg5" / f"{cid}.b2", Q / "teacher" / "seg_thin" / f"{cid}.b2"
        if not (p5.exists() and pt.exists()):
            continue
        s5, st = ld(p5), ld(pt)
        with np.load(R / "stage_c" / f"{cid}.npz") as z:
            lob = MT.mat(z, cid, want=("lobe",))["lobe"]
            lobe15 = MT.unpack(z["lobe15"])
        assert lob.shape == s5.shape == st.shape
        lung = lob > 0
        d15 = ndi.distance_transform_edt(lobe15 > 0, sampling=(1.5, 1.5, 1.5))
        scale = (np.array(lobe15.shape) - 1) / np.maximum(np.array(lung.shape) - 1, 1)
        gi = [np.clip(np.rint(np.arange(n) * sc).astype(int), 0, m - 1) for n, sc, m in zip(lung.shape, scale, lobe15.shape)]
        dvs = d15[np.ix_(*gi)]
        per, cen = lung & (dvs <= 20), lung & (dvs > 20)
        r = {"id": cid}
        for j, nm in [(1, "lum"), (2, "wall"), (3, "art"), (4, "vein")]:
            a, b = (st == j) & lung, (s5 == j) & lung
            r[f"{nm}_5mm_ml"] = float(b.sum()) * vml
            r[f"{nm}_teacher_ml"] = float(a.sum()) * vml
            r[f"dice_{nm}"] = dice(a, b)
        for zn, zm in [("cen", cen), ("per", per)]:
            a, b = (st == 1) & zm, (s5 == 1) & zm
            r[f"lum_5mm_ml_{zn}"], r[f"lum_teacher_ml_{zn}"] = float(b.sum()) * vml, float(a.sum()) * vml
            r[f"dice_lum_{zn}"] = dice(a, b)
            r[f"recall_lum_{zn}"] = float((a & b).sum() / max(a.sum(), 1))
            r[f"dice_aw_{zn}"] = dice(((st == 1) | (st == 2)) & zm, ((s5 == 1) | (s5 == 2)) & zm)
        lab, n = ndi.label((s5 == 1) & lung, structure=np.ones((3, 3, 3), bool))
        sz = np.bincount(lab.ravel())[1:] if n else np.zeros(1)
        r["lum_ncomp_5mm"] = int(n)
        r["lum_largest_frac_5mm"] = float(sz.max() / max(sz.sum(), 1))
        rows.append(r)
    (R / "results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(R / "results" / f"qc_seg_voxel_{v}.csv", index=False)
    print(v, "n", len(rows))


def report():
    import pandas as pd
    def tabulate(T, **kw):
        cols = list(T.columns)
        out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
        out += ["| " + " | ".join(str(v) for v in r) + " |" for r in T.itertuples(index=False)]
        return "\n".join(out)
    meta = pd.read_csv(R / "lists/select_meta.csv").set_index("volume")
    V = {v: pd.read_csv(R / "results" / f"qc_seg_voxel_{v}.csv").set_index("id") for v in ("before", "after")}
    QT = pd.read_pickle(Q / "teacher" / "quantthin_raw.pkl")
    QV = {v: pd.read_pickle(Q / v / "quant5mm_raw.pkl") for v in ("before", "after")}
    common = sorted(set(V["before"].index) & set(V["after"].index) & set(QT.index) & set(QV["before"].index) & set(QV["after"].index))
    med = lambda x: f"{np.nanmedian(x):.3f} [{np.nanpercentile(x, 25):.3f}, {np.nanpercentile(x, 75):.3f}]"
    rng = np.random.default_rng(0)

    def paired(b, a):
        d = a - b
        bs = [np.nanmedian(d[rng.integers(0, len(d), len(d))]) for _ in range(2000)]
        return float(np.nanmedian(d)), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))

    rows = []
    for key, zh in [("dice_lum", "肺內管腔 Dice"), ("dice_lum_cen", "管腔・中央 >20 mm Dice"), ("dice_lum_per", "管腔・周邊 ≤20 mm Dice"),
                    ("dice_aw_cen", "管腔＋管壁・中央 Dice"), ("recall_lum_cen", "教師中央管腔被找回比例"), ("dice_wall", "管壁 Dice"),
                    ("dice_art", "肺動脈 Dice"), ("dice_vein", "肺靜脈 Dice")]:
        b, a = V["before"].loc[common, key].values, V["after"].loc[common, key].values
        m, lo, hi = paired(b, a)
        rows.append({"指標（對教師）": zh, "before 中位數 [IQR]": med(b), "after 中位數 [IQR]": med(a), "Δ 中位數": round(m, 3),
                     "95% CI": f"[{lo:.3f}, {hi:.3f}]"})
    # BA>1 rate agreement with the teacher (teacher-referenced, like Dice) and 5 mm-side descriptive quant
    t1 = QT.loc[common, "a_ba_in_gt1_all"].astype(float).values
    for v in ("before", "after"):
        f = QV[v].loc[common, "a_ba_in_gt1_all"].astype(float).values
        QV[v]["_balog"] = pd.Series(np.abs(np.log((f + .01) / (t1 + .01))), index=common)
    b, a = QV["before"].loc[common, "_balog"].values, QV["after"].loc[common, "_balog"].values
    m, lo, hi = paired(b, a)
    rows.append({"指標（對教師）": "|log BA>1 比例比（5 mm / 教師）|（越小越一致）", "before 中位數 [IQR]": med(b), "after 中位數 [IQR]": med(a),
                 "Δ 中位數": round(m, 3), "95% CI": f"[{lo:.3f}, {hi:.3f}]"})
    from scipy.stats import spearmanr
    for c, zh in [("a_ba_in_gt1_all", "BA>1 比例"), ("a_aw_skel_n", "骨架點數"), ("a_aw_branch_n", "分岔點數")]:
        r = {"指標（對教師）": f"{zh}：與教師的 Spearman ρ"}
        for v in ("before", "after"):
            r[f"{v} 中位數 [IQR]"] = f"{spearmanr(QT.loc[common, c].astype(float), QV[v].loc[common, c].astype(float), nan_policy='omit')[0]:.3f}"
        rows.append(r)
    T1 = pd.DataFrame(rows)
    rows = []
    for c, zh in [("a_aw_inlung_ml", "肺內管腔體積 ml"), ("a_aw_skel_n", "骨架點數（總）"), ("a_aw_branch_n", "分岔點（總）"),
                  ("a_aw_end_n", "末端點（總）"), ("a_ba_n", "BA 配對數"), ("a_ba_in_med_all", "BA 比中位數"), ("a_ba_in_gt1_all", "BA 比 >1 比例"),
                  ("a_ba_in_p90_all", "BA 比 p90"), ("a_aw_wt_med_all", "壁厚中位數 mm")]:
        b, a = QV["before"].loc[common, c].astype(float), QV["after"].loc[common, c].astype(float)
        rows.append({"5 mm 定量（只來自 5 mm 分割）": zh, "before 中位數": round(float(b.median()), 4), "after 中位數": round(float(a.median()), 4),
                     "after/before 每例比 中位數": round(float(np.nanmedian(a / b.replace(0, np.nan))), 3)})
    T2 = pd.DataFrame(rows)
    gate = {r["指標（對教師）"]: r for r in T1.to_dict("records")}
    be = meta.loc[common, "be"].values == 1
    T1.to_csv(R / "results" / "qc_gate_teacher_agreement.csv", index=False)
    T2.to_csv(R / "results" / "qc_gate_5mm_quant.csv", index=False)
    json.dump(dict(n=len(common), n_be=int(be.sum()), rows=gate), open(R / "results" / "qc_gate.json", "w"), indent=1, ensure_ascii=False)
    md = [f"# QC gate（held-out {len(common)} 例，支擴陽性 {int(be.sum())}；同一 5 mm 輸入；before＝未訓練 Dataset117，after＝5 mm 微調）\n",
          "## 與教師一致度（教師＝薄切 Dataset117 在同一 5 mm 裁切上的分割；只作訓練驗證式指標）\n",
          tabulate(T1, headers="keys", tablefmt="github", showindex=False),
          "\n## 5 mm 分割本身的定量（描述）\n", tabulate(T2, headers="keys", tablefmt="github", showindex=False)]
    (R / "results" / "qc_gate.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", action="store_true")
    ap.add_argument("--voxel", nargs="*")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.layout:
        layout()
    for v in a.voxel or []:
        voxel(v)
    if a.report:
        report()

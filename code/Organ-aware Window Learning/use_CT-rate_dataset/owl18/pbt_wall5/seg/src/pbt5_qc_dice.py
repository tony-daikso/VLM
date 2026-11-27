"""pbt_wall5 QC: how much does the Dataset117 segmentation (esp. the airway WALL label) change at simulated 5 mm?
50 QC ids of airway_emb_5mm (lists/ids_qc50.txt) have both
   seg_thin/<id>.b2  = ae5_extract on the thin-slice stage (stagethin, same crop / VS grid, no slab)
   seg5/<id>.b2      = ae5_extract on the 5 mm-sim stage (stage5)
-> per-label Dice / volume ratio 5mm:thin (whole crop and inside the lung lobes), identical grid, no resampling.
Secondary (bias check of the thin run actually used by pbt_wall measure): pbt_wall/masks/lv117/<id>.nii.gz (thin TS on the native
grid) cropped with the stage bbox, canonical, nearest-resampled to the VS grid -> Dice vs seg_thin (pipeline/resampling only) and
vs seg5.  Lobes / bbox from stage_qc/ (pbt5_prep.py on these ids; the ae5 stage5 of the QC ids lives on Spark/nano5 only).
Read-only on airway_emb_5mm and pbt_wall; writes logs/qc_dice50.csv + logs/qc_dice50_summary.md.
usage: python src/pbt5_qc_dice.py"""
from pathlib import Path

import blosc2
import numpy as np
import pandas as pd

O = Path("/media/daikso/Tony/CT-rate/owl18")
AE = O / "airway_emb_5mm"
A = O / "pbt_wall5" / "seg"
LV = O / "pbt_wall" / "masks" / "lv117"
LAB = {1: "lumen", 2: "wall", 3: "artery", 4: "vein"}
VS = (0.703125, 0.703125, 1.0)
ZH = {1: "管腔 lumen", 2: "管壁 wall", 3: "動脈 artery", 4: "靜脈 vein"}


def unb2(p):
    return blosc2.unpack_array2(Path(p).read_bytes())


def unpack(b):
    return blosc2.unpack_array2(np.asarray(b).tobytes())


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def lv_on_vs(cid, z):
    import nibabel as nib
    import torch
    import torch.nn.functional as F
    p = LV / f"{cid}.nii.gz"
    if not p.exists():
        return None
    m = nib.load(str(p))
    bbox = z["bbox"]
    sl = tuple(slice(int(a), int(b)) for a, b in bbox)
    lab = np.asanyarray(m.dataobj).astype(np.uint8)[sl]
    aff = m.affine.copy()
    aff[:3, 3] = (m.affine @ np.array([bbox[0][0], bbox[1][0], bbox[2][0], 1.0]))[:3]
    from totalsegmentator.alignment import as_closest_canonical
    c = as_closest_canonical(nib.Nifti1Image(lab, aff))
    x = np.asarray(c.dataobj).astype(np.uint8)
    shp = tuple(int(v) for v in z["shape"])
    if x.shape != shp:
        x = F.interpolate(torch.from_numpy(x).float()[None, None], size=shp, mode="nearest")[0, 0].byte().numpy()
    return x


rows = []
ids = [l.strip() for l in open(AE / "lists" / "ids_qc50.txt") if l.strip()]
for cid in ids:
    pt, p5 = AE / "seg_thin" / f"{cid}.b2", AE / "seg5" / f"{cid}.b2"
    if not (pt.exists() and p5.exists()):
        rows.append(dict(id=cid, status="missing"))
        continue
    st, s5 = unb2(pt), unb2(p5)
    with np.load(A / "stage_qc" / f"{cid}.npz") as z:   # = stage5 rebuilt by pbt5_prep (bit-identical, logs/verify_stage*.csv)
        lobe = unpack(z["lobe"])
        zd = {k: z[k] for k in ("bbox", "shape")}
    assert st.shape == s5.shape == lobe.shape, (cid, st.shape, s5.shape, lobe.shape)
    lung = lobe > 0
    row = dict(id=cid, status="ok", shape="x".join(map(str, st.shape)))
    lv = lv_on_vs(cid, zd)
    for j, nm in LAB.items():
        a, b = st == j, s5 == j
        row[f"dice_{nm}"] = dice(a, b)
        row[f"dice_{nm}_lung"] = dice(a & lung, b & lung)
        row[f"vt_{nm}_ml"] = a.sum() * np.prod(VS) / 1000
        row[f"v5_{nm}_ml"] = b.sum() * np.prod(VS) / 1000
        row[f"ratio_{nm}"] = row[f"v5_{nm}_ml"] / row[f"vt_{nm}_ml"] if row[f"vt_{nm}_ml"] else float("nan")
        if lv is not None:
            c = lv == j
            row[f"dice_lvthin_vs_thin_{nm}"] = dice(c, a)
            row[f"dice_lvthin_vs_5mm_{nm}"] = dice(c, b)
    aw_t, aw_5 = (st == 1) | (st == 2), (s5 == 1) | (s5 == 2)
    row["dice_lumen+wall"] = dice(aw_t, aw_5)
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(A / "logs" / "qc_dice50.csv", index=False)
ok = df[df.status == "ok"]
md = [f"# Dataset117 thin vs 5 mm-sim segmentation QC (n = {len(ok)} of {len(ids)} airway_emb_5mm QC ids, train/dev)", "",
      "Same crop, same VS grid (0.703x0.703x1.0), same extractor (ae5_extract); only the input differs (thin vs det5mm 5 mm boxcar).", "",
      "| 標籤 | Dice 全crop 中位數 [IQR] | Dice 肺內 中位數 [IQR] | 體積比 5mm/thin 中位數 [IQR] | thin 體積 ml 中位數 |",
      "|---|---|---|---|---|"]
q = lambda s: f"{s.median():.3f} [{s.quantile(.25):.3f}–{s.quantile(.75):.3f}]"
for j, nm in LAB.items():
    md.append(f"| {ZH[j]} | {q(ok[f'dice_{nm}'])} | {q(ok[f'dice_{nm}_lung'])} | {q(ok[f'ratio_{nm}'])} | {ok[f'vt_{nm}_ml'].median():.1f} |")
md.append(f"| 管腔+管壁 lumen+wall | {q(ok['dice_lumen+wall'])} | | | |")
if "dice_lvthin_vs_thin_wall" in ok:
    md += ["", "Secondary: thin run actually used by pbt_wall (masks/lv117, native grid, nearest-resampled to VS):", "",
           "| 標籤 | Dice lv117 vs seg_thin (pipeline/resampling only) | Dice lv117 vs seg5 (thin→5mm, as used) | n |", "|---|---|---|---|"]
    for j, nm in LAB.items():
        c1 = ok[f"dice_lvthin_vs_thin_{nm}"].dropna()
        md.append(f"| {ZH[j]} | {q(c1)} | {q(ok[f'dice_lvthin_vs_5mm_{nm}'].dropna())} | {len(c1)} |")
(A / "logs" / "qc_dice50_summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

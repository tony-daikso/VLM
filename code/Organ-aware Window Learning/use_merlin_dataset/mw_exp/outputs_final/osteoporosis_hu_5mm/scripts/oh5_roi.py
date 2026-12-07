"""影像骨質疏鬆 5 mm 版: L1/L2(+T12/L3 for neighbour comparison) 骨小樑 ROI HU,
由 5 mm 模擬影像 -> 3 mm 重取樣的 ts5/prep/<id>.npz['hu'] (z,y,x) 與 ts5/masks/<id>.nii.gz (TotalSegmentator total --fast, x,y,z, RAS) 計算.
沿用舊 oh_roi.py 的流程, 只把以 1.5 mm voxel 計的尺寸換成 3 mm 網格上的等效/重新評估值:
  mask 下限 100 voxel (=2.7 mL, 舊 800 voxel@1.5mm 同體積)
  矢狀欄 xc±2 (±6 mm, 舊 ±4.5 mm; 3 mm 網格上 ±1 欄只有 9 mm 寬太窄, 噪音大), 本體 footprint 用 xc±1 欄占有率
  侵蝕 main: z ±2 px = ±6 mm (同舊 6 mm, 且 >= 一個 5 mm slab 厚度, 避開終板與部分容積), y ±1 px = ±3 mm (舊 4.5 mm; 3 mm 網格最小單位)
        small: z ±1, y ±1
  ROI 下限 main >= 40 voxel (1.1 mL), small >= 20 voxel, 否則 small_roi
  骨水泥用: 本體 (含皮質, xc±2 欄) 內 HU>1500 voxel 數 (舊 >=20 @1.5mm = 0.07 mL => 3 mm 網格約 >=3 voxel)
  另輸出 alt 量測 (z±1,y±1) 作敏感度分析.
usage: python oh5_roi.py IDS_FILE OUT_CSV [jobs]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

M5 = Path("/mnt/home/tony.tu/Tony/merlin_m4")
LEVELS = {"T12": 32, "L1": 31, "L2": 30, "L3": 29}
MIN_MASK, HALF_COLS, FOOT_COLS = 100, 2, 1
EROSION = {"main": (2, 1, 40), "small": (1, 1, 20)}   # ez, ey, min voxels


def level_roi(lab, hu, val):
    from scipy import ndimage as ndi
    V = lab == val                      # (x,y,z)
    if V.sum() < MIN_MASK:
        return dict(status="no_mask", n_mask=int(V.sum()))
    xx = np.nonzero(V)[0]
    xc = int(round(np.median(xx)))
    cols = [x for x in range(xc - HALF_COLS, xc + HALF_COLS + 1) if 0 <= x < V.shape[0]]
    occ = V[max(xc - FOOT_COLS, 0):xc + FOOT_COLS + 1].mean(0)      # (y,z)
    cc, k = ndi.label(occ > 0)
    comps = []
    for i in range(1, k + 1):
        m = cc == i; a = occ[m].sum()
        if a >= 5:
            comps.append((np.nonzero(m)[0].max(), a, i))                # RAS: larger y = anterior
    if not comps:
        return dict(status="no_body", n_mask=int(V.sum()))
    big = max(c[1] for c in comps)
    i_body = max([c for c in comps if c[1] >= 0.25 * big], key=lambda c: c[0])[2]
    foot = ndi.binary_fill_holes(cc == i_body)
    r = dict(status="ok", erosion="main", n_mask=int(V.sum()), n_cols=len(cols))
    body = np.concatenate([hu[x][V[x] & foot] for x in cols]) if cols else np.array([])
    for tag, (ez, ey, nmin) in EROSION.items():
        st = np.ones((2 * ey + 1, 2 * ez + 1), bool)
        roi = np.concatenate([hu[x][ndi.binary_erosion(V[x] & foot, st)] for x in cols])
        if len(roi) >= nmin:
            r["erosion"] = tag; break
    else:
        r["status"] = "small_roi"
    st = np.ones((3, 3), bool)
    alt = np.concatenate([hu[x][ndi.binary_erosion(V[x] & foot, st)] for x in cols])
    r.update(n_roi=len(roi), n_body=len(body), body_n1000=int((body > 1000).sum()), body_n1500=int((body > 1500).sum()),
             body_max=float(body.max()) if len(body) else np.nan, n_alt=len(alt),
             med_alt=float(np.median(alt)) if len(alt) else np.nan)
    if len(roi):
        roi = roi.astype(np.float32)
        r.update(med=float(np.median(roi)), mean=float(roi.mean()), sd=float(roi.std()),
                 p05=float(np.percentile(roi, 5)), p95=float(np.percentile(roi, 95)),
                 f400=float((roi > 400).mean()), f600=float((roi > 600).mean()))
        if r["status"] == "ok" and not (-300 <= r["med"] <= 1200):
            r["status"] = "implausible"
    return r


def case(cid):
    import nibabel as nib
    try:
        lab = np.asarray(nib.load(M5 / "ts5/masks" / f"{cid}.nii.gz").dataobj)
        hu = np.load(M5 / "ts5/prep" / f"{cid}.npz", allow_pickle=True)["hu"].transpose(2, 1, 0)   # -> (x,y,z)
        assert hu.shape == lab.shape
    except Exception as e:
        return [dict(id=cid, level=lv, status="load_error:" + type(e).__name__) for lv in LEVELS]
    return [dict(id=cid, level=lv, **level_roi(lab, hu, v)) for lv, v in LEVELS.items()]


def main():
    from joblib import Parallel, delayed
    ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    res = Parallel(n_jobs=jobs, batch_size=8)(delayed(case)(i) for i in ids)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(sys.argv[2], index=False)
    print(df.groupby("level").status.value_counts().unstack(fill_value=0))
    print(df[df.status == "ok"].groupby("level")[["n_roi", "med"]].describe().T)


if __name__ == "__main__":
    main()

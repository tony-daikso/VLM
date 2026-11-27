"""det_mixft QC (CT-rate CPU, read only): for cases with nodules, (a) labels_thin == det5mm clean_label on the C grid
(Dataset951 thin-grid rule) for labels 1/2; (b) nodule (label 2) components: world-coordinate centroid in labels_thin vs
in det5v2's labels_c5 (C5 grid) -> z / y / x offsets in mm (should be < ~1 slab)."""
import json, os, sys, glob
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2_build_c5 as B
L = "/media/daikso/Tony/CT-rate/owl18/nod_xres/det_mixft/labels_thin"
LC5 = "/media/daikso/Tony/CT-rate/owl18/nod5/det5mm_ft/labels_c5"
rows = []
for f in sorted(glob.glob(f"{L}/*.npz")):
    cid = os.path.basename(f)[:-4]
    lt = np.load(f)["lab"]
    if (lt == 2).sum() == 0 or not os.path.exists(f"{LC5}/{cid}.npz"):
        continue
    l5 = np.load(f"{LC5}/{cid}.npz")["lab"]
    d = B.c5dir(cid)
    M5 = B.c5_affine_from_meta(json.load(open(d / "meta" / f"{cid}.json"))) if d else None
    MT = B.oldC_M(cid)
    if M5 is None:
        continue
    def cents(lab, M):
        cc, n = ndi.label(lab == 2, structure=np.ones((3, 3, 3)))
        cs = ndi.center_of_mass(lab == 2, cc, range(1, n + 1))
        return [(M @ np.r_[c, 1])[:3] for c in cs]
    ct, c5 = cents(lt, MT), cents(l5, M5)
    for c in ct:
        if c5:
            dd = np.array([c - x for x in c5]); k = np.argmin(np.linalg.norm(dd, axis=1))
            rows.append(np.abs(dd[k]))
    if len(rows) > 300:
        break
r = np.array(rows)
print(f"nodule components matched {len(r)}; |offset| mm (axis0, axis1, axis2 of world): median {np.median(r, 0).round(2)}, p90 {np.percentile(r, 90, 0).round(2)}, max {r.max(0).round(1)}")

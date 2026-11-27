# H_trunk bench: verify trunk_cavities outputs (4 classes, same grid/affine as the 5 mm input) + cli vs api agreement
import numpy as np, nibabel as nib
from pathlib import Path
B = Path("/work/u3254574/Tony/hiatal_hernia_5mm/H_trunk/bench")
NAMES = {1: "abdominal_cavity", 2: "thoracic_cavity", 3: "pericardium", 4: "mediastinum"}
ids = [l.strip() for l in open(B / "bench_ids.txt") if l.strip()]
bad = 0
print("id tag shape_ok affine_ok labels " + " ".join(f"{v}_ml" for v in NAMES.values()))
for tag in ["cli", "api1", "pred1", "pred3", "pred6", "pred10"]:
    for cid in ids:
        fo = B / f"out_{tag}" / f"{cid}.nii.gz"
        if not fo.exists():
            continue
        im, m = nib.load(B / "nii" / f"{cid}.nii.gz"), nib.load(fo)
        s = np.asarray(m.dataobj)
        sh, af = im.shape == m.shape, np.allclose(im.affine, m.affine, atol=1e-3)
        u = sorted(int(x) for x in np.unique(s))
        vml = np.prod(m.header.get_zooms()[:3]) / 1000
        vols = [f"{(s == k).sum() * vml:.0f}" for k in NAMES]
        ok = sh and af and set(u) <= {0, 1, 2, 3, 4}
        bad += not ok
        print(cid, tag, sh, af, u, *vols)
for tag in ["api1", "pred1", "pred3", "pred6", "pred10"]:
    d = []
    for cid in ids:
        a, b = B / "out_cli" / f"{cid}.nii.gz", B / f"out_{tag}" / f"{cid}.nii.gz"
        if a.exists() and b.exists():
            x, y = np.asarray(nib.load(a).dataobj), np.asarray(nib.load(b).dataobj)
            d.append(float((x == y).mean()))
    if d:
        print(f"voxel agreement cli vs {tag}: n={len(d)} min={min(d):.5f} mean={np.mean(d):.5f}")
print("BAD", bad)

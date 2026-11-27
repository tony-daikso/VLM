"""QC of a few ft_cache5 cases: read back like nenc_extract (blosc2.unpack_array2), shapes / dtypes, HU distribution,
lobes present, crop box vs 5 mm lung mask, and world alignment (C grid affine -> 5 mm mask grid: MC lobe label vs mask label).
usage: python check_cache5.py <cache_dir> <masks_dir> id [id ...]"""
import json, sys
from pathlib import Path
import numpy as np, nibabel as nib, blosc2

cache, masks = Path(sys.argv[1]), Path(sys.argv[2])
for cid in sys.argv[3:]:
    C = blosc2.unpack_array2((cache / "C" / f"{cid}.b2").read_bytes())
    MC = blosc2.unpack_array2((cache / "MC" / f"{cid}.b2").read_bytes())
    m = json.load(open(cache / "meta" / f"{cid}.json"))
    can = nib.as_closest_canonical(nib.load(masks / f"{cid}.nii.gz"))
    M = np.asarray(can.dataobj).astype(np.uint8).transpose(2, 1, 0)          # zyx
    lung = np.isin(M, [10, 11, 12, 13, 14])
    idx = np.where(lung)
    tight = [int(idx[d].min()) if k == 0 else int(idx[d].max()) + 1 for d in range(3) for k in (0, 1)]
    box = m["lung_box_vox"]
    inside = all(box[2 * d] <= tight[2 * d] and box[2 * d + 1] >= tight[2 * d + 1] for d in range(3))
    marg = [tight[2 * d] - box[2 * d] for d in range(3)] + [box[2 * d + 1] - tight[2 * d + 1] for d in range(3)]
    # world alignment: C voxel (zyx) -> world (C_affine_zyx) -> 5 mm voxel (inverse canonical affine, xyz) -> mask label
    Azyx = np.array(m["C_affine_zyx"]); Ainv = np.linalg.inv(can.affine)
    zz, yy, xx = np.where(MC > 0)
    sel = np.random.default_rng(0).choice(len(zz), min(200000, len(zz)), replace=False)
    v = np.stack([zz[sel], yy[sel], xx[sel], np.ones(len(sel))])
    ijk = np.rint((Ainv @ Azyx @ v)[:3]).astype(int)                         # x,y,z index
    ok = np.all((ijk >= 0) & (ijk < np.array(can.shape)[:, None]), 0)
    lab_mask = M[ijk[2, ok], ijk[1, ok], ijk[0, ok]]
    lab_mc = MC[zz[sel][ok], yy[sel][ok], xx[sel][ok]]
    agree = float(np.mean(lab_mask == lab_mc + 9))
    hu = C[MC > 0]; body = C[C > -500]
    print(f"{cid}: C {C.shape} {C.dtype} MC {MC.shape} {MC.dtype} src {m['orig_shape']} sp {m['orig_spacing_zyx']} "
          f"C_sp {m['C_spacing_zyx']} already_5mm={m['already_5mm']}")
    print(f"   HU all p1/50/99 {np.percentile(C, [1, 50, 99]).round(0).tolist()} min/max {C.min()}/{C.max()} | "
          f"lung p5/50/95 {np.percentile(hu, [5, 50, 95]).round(0).tolist()} | soft tissue(>-500) median {np.median(body):.0f}")
    print(f"   lobes vox C {m['lobe_vox_C']} uniq {np.unique(MC).tolist()} | box {box} tight {tight} inside={inside} margins(lo zyx,hi zyx) {marg}")
    print(f"   MC lobe vs 5 mm mask label at world position: agree {agree:.4f} (n={ok.sum()})")

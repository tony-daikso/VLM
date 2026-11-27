"""Part A lineage, Spark side: header-only check of every vol5 npz in ~/Desktop/Tony/all5mm/vol5 (the 13,168 ids_spark cases).
Reads only affine / shape / native_zooms / sim (never the 'hu' payload).  Writes a CSV given as argv[1]."""
import csv, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

D = os.path.expanduser("~/Desktop/Tony/all5mm/vol5")


def chk(fn):
    cid = fn.replace(".npz", "").replace(".nii.gz", "")
    try:
        if fn.endswith(".npz"):
            z = np.load(os.path.join(D, fn))
            aff = np.asarray(z["affine"], float); sh = z["shape"].tolist(); nz = np.asarray(z["native_zooms"], float)
            sim = json.loads(str(z["sim"]))
            return [cid, "npz", float(np.linalg.norm(aff[:3, 2])), sh[2], float(nz[2]), sim.get("T_mm"), sim.get("recipe", "")[:40], ""]
        import nibabel as nib
        im = nib.load(os.path.join(D, fn))
        return [cid, "nii.gz", float(im.header.get_zooms()[2]), im.shape[2], "", "", "", ""]
    except Exception as e:  # noqa
        return [cid, "err", "", "", "", "", "", repr(e)[:100]]


if __name__ == "__main__":
    fs = sorted(f for f in os.listdir(D) if f.endswith(".npz") or f.endswith(".nii.gz"))
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(chk, fs, chunksize=64))
    with open(sys.argv[1], "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["volume", "fmt", "z_mm", "nz", "native_z_mm", "T_mm", "recipe", "err"]); w.writerows(rows)
    print(len(rows), "done")

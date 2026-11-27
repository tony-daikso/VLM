import time, sys, numpy as np, nibabel as nib
from totalsegmentator.python_api import totalsegmentator
if __name__ == "__main__":
    t = time.time(); nii = nib.load(sys.argv[1]); img = np.asarray(nii.dataobj, dtype=np.float32)
    print("shape", img.shape, nii.header.get_zooms(), "load+gunzip %.1fs" % (time.time() - t), flush=True)
    x = nib.Nifti1Image(img, nii.affine, nii.header)
    totalsegmentator(x, None, ml=True, fast=True, device="gpu", quiet=True)
    for kw in [dict(), dict(nr_thr_resamp=6, nr_thr_saving=6)]:
        t = time.time()
        totalsegmentator(x, None, ml=True, fast=True, device="gpu", quiet=False, **kw)
        print(kw, "TS wall %.1fs" % (time.time() - t), flush=True)

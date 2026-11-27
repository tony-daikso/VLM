"""airway_emb_5mm: verify that ae5_prep.thick_slab == det5mm ne_stage2_copy.thick_slab and ae5_prep.densitometry ==
nodule_feats extract_nod.densitometry (lung entries) on synthetic volumes, several native z spacings. Run on CT-rate."""
import sys
import numpy as np
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/det5mm/src")
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/nodule_feats/src")
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/airway_emb_5mm/src")
import ne_stage2_copy as NE
import extract_nod as EN
import ae5_prep as P
rng = np.random.default_rng(0)
for sp in (0.5, 0.625, 1.0, 1.25, 1.5, 2.0):
    n = int(rng.integers(150, 400))
    x = rng.integers(-1024, 400, size=(n, 37, 29)).astype(np.int16)
    a, sa = NE.thick_slab(x, sp, 5.0)
    b, sb = P.thick_slab(x, sp, 5.0, 0.5)
    print(f"sp {sp} n {n}: identical {np.array_equal(a, b) and np.array_equal(sa, sb)}; slabs {sb.shape[0]}; "
          f"mean|sim-x| {np.abs(b - x).mean():.1f} HU")
    assert np.array_equal(a, b)
# boxcar check: a z-step edge must become a 5 mm ramp
x = np.zeros((100, 4, 4), np.int16); x[50:] = 1000
b, _ = P.thick_slab(x, 1.0, 5.0, 0.5)
print("step edge at 1.0 mm grid ->", b[:, 0, 0][40:62].tolist())
lab = np.zeros((60, 50, 80), np.uint8); lab[5:55, 5:45, 5:75] = rng.integers(10, 15, size=(50, 40, 70))
hu = rng.integers(-1100, 300, size=lab.shape).astype(np.int16)
aff = np.diag([0.7, 0.7, 1.0, 1.0])
d1, d2 = EN.densitometry(hu, lab, aff, (0.7, 0.7, 1.0)), P.densitometry(hu, lab, aff, (0.7, 0.7, 1.0))
keys = [k for k in d2 if k not in ("zooms", "shape")]
print("densitometry identical:", all(d1[k] == d2[k] for k in keys), len(keys), "groups")
assert all(d1[k] == d2[k] for k in keys)
print("SELFTEST OK")

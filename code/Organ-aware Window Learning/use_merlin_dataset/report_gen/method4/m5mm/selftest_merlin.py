#!/usr/bin/env python3
"""Merlin a5_prep_merlin vs CT-RATE a5_prep on synthetic volumes: simulate/slab_affine/bin_inplane outputs must be bit-identical,
npz container must round-trip via CT-RATE load_vol5.  usage: python selftest_merlin.py <dir containing both a5_prep.py and a5_prep_merlin.py>"""
import importlib.util, io, sys, os, tempfile
import numpy as np
d = sys.argv[1]
def ld(n, f):
    s = importlib.util.spec_from_file_location(n, os.path.join(d, f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
C, M = ld("c", "a5_prep.py"), ld("m", "a5_prep_merlin.py")
rng = np.random.default_rng(1)
for n, sp, px in [(37, 1.0, 0.8), (101, 1.5, 0.7), (200, 1.25, 0.5), (20, 5.0, 0.9), (13, 7.0, 0.45)]:
    h = rng.integers(-1024, 2000, size=(24, 20, n)).astype(np.int16)
    aff = np.diag([px, px, sp, 1.0]); aff[:3, 3] = [-100, -80, 30]
    a = C.simulate(h, sp); b = M.simulate(h, sp)
    assert a.shape == b.shape and (a == b).all()
    fa, fb = C.slab_affine(aff, sp), M.slab_affine(aff, sp); assert np.array_equal(fa, fb)
    (ha, aa), (hb, ab) = C.bin_inplane(a, fa), M.bin_inplane(b, fb)
    assert (ha == hb).all() and np.array_equal(aa, ab)
    data = M.npz_bytes(hb, ab, np.array([px, px, sp]))
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f: f.write(data)
    im = C.load_vol5(f.name); os.remove(f.name)
    assert (np.asarray(im.dataobj) == hb).all()
    print(f"n={n} sp={sp} px={px}: identical, slabs {b.shape[2]}, binned {hb.shape}")
print("MERLIN SELFTEST OK")
print("ct_rel:", M.ct_rel("AC4215686"))

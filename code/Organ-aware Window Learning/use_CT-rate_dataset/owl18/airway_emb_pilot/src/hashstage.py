import sys, hashlib, numpy as np, blosc2
for p in sys.argv[1:]:
    z = np.load(p)
    h = blosc2.unpack_array2(z["hu"].tobytes()); l = blosc2.unpack_array2(z["lobe"].tobytes())
    print(p.split("/")[-1], h.shape, h.dtype, hashlib.md5(h.tobytes()).hexdigest()[:12], hashlib.md5(l.tobytes()).hexdigest()[:12], z["zooms_native"].tolist(), z["bbox"].ravel().tolist())

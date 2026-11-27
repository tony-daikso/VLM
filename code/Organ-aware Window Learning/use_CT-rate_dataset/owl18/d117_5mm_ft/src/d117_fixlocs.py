"""one-off: class_locations of the 120 benchmark cases were written without the channel axis ((k,3) instead of (k,4));
prepend a zero channel column in place (only arrays with 3 columns are touched)."""
import os
import pickle
from pathlib import Path
import numpy as np
PP = Path(os.environ["nnUNet_preprocessed"]) / "Dataset952_CTRATE5mmAirway" / "nnUNetPlans_3d_fullres"
n = 0
for p in PP.glob("*.pkl"):
    d = pickle.load(open(p, "rb"))
    cl = d["class_locations"]
    ch = False
    for k, v in cl.items():
        if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[1] == 3:
            cl[k] = np.concatenate([np.zeros((len(v), 1), v.dtype), v], 1)
            ch = True
    if ch:
        pickle.dump(d, open(p, "wb"))
        n += 1
print("fixed", n)

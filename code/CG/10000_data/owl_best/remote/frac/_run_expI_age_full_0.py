
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/advantech/Desktop/Tony/VLM/OWL/mw_exp/src")
import bone_probe as BP
_ll = BP.load_labels
def ll(path, ids):
    ids = [str(i) for i in ids]; df = _ll(path, [i for i in ids if i.startswith("AC")])
    cg = [i for i in ids if not i.startswith("AC")]
    add = pd.DataFrame({"y": 0.0, "compression": False, "sites": [[] for _ in cg], "acute": "not_stated"}, index=cg)
    return pd.concat([df, add])
BP.load_labels = ll

import pathlib
import bone_expI as _M
_M.B = pathlib.Path("/home/advantech/Desktop/Tony/VLM/OWL/cg10k_best/frac/bones/"); _M.OUT = pathlib.Path("/home/advantech/Desktop/Tony/VLM/OWL/cg10k_best/frac/bones/expI")

sys.argv = ['bone_expI.py', '--variant', 'age_full', '--seed-off', '0', '--outdir', '/home/advantech/Desktop/Tony/VLM/OWL/cg10k_best/frac/bones/expI/members']
_M.main()

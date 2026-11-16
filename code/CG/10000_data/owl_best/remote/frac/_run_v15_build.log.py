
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

import vert15_probe as _S
sys.argv = ['/home/advantech/Desktop/Tony/VLM/OWL/mw_exp/src/vert15_probe.py', '--stage', 'build', '--out', '/home/advantech/Desktop/Tony/VLM/OWL/cg10k_best/frac/v15', '--bone-matrix', '/home/advantech/Desktop/Tony/VLM/OWL/cg10k_best/frac/bones/bone_matrix.npz', '--emb-dirs', '/home/advantech/Desktop/Tony/VLM/OWL/mw_exp/outputs_vert15/merged_final/emb15', '/home/advantech/Desktop/Tony/VLM/OWL/cg10k_best/frac/emb_v15']
_S.main()

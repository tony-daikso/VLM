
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
sys.argv = ['/home/advantech/Desktop/Tony/VLM/OWL/mw_exp/src/vert15_probe.py', '--stage', 'oof', '--out', '/home/advantech/Desktop/Tony/VLM/OWL/cg10k_best/frac/v15', '--cfgs', 'add', '--lr', '0.001', '--wd', '0.0001', '--seeds', '3', '--device', 'cuda', '--threads', '3']
_S.main()

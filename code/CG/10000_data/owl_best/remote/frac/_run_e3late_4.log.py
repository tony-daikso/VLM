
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

import bone_probe as _S
sys.argv = ['/home/advantech/Desktop/Tony/VLM/OWL/mw_exp/src/bone_probe.py', '--stage', 'modes_oof', '--model', 'E3_late', '--sub', 'std', '--out', '/home/advantech/Desktop/Tony/VLM/OWL/cg10k_best/frac/bones/', '--seed-offs', '4']
_S.main()

import sys, pandas as pd
IB = "/home/advantech/Desktop/Tony/VLM/OWL/mw_exp/outputs_final/integrated_best/"; OF = IB + "../"
sys.argv = [sys.argv[0], IB]; sys.path.insert(0, IB + "scripts"); import ib_stack
M = pd.read_csv("missing_cells.csv")
for fd, c in ib_stack.CFG.items():
    if fd not in set(M.disease): continue
    ids = set(M[M.disease == fd].study_id); have = {}
    for f in c["feats"]:
        p = IB + "features/" + f[1:] if f.startswith("+") else OF + "analysis_%s/%s" % (c["an"], f)
        d = pd.read_csv(p)
        if "err" in d: d = d[d.err.fillna(0) == 0]
        have[f] = len(set(d.study_id) & ids)
    print(fd, "missing", len(ids), have)

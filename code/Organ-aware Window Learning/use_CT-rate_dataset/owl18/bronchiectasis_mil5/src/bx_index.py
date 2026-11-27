#!/usr/bin/env python3
"""bronchiectasis_mil5: training/dev index = cohort rows whose patch file is present on nano5 (listing in work/nano5_cases.txt).
usage: python bx_index.py pilot|full|dev"""
import sys

import pandas as pd

B = "/media/daikso/Tony/CT-rate/owl18/bronchiectasis_mil5"
st = sys.argv[1]
C = pd.read_csv(f"{B}/work/cohort_{st}.csv")
have = {l.strip()[:-4] for l in open(f"{B}/work/nano5_cases.txt") if l.strip().endswith(".npy")}
ok = C.volume.isin(have)
print(st, "cohort", len(C), "present", int(ok.sum()), "missing", C.volume[~ok].tolist()[:20])
C[ok][["volume", "fold", "patient_id", "age", "y_bx", "y_pbt", "w_ipw"]].to_csv(f"{B}/work/index_{st}.csv", index=False)

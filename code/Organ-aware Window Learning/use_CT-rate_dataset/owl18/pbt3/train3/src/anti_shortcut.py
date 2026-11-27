#!/usr/bin/env python3
"""pbt3/train3 anti-shortcut evaluation: runs eval_existing/src/pbt3_eval.py UNCHANGED (exact same metric definitions:
t1 contrasts incl. 肺病數配對 / 年齡+肺病數配對 / kernel 層內, t3 spec .80 incl. 敏感度_確定單純, t5 proxy deciles, t6) with the
score column `s` of master.pkl replaced by one retrained variant's score (train OOF + dev full-refit; dev was already
evaluated once in `pbt3_train.py final`, selection stays on train OOF).  Only the master path line is substituted.
usage: anti_shortcut.py <score_id> [...]      (score_id = column of oof/scores_train_oof_and_dev.csv, or 'ref')
writes train3/anti_shortcut/<score_id>/{tables,logs}"""
import os
import sys

import pandas as pd

O18 = "/media/daikso/Tony/CT-rate/owl18"
T3 = O18 + "/pbt3/train3"
SRC = O18 + "/pbt3/eval_existing/src/pbt3_eval.py"
MASTER = O18 + "/peribronchial_thickening_analysis/work/master.pkl"
LINE = 'M = pd.read_pickle(FA + "/work/master.pkl")'

for sid in sys.argv[1:]:
    od = os.path.join(T3, "anti_shortcut", sid)
    os.makedirs(od + "/work", exist_ok=True)
    M = pd.read_pickle(MASTER)
    if sid != "ref":
        S = pd.read_csv(T3 + "/oof/scores_train_oof_and_dev.csv", index_col=0)
        s = S[sid].reindex(M.index)
        assert s.notna().all(), sid
        M["s"] = s.values
    mp = od + "/work/master_s.pkl"
    M.to_pickle(mp)
    src = open(SRC).read()
    assert src.count(LINE) == 1
    src = src.replace(LINE, f'M = pd.read_pickle({mp!r})')
    os.environ["PBT3_E"] = od
    print("=== anti-shortcut eval", sid, flush=True)
    exec(compile(src, SRC + f" [s={sid}]", "exec"), {"__name__": "__main__"})
    os.remove(mp)

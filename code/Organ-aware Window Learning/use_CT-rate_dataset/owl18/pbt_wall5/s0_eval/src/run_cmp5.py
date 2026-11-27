#!/usr/bin/env python3
"""Run the UNCHANGED pbt_wall/compare/src/compare.py (imported read-only) with its output root redirected to pbt_wall5/s0_eval
(-> tables/<tag>/), optionally replacing the H·B baseline by a 5 mm baseline score CSV.
usage: run_cmp5.py [--hb5 CSV COL [BXCOL]] -- <compare.py args: --tag T --cases F --registry R [--final] ...>"""
import sys

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/pbt_wall/compare/src")
import compare as C  # noqa: E402
import pandas as pd  # noqa: E402

C.CMP = "/media/daikso/Tony/CT-rate/owl18/pbt_wall5/s0_eval"
argv = sys.argv[1:]
if argv and argv[0] == "--hb5":
    j = argv.index("--")
    spec, argv = argv[1:j], argv[j:]
    csv, col = spec[0], spec[1]
    bxcol = spec[2] if len(spec) > 2 else None
    _orig = C.load_base

    def load_base5(final):
        D, cfg = _orig(final)
        B = pd.read_csv(csv, index_col=0)
        B = B[B.index.isin(D.index)]
        if "fold" in B:
            bt = B[D.split.reindex(B.index) == "train"]
            assert (bt.fold.values == D.fold.reindex(bt.index).values).all(), "5 mm baseline fold != split.csv fold"
        D["HB"] = B[col].reindex(D.index)
        if bxcol:
            D["HBbx"] = B[bxcol].reindex(D.index)
        n0 = len(D)
        D = D[D.HB.notna() & D.HBbx.notna()]
        C.log(f"5 mm baseline {csv}:{col} bx={bxcol}; rows {n0} -> {len(D)} with a baseline score")
        cfg = dict(cfg, best_score_id=f"5mm:{col}" + (f" / bx {bxcol}" if bxcol else " / bx opt6"))
        return D, cfg

    C.load_base = load_base5
if argv and argv[0] == "--":
    argv = argv[1:]
sys.argv = ["compare.py"] + argv
C.main()

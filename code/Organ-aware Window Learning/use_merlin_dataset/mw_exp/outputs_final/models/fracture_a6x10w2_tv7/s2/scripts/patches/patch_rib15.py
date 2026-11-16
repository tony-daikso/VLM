import sys
src, dst, add = sys.argv[1:4]
t = open(src).read()
o = 'rp = pd.read_csv(MW / "outputs_fracture/analysis_rib/rib_positives_parsed.csv").set_index("id")'
assert o in t; t = t.replace(o, 'rp = pd.read_csv(RIBPOS).set_index("id")   # S2: train rows of rib_positives_parsed.csv (id/split/side/rib_levels)')
o = 'RIBU = ["rib_left_1_4"]'
assert o in t; t = t.replace(o, 'RIBPOS = Path.home() / "Tony/s2/data/merlin/rib_positives_train.csv"\n' + o, 1)
o = 'ap.add_argument("--stage", required=True, choices=["build", "oof"])'
assert o in t; t = t.replace(o, 'ap.add_argument("--stage", required=True, choices=["build", "oof", "full", "repro0", "score"])\n'
    '    ap.add_argument("--full-out", default=None); ap.add_argument("--cg-matrix", default=None)\n'
    '    ap.add_argument("--models", nargs="*", default=[]); ap.add_argument("--score-out", default=None)')
o = '''    if a.stage == "build":
        build(a, out)
        return
'''
assert o in t; t = t.replace(o, o + '''    if a.stage == "full":
        for v in a.variants:
            full_run(a, v, a.seeds, torch.device(a.device))
        return
    if a.stage == "repro0":
        repro0(a, a.variants[0], torch.device(a.device))
        return
    if a.stage == "score":             # score-only: saved models -> any l_matrix-layout file (--out = its dir)
        r = score_matrix(a.models, out / "l_matrix.npz", torch.device(a.device), False, a)
        res = {"ids": r[0]["ids"], "split": r[0]["split"], "logit": np.mean([q["logit"] for q in r], 0),
               "site_logit": np.mean([q["site_logit"] for q in r], 0)}
        if "inst" in r[0]:
            res["inst"] = np.mean([q["inst"] for q in r], 0)
        np.savez(a.score_out, **res); print("scored", len(res["ids"]), "rows with", len(r), "models ->", a.score_out)
        return
''')
i = t.index('\n\ndef main():')
t = t[:i] + open(add).read() + t[i:]
open(dst, "w").write(t); print("wrote", dst)

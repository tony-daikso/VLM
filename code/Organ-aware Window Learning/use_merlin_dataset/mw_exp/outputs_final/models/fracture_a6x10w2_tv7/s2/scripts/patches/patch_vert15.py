import sys
src, dst, add = sys.argv[1:4]
t = open(src).read()
o = 'ap.add_argument("--stage", required=True, choices=["build", "oof"])'
assert o in t; t = t.replace(o, 'ap.add_argument("--stage", required=True, choices=["build", "oof", "full", "repro0", "score"])\n'
    '    ap.add_argument("--hp-json", default=None); ap.add_argument("--full-out", default=None)\n'
    '    ap.add_argument("--cg-matrix", default=None); ap.add_argument("--models", nargs="*", default=[])\n'
    '    ap.add_argument("--score-out", default=None)')
o = '''    if a.stage == "build":
        build(a, out)
    else:
        oof_stage(a, out, torch.device(a.device))'''
assert o in t; t = t.replace(o, '''    if a.stage == "build":
        build(a, out)
    elif a.stage == "full":
        full_stage(a, out, torch.device(a.device))
    elif a.stage == "repro0":
        repro0_stage(a, out, torch.device(a.device))
    elif a.stage == "score":           # score-only: saved models -> any v15-layout matrix (--out = dir of v15_matrix.npz)
        r = score_matrix(a.models, out / "v15_matrix.npz", torch.device(a.device))
        np.savez(a.score_out, ids=r[0]["ids"], split=r[0]["split"], logit=np.mean([q["logit"] for q in r], 0),
                 site_logit=np.mean([q["site_logit"] for q in r], 0), logit_per_model=np.stack([q["logit"] for q in r]))
        print("scored", len(r[0]["ids"]), "rows with", len(r), "models ->", a.score_out)
    else:
        oof_stage(a, out, torch.device(a.device))''')
i = t.index('\n\ndef main():')
t = t[:i] + open(add).read() + t[i:]
open(dst, "w").write(t); print("wrote", dst)

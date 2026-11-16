import sys
src, dst, add = sys.argv[1:4]
t = open(src).read()
def rep(o, n, cnt=1):
    global t
    assert t.count(o) == cnt, (o, t.count(o)); t = t.replace(o, n)
rep('B = MW / "outputs_fracture/bones"\n', 'B = Path.home() / "Tony/s2/data/merlin/bones"          # S2: bone_matrix / rib_matrix (mean pool)\n'
    'META = Path.home() / "Tony/s2/data/merlin/meta_expI.csv"  # S2: expI meta.csv columns used here (train/val only)\n'
    'HPJ = Path.home() / "Tony/s2/data/merlin/E3_late.json"    # S2: rerun/std/E3_late.json\n'
    'RIBPOS = Path.home() / "Tony/s2/data/merlin/rib_positives_train.csv"\n')
rep('def unit_setup(cfg, ids, Eb, Pb):', 'def unit_setup(cfg, ids, Eb, Pb, base=None):')
rep('    zb = np.load(B / "bone_matrix.npz", allow_pickle=True, mmap_mode="r")', '    base = base or B\n    zb = np.load(base / "bone_matrix.npz", allow_pickle=True, mmap_mode="r")')
rep('        zr = np.load(B / "rib_matrix.npz", allow_pickle=True)', '        zr = np.load(base / "rib_matrix.npz", allow_pickle=True)')
rep('rp = pd.read_csv(MW / "outputs_fracture/analysis_rib/rib_positives_parsed.csv").set_index("id")', 'rp = pd.read_csv(RIBPOS).set_index("id")')
rep('meta = pd.read_csv(OUT / "meta.csv", index_col=0', 'meta = pd.read_csv(META, index_col=0')
rep('hp = json.loads((B / "rerun/std/E3_late.json").read_text())["hp"]', 'hp = json.loads(HPJ.read_text())["hp"]')
rep('''    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    run(a.variant, a.seed_off, torch.device(a.device), a.outdir)''', '''    ap.add_argument("--full", action="store_true", help="S2: full-train refit (seeds --seed-offs) -> --outdir")
    ap.add_argument("--repro0", action="store_true"); ap.add_argument("--seed-offs", nargs="*", type=int, default=None)
    ap.add_argument("--cg-base", default=None, help="dir with bone_matrix.npz/rib_matrix.npz of CG rows (scored)")
    ap.add_argument("--score", nargs="*", default=None, help="score-only: model files; --cg-base = matrix dir; --score-out")
    ap.add_argument("--score-out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.full:
        full_run(a.variant, a.seed_offs if a.seed_offs is not None else [a.seed_off], torch.device(a.device), a.outdir, a.cg_base)
    elif a.repro0:
        repro0(a.variant, torch.device(a.device))
    elif a.score is not None:
        r = score_matrix(a.score, a.cg_base, torch.device(a.device))
        np.savez(a.score_out, ids=r[0]["ids"], split=r[0]["split"], logit=np.mean([q["logit"] for q in r], 0),
                 site_logit=np.mean([q["site_logit"] for q in r], 0), inst=np.mean([q["inst"] for q in r], 0))
        print("scored", len(r[0]["ids"]), "rows with", len(r), "models ->", a.score_out)
    else:
        run(a.variant, a.seed_off, torch.device(a.device), a.outdir)''')
i = t.index('\n\ndef main():')
t = t[:i] + open(add).read() + t[i:]
open(dst, "w").write(t); print("wrote", dst)

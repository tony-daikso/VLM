"""U6 (all5mm middle stacks): input / output path presets shared by u6_n3_emb.py, u6_n3_stack.py, u6_fib_r2.py, u6_fib3.py.

--preset orig : the ORIGINAL base outputs (A6000 backup on CT-rate + nodule3) -> validation gate, output out_repro/
--preset 5mm  : the all5mm re-extracted bases (U3 RADAR 5 bases, U4 OWL probe, U5 opt6 heads) -> output out5mm/
Every path can be overridden individually (--radar-root, --owl-root, --opt6-runs, --emb-runs, --radar-h5, --out).

Layout expected under each root (= the original layout):
  radar_root/<lin_gate|mlp_gate|shared_mlp|organ_attn|xgb>/{oof_scores.csv,dev_scores.csv}    (18 finding columns)
  owl_root/<E2__sel__stdunit|E3_late__sel__stdunit|E0__sel__stdunit>/{oof_scores.csv,dev_scores.csv}
  opt6_runs/<run>/{meta.json,oof_scores.csv,dev_scores.csv}                                 (columns = the run's tasks)
  emb_runs/<lin_r_cum|lin_r_soft>/{meta.json,oof_scores.csv,dev_scores.csv}                 (written by u6_n3_emb.py)
Only oof_scores.csv / dev_scores.csv are ever opened (never test_locked_scores.csv)."""
import json
import os

O = "/media/daikso/Tony/CT-rate/owl18"
BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/ctrate_owl18"
A6 = "/home/advantech/Desktop/Tony/VLM/ctrate_owl18"
H = O + "/all5mm/heads"
U6 = H + "/U6_stacks"
STACK_REF_META = BK + "/owl_probe/full/runs/stack_radar5_owl3/meta.json"

PRESETS = {
    "orig": dict(radar_root=BK + "/radar_models", owl_root=BK + "/owl_probe/full/runs", opt6_runs=BK + "/opt6/runs",
                 emb_runs=O + "/nodule3/emb/runs", radar_h5=BK + "/data/ctrate_radar.h5", out=U6 + "/out_repro"),
    "5mm": dict(radar_root=H + "/U3_radar_base/out5mm", owl_root=H + "/U4_owl_probe/out5mm", opt6_runs=H + "/U5_opt6/out5mm",
                emb_runs=U6 + "/out5mm/nodule3_emb/runs", radar_h5=O + "/all5mm/features/radar5/ctrate_radar5.h5",
                out=U6 + "/out5mm"),
}
KEYS = ("radar_root", "owl_root", "opt6_runs", "emb_runs", "radar_h5", "out")


def add_args(ap):
    ap.add_argument("--preset", choices=sorted(PRESETS), default="orig")
    for k in KEYS:
        ap.add_argument("--" + k.replace("_", "-"), default=None)


def resolve(a):
    for k in KEYS:
        if getattr(a, k) is None:
            setattr(a, k, PRESETS[a.preset][k])
    return a


def base8(a):
    """(names, dirs) of the 8 stack_radar5_owl3 bases in the ORIGINAL order (5 RADAR + 3 OWL), dirs re-rooted."""
    meta = json.load(open(STACK_REF_META))
    names, dirs = list(meta["bases"]), []
    for n, p in zip(names, meta["base_dirs"]):
        src, sub = n.split(":", 1)
        assert os.path.basename(p) == sub, (n, p)
        dirs.append(os.path.join(a.radar_root if src == "radar" else a.owl_root, sub))
    return names, dirs, meta["findings"]


def describe(a):
    return {k: getattr(a, k) for k in ("preset",) + KEYS}

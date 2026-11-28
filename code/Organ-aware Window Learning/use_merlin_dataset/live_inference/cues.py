"""A+ report cues for one job -> JOB/work/cue_scores.json {"grade_scores": {...}, "unit_scores": {...}} (read by
stage_cli.write_report_inputs -> work/report_inputs.json -> report/build_one_prompt.py). Models: models/report_cues/
(report_cues_loader.cue; refit on Merlin train by the refit agent, val-reproduced).
  grade cues  hs_grade / asc_amount / ath_grade = LR(OWL production prob [, -(liver_hu_med - spleen_hu_med)], Pillar
              organ probe); computed only when that disease's production prob exists (else absent -> builder 'unknown').
              liver/spleen_hu_med = m4ext_units.py (/media/daikso/Tony/OWL/m4ext/scripts, the A+ attrs source).
  unit cues   kidney (R, L) / vertebra (T8..L5) = unit_cues.py: peer OWL unit probes (models/report_cues/owl_unit_probe,
              saved peer fits) on m4 unit tokens rebuilt from this job (organ3 + hn crop tokens; vert15 + bone3 tokens)
              -> report_cues kidney / vertebra stacks (+ Pillar unit probe, + geom15/m4ext geometry). Needs Pillar feats.
Inputs: work/pillar/feats/<cid>.npz (pillar_one.py), work/scores/<disease>.json (classification).
usage: python cues.py JOB_DIR
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_live import MODELS, PY, Job, write_json  # noqa: E402

M4EXT = Path("/media/daikso/Tony/OWL/m4ext/scripts/m4ext_units.py")
GRADE = {"hs_grade": "hepatic_steatosis", "asc_amount": "ascites", "ath_grade": "atherosclerosis"}


def m4ext(job: Job) -> dict:
    import pandas as pd
    d = job.sub("feat")
    out = d / "m4ext_units.csv"
    if not out.exists():
        (d / "ids.txt").write_text(job.cid + "\n")
        t = time.time()
        subprocess.run([str(PY), "-W", "ignore", str(M4EXT), str(d / "ids.txt"), str(job.base), str(out), "1"],
                       capture_output=True, text=True, check=True)
        job.timing("cues:m4ext", time.time() - t)
    df = pd.read_csv(out)
    return df[df.study_id.astype(str) == job.cid].iloc[0].to_dict()


def run(job: Job):
    import importlib.util
    t0 = time.time()
    res = {"grade_scores": {}, "notes": {}}
    pf = job.work / "pillar/feats" / f"{job.cid}.npz"
    if not pf.exists():
        res["notes"]["all"] = "no Pillar-0 features (pillar_one.py not run)"
        write_json(job.work / "cue_scores.json", res)
        return res
    z = np.load(pf)
    pil = {k: z[k] for k in ("vec64", "vec16", "w64", "w16")}
    spec = importlib.util.spec_from_file_location("report_cues_loader", str(MODELS / "report_cues/report_cues_loader.py"))
    L = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L)
    mx = m4ext(job)
    for cue, dis in GRADE.items():
        sp = job.work / "scores" / f"{dis}.json"
        prob = json.loads(sp.read_text()).get("prob") if sp.exists() else None
        if prob is None:
            res["notes"][cue] = f"{dis} production prob pending"
            continue
        inp = {"owl": float(prob), "pillar": pil}
        if cue == "hs_grade":
            inp.update(liver_hu_med=float(mx.get("liver_hu_med", np.nan)), spleen_hu_med=float(mx.get("spleen_hu_med", np.nan)))
        res["grade_scores"][cue] = float(L.cue(cue, inp))
    try:                                       # kidney R/L + vertebra T8..L5 (unit_cues.py: peer OWL unit probes + stacks)
        import unit_cues
        det = {}
        res["unit_scores"] = unit_cues.unit_scores(job, pil, mx, det)
        res["unit_detail"] = det
    except Exception as e:  # noqa: BLE001   (absent -> builder writes 'unknown', as for training cases without them)
        res["notes"]["unit_scores"] = f"unit cues failed: {type(e).__name__}: {str(e)[:200]}"
    write_json(job.work / "cue_scores.json", res)
    job.timing("cues", time.time() - t0)
    print(json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    run(Job(sys.argv[1]))

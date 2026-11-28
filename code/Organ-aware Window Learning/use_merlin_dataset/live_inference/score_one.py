"""Single-CT vision driver (CT-rate 3080). Runs the per-case stages on one job dir; each stage is idempotent-ish and logs
its timing to JOB/work/timing.jsonl.

stages (default all, in this order):
  ingest     ingest.py        in/ (NIfTI | DICOM dir | zip) -> work/raw.nii.gz + work/meta.json
  base       base.py          TS297 masks + 12 OWL units + 5-window emb + 17 bone units (cg10k_run functions)
  fracture   frac_one.py      1.5 mm sub-pipelines (v15 Dataset292, ribs15 Dataset295, pelvis/spine crops), fracture
                              features + saved a6x10w2_tv7 models -> work/scores/fracture_raw.json
  features   disease_feats.py (if present) crops/handcrafted inputs of the other 13 production stacks;
             measure.py       (if present) site measurements -> work/measurements.json
  classify   models_api.py    raw score -> calib (Merlin Platt; fracture per source) -> thresholds/status -> work/scores/
  attention  cam_live.py      E3_late voxel CAM -> out/ct.nii.gz, units_label, labels.json, att_<key>, attention_meta.json
  assemble   assemble_case.py -> out/case.json
usage: python score_one.py JOB_DIR [--stages ingest,base,...] [--dataset cases|cases_cg|...]
"""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_live import PY, Job, write_json  # noqa: E402

ALL = ["ingest", "base", "fracture", "features", "classify", "attention", "assemble"]


def sh(job: Job, step: str, args: list[str]):
    """run a stage script in its own process (frees GPU memory between stages); stdout/stderr -> work/logs/<step>.log"""
    (job.work / "logs").mkdir(exist_ok=True)
    t = time.time()
    with open(job.work / "logs" / f"{step}.log", "a") as lg:
        r = subprocess.run([str(PY), "-W", "ignore", *args], stdout=lg, stderr=subprocess.STDOUT, cwd=str(HERE))
    job.timing(f"proc:{step}", time.time() - t, rc=r.returncode)
    if r.returncode != 0:
        tail = (job.work / "logs" / f"{step}.log").read_text()[-1500:]
        raise SystemExit(f"stage {step} failed (rc {r.returncode})\n{tail}")


def classify(job: Job):
    import models_api
    from source_calib import detect_source
    t = time.time()
    meta = job.meta
    src = meta.get("source_detect") or detect_source(meta)
    res = models_api.score_all(job, src["source"])
    write_json(job.work / "scores" / "_summary.json", {d: {k: r.get(k) for k in ("prob", "status", "raw_score", "reason")}
                                                         for d, r in res.items()})
    job.timing("classify", time.time() - t, source=src["source"])
    print("classify " + " ".join(f"{d[:6]}={'pend' if r['prob'] is None else round(r['prob'], 3)}" for d, r in res.items()),
          flush=True)


def run(job_dir, stages, dataset=""):
    job = Job(job_dir)
    for st in stages:
        t = time.time()
        if st == "ingest":
            sh(job, st, ["ingest.py", str(job.dir)] + (["--dataset", dataset] if dataset else []))
        elif st == "base":
            sh(job, st, ["base.py", str(job.dir)])
        elif st == "fracture":
            sh(job, st, ["frac_one.py", str(job.dir)])
        elif st == "features":
            for scr in ("disease_feats.py", "measure.py"):
                if (HERE / scr).exists():
                    sh(job, scr[:-3], [scr, str(job.dir)])
                else:
                    job.timing(f"skip:{scr}", 0, reason="not deployed")
        elif st == "classify":
            classify(job)
        elif st == "attention":
            sh(job, st, ["cam_live.py", str(job.dir)])
        elif st == "assemble":
            importlib.import_module("assemble_case").run(job)
        job.timing(f"stage:{st}", time.time() - t)
        print(f"[{time.strftime('%H:%M:%S')}] {st} {time.time() - t:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir")
    ap.add_argument("--stages", default=",".join(ALL))
    ap.add_argument("--dataset", default="")
    a = ap.parse_args()
    run(a.job_dir, [s for s in a.stages.split(",") if s], a.dataset)


if __name__ == "__main__":
    main()

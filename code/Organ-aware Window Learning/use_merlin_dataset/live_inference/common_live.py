"""Shared paths + job layout for the OWL live single-CT vision driver (runs on CT-rate, env ~/miniconda3/envs/radar).

Job layout (all runtime files under /media/daikso/Tony/owl_live/jobs/<job_id>/):
  in/                      what the backend pushed (raw upload: NIfTI file, DICOM folder or zip; or out/ct.nii.gz)
  work/meta.json           ingest.py: cid, source, chosen series, phase, scanner, age, sex, dataset/source tag, QC flags
  work/raw.nii.gz          source-resolution NIfTI (int16 HU; DICOM -> select_convert 1.5x1.5x3 mm RAS; NIfTI = as given)
                           = input of every 1.5 mm sub-pipeline (v15, ribs15, pv15, gs15, GS6, crops from "original CT")
  work/base/               cg10k_run.py layout for ONE id <cid>: masks/ prep/ patches/ emb/<wk>/ emb_bones/<wk>/ (+ ids.txt)
  work/frac/               fracture single-case working dir (CG-W-like layout)
  work/dis/<disease>/      per-disease crops/emb/feature scratch
  work/features/<d>.json   per-disease model inputs (feature dict) for the model loader
  work/measurements.json   site measurements
  work/scores/<d>.json     {disease, prob, raw_score, score_kind, status, reason, ...}
  work/timing.jsonl        one line per step {step, seconds, ...}
  out/                     site contract (ct.nii.gz, units_label.nii.gz, labels.json, att_<key>.nii.gz, attention_meta.json, case.json)
GPU: every GPU step holds an exclusive flock on GPU_LOCK (other users + refit job share the 3080).
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import time
from pathlib import Path

HOME = Path.home()
LIVE = Path(os.environ.get("OWL_LIVE", "/media/daikso/Tony/owl_live"))
CODE = LIVE / "code"
JOBS = LIVE / "jobs"
MODELS = LIVE / "models"
GPU_LOCK = LIVE / "gpu.lock"
PY = HOME / "miniconda3/envs/radar/bin/python"

BK = Path("/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL")
MW = BK / "mw_exp"
OF = MW / "outputs_final"
AC = OF / "integrated_best/scripts/analysis_code"
CGB = BK / "cg10k_best"
CGI = HOME / "OWL/cg10k_infer"
MERLIN = Path("/media/daikso/Tony/VLM/data/CT/merlin")      # Merlin script tree on CT-rate (rib_ft, push90, ...)
TS297 = HOME / (".totalsegmentator/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj/"
                "nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres")
SPLIT = BK / "data/split.csv"

DISEASES = ["hepatic_steatosis", "surgically_absent_gallbladder", "splenomegaly", "hydronephrosis",
            "abdominal_aortic_aneurysm", "atherosclerosis", "osteopenia", "bowel_obstruction", "appendicitis",
            "ascites", "free_air", "gallstones", "biliary_ductal_dilation", "fracture"]
DIS_ZH = {"hepatic_steatosis": "脂肪肝", "surgically_absent_gallbladder": "膽囊切除", "splenomegaly": "脾腫大",
          "gallstones": "膽結石", "biliary_ductal_dilation": "膽管擴張", "hydronephrosis": "腎水腫",
          "abdominal_aortic_aneurysm": "腹主動脈瘤", "atherosclerosis": "動脈粥狀硬化", "osteopenia": "骨質減少",
          "fracture": "骨折", "bowel_obstruction": "腸阻塞", "appendicitis": "闌尾炎", "ascites": "腹水",
          "free_air": "腹腔游離氣體"}


def safe_id(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", s)[:64] or "case"


class Job:
    def __init__(self, job_dir):
        self.dir = Path(job_dir).resolve()
        self.inp, self.work, self.out = self.dir / "in", self.dir / "work", self.dir / "out"
        for d in (self.work, self.out):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def meta(self) -> dict:
        p = self.work / "meta.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def save_meta(self, m: dict):
        write_json(self.work / "meta.json", m)

    @property
    def cid(self) -> str:
        return self.meta.get("cid") or safe_id(self.dir.name)

    @property
    def raw(self) -> Path:
        return self.work / "raw.nii.gz"

    @property
    def base(self) -> Path:
        return self.work / "base"

    def sub(self, *p) -> Path:
        d = self.work.joinpath(*p)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def timing(self, step: str, seconds: float, **kw):
        with open(self.work / "timing.jsonl", "a") as f:
            f.write(json.dumps(dict(step=step, seconds=round(seconds, 2), t=time.strftime("%H:%M:%S"), **kw)) + "\n")


@contextlib.contextmanager
def timed(job: Job, step: str, **kw):
    t = time.time()
    yield
    job.timing(step, time.time() - t, **kw)


@contextlib.contextmanager
def gpu_lock():
    """exclusive 3080 section shared by all owl_live processes (not other users: they are only checked, never killed)."""
    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(GPU_LOCK, os.O_CREAT | os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        yield
    finally:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def gpu_free_mib() -> int:
    import subprocess
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout.split(",")
        return int(o[1]) - int(o[0])
    except Exception:  # noqa: BLE001
        return -1


def write_json(p: Path, obj, indent=1):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=indent, default=_jdef))
    os.replace(tmp, p)


def _jdef(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))

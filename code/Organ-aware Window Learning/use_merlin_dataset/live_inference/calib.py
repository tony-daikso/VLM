"""Merlin Platt calibration + method-1 thresholds for the 14 production disease scores (live inference).

Files (copied from Mac VLM/data/CT/merlin/report_gen/, never refit here):
  MODELS/_shared/calib.json        per disease {a, b, ...}: prob = sigmoid(a * raw_score + b), fit on Merlin TRAIN OOF
                                   (report_gen/oof/calibrate.py: LogisticRegression(C=1e6) on the single raw score)
  MODELS/_shared/thresholds.csv    method1 t_neg / t_pos / t_f1 (train OOF; prob scale)
  MODELS/_shared/MANIFEST_calib.json  provenance + sha256
Verified 11-27: platt(scores_trval.csv val raw) reproduces the prob of all 14 findings in the 8 demo
cases/AC*/case.json (max |d| 5.4e-5 = 4-decimal rounding).

The raw score handed to platt() MUST be on the same scale as report_gen/oof/assemble_scores.py (SCORE_KIND).
A disease's model dir may ship its own calibration (MODELS/<disease>/calib.json {a, b, score_kind}) when its production
model changed after calib.json was made (e.g. gallstones -> gs15_ft): that file then wins over the shared one; likewise
MODELS/<disease>/thresholds.json {t_neg, t_pos, t_f1} (method-1 rule refit on the new model's train-OOF prob).
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

MODELS = Path(os.environ.get("OWL_LIVE", "/media/daikso/Tony/owl_live")) / "models"
SHARED = MODELS / "_shared"

# raw-score scale per disease as fed to calibrate.py (assemble_scores.py SRC)
SCORE_KIND = {
    "hepatic_steatosis": "integrated_best GBM stack output `stack` (ib_apply.py; same column as *_val.csv 'stack')",
    "surgically_absent_gallbladder": "integrated_best GBM stack `stack`",
    "splenomegaly": "integrated_best GBM stack `stack`",
    "abdominal_aortic_aneurysm": "integrated_best GBM stack `stack`",
    "bowel_obstruction": "integrated_best GBM stack `stack`",
    "biliary_ductal_dilation": "integrated_best BD5 GBM stack `stack`",
    "hydronephrosis": "region_units bstack column 'REF＋全部單元頭' (bstack_apply.py output)",
    "atherosclerosis": "region_units bstack column 'REF＋全部單元頭＋HU'",
    "ascites": "region_units bstack column 'REF＋U_org' (LR decision_function)",
    "free_air": "region_units bstack column 'REF＋全部單元頭' (LR decision_function)",
    "gallstones": "gs15_ft full-train L2_h15cnn LR decision_function (models/gallstones/calib.json + thresholds.json override the shared N_U ones)",
    "osteopenia": "osteopenia_v15 '5win+v15' LR decision_function (C=0.1)",
    "appendicitis": "REF＋U_rlq_cs LR (StandardScaler+LR C=0.1 balanced) decision_function",
    "fracture": "a6x10w2_tv7 S3n·max `selected` = max(site_vert, site_rib, site_pel) logits (integ/stacker.pkl)",
}

_CAL = None
_TH = None


def _load():
    global _CAL, _TH
    if _CAL is None:
        _CAL = json.loads((SHARED / "calib.json").read_text())
        _TH = {}
        with open(SHARED / "thresholds.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                _TH[r["disease"]] = {k: float(r[k]) for k in ("t_neg", "t_pos", "t_f1")}
    return _CAL, _TH


def calib_params(disease: str) -> dict:
    """{a, b, source_file}; a model-dir calib.json (if present) overrides the shared one."""
    own = MODELS / disease / "calib.json"
    if own.exists():
        d = json.loads(own.read_text())
        return dict(a=float(d["a"]), b=float(d["b"]), source_file=str(own), score_kind=d.get("score_kind"))
    cal, _ = _load()
    return dict(a=float(cal[disease]["a"]), b=float(cal[disease]["b"]), source_file=str(SHARED / "calib.json"),
                score_kind=SCORE_KIND.get(disease))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def platt(disease: str, raw_score: float, source: str = "merlin") -> float:
    """Merlin Platt prob. For fracture with a non-Merlin source use source_calib.calibrate_fracture()."""
    if source != "merlin" and disease == "fracture":
        from source_calib import calibrate_fracture
        return calibrate_fracture(raw_score, source)["prob"]
    c = calib_params(disease)
    return sigmoid(c["a"] * float(raw_score) + c["b"])


def thresholds(disease: str) -> dict:
    own = MODELS / disease / "thresholds.json"
    if own.exists():
        d = json.loads(own.read_text())
        return {k: float(d[k]) for k in ("t_neg", "t_pos", "t_f1")}
    _, th = _load()
    return dict(th[disease])


def status(prob: float, th: dict) -> str:
    if prob >= th["t_f1"]:
        return "positive"
    if prob >= th["t_neg"]:
        return "suspicious"
    return "negative"


def spec95_flag(prob: float, th: dict) -> bool:
    return bool(prob > th["t_pos"])


EXT_THR = SHARED / "fracture_source_calib" / "thresholds_external.json"


def thresholds_for(disease: str, source: str = "merlin") -> tuple[dict, str]:
    """(thresholds, threshold_set). Fracture from a non-Merlin source uses the CG-dev thresholds fitted on the
    externally calibrated prob (fit_frac_source_thresholds.py, user decision 11-27); everything else = Merlin method 1."""
    if disease == "fracture" and source != "merlin" and EXT_THR.exists():
        t = json.loads(EXT_THR.read_text())
        return {k: float(t[k]) for k in ("t_neg", "t_pos", "t_f1")}, "external_cg_dev (fracture_source_calib/thresholds_external.json)"
    own = MODELS / disease / "thresholds.json"
    return thresholds(disease), (f"merlin_method1 ({disease}/thresholds.json)" if own.exists() else "merlin_method1 (_shared/thresholds.csv)")


def finding(disease: str, raw_score, source: str = "merlin") -> dict:
    """raw score -> {prob, t_neg, t_pos, t_f1, status, spec95_flag, calibration, threshold_set}; raw None -> prob None."""
    th, tset = thresholds_for(disease, source)
    if raw_score is None or (isinstance(raw_score, float) and math.isnan(raw_score)):
        return dict(prob=None, **th, status=None, spec95_flag=None, threshold_set=tset)
    if disease == "fracture":
        from source_calib import calibrate_fracture
        r = calibrate_fracture(raw_score, source)
        p, cinfo = r["prob"], r["calibration"]
    else:
        c = calib_params(disease)
        p = sigmoid(c["a"] * float(raw_score) + c["b"])
        cinfo = dict(kind="merlin_platt", a=c["a"], b=c["b"], file=c["source_file"])
    return dict(prob=p, **th, status=status(p, th), spec95_flag=spec95_flag(p, th), calibration=cinfo, threshold_set=tset)

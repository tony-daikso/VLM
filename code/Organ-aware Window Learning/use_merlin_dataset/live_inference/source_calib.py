"""Per-source fracture calibration (user decision 11-27: keep the production fracture model a6x10w2_tv7, calibrate by source).

source 'merlin'   -> unchanged Merlin Platt (calib.json, fit on Merlin train OOF)
source 'external' -> Platt recalibration fitted on CG 10k phase-1 DEV only (definition B labels; fit_frac_source_calib.py),
                     loaded from MODELS/_shared/fracture_source_calib/external_platt.json. Both maps take the raw
                     `selected` logit (max of the 3 site logits). AUROC is unchanged (monotone map); only prob/status move.
Thresholds stay the Merlin method-1 ones (prob scale), so a recalibrated prob is judged against the same t_neg/t_f1.

Source detection (detect_source(meta)):
  1. meta['dataset'] / meta['source_tag'] (job-level tag from the backend): 'merlin' -> merlin; 'cg', 'cases_cg',
     'external', anything else non-empty -> external.
  2. DICOM header: InstitutionName / Manufacturer / Model / StationName. Merlin is a NIfTI-only public dataset
     (Stanford), so a DICOM upload is external unless InstitutionName matches /stanford/i.
  3. NIfTI without metadata (and no tag) -> external (conservative: the shift we observed is external-vs-Merlin).
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

MODELS = Path(os.environ.get("OWL_LIVE", "/media/daikso/Tony/owl_live")) / "models"
EXT_FILE = MODELS / "_shared" / "fracture_source_calib" / "external_platt.json"
MERLIN_TAGS = {"merlin", "cases", "merlin_val", "merlin_demo"}
_EXT = None


def detect_source(meta: dict) -> dict:
    tag = str(meta.get("dataset") or meta.get("source_tag") or "").strip().lower()
    if tag:
        return dict(source="merlin" if tag in MERLIN_TAGS else "external", rule=f"job tag dataset={tag}")
    dcm = meta.get("dicom") or meta
    inst = str(dcm.get("institution") or dcm.get("InstitutionName") or "")
    if meta.get("input_kind") == "dicom" or inst or dcm.get("manufacturer"):
        if re.search(r"stanford", inst, re.I):
            return dict(source="merlin", rule=f"DICOM InstitutionName={inst}")
        return dict(source="external", rule=f"DICOM upload (institution={inst or 'n/a'}, "
                                             f"manufacturer={dcm.get('manufacturer') or 'n/a'})")
    return dict(source="external", rule="NIfTI without metadata/tag -> external (default)")


def _ext():
    global _EXT
    if _EXT is None:
        if not EXT_FILE.exists():
            raise FileNotFoundError(f"{EXT_FILE} missing (run fit_frac_source_calib.py)")
        _EXT = json.loads(EXT_FILE.read_text())
    return _EXT


def _sig(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def calibrate_fracture(raw_score: float, source: str = "merlin") -> dict:
    s = float(raw_score)
    if source == "merlin":
        from calib import calib_params
        c = calib_params("fracture")
        return dict(prob=_sig(c["a"] * s + c["b"]),
                    calibration=dict(kind="merlin_platt", source="merlin", a=c["a"], b=c["b"], file=c["source_file"]))
    e = _ext()
    return dict(prob=_sig(e["a"] * s + e["b"]),
                calibration=dict(kind="external_platt", source=source, a=e["a"], b=e["b"], file=str(EXT_FILE),
                                 fit=e.get("fit_desc")))

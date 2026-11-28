#!/usr/bin/env python3
"""Live report stage, step 1: one job -> the exact method-4 A+ (T_unit_gt_pil) prompt.

The prompt text is produced by the ORIGINAL builders, imported unchanged from m4src/ (byte-identical copies of the
A6000 code_f files that built improve/data_unit_pil, md5 in m4src/MD5SUMS):
  1. build_jsonl.make_prompt(meta, probs, meas, calib, hu=hu, demographics=True)   (prompt v1: phase / scanner,
     age / sex, 14 calibrated probabilities, aorta / spleen measurements with the train calibration, liver / spleen HU,
     aortoiliac wall calcification)
  2. the unit line (improve/build_unit_data.py): m4_common.render_unit_line(kid, vert) + replace_unit_line, values
     rounded to 2 decimals exactly as build_unit_data's `v` (None / "" / NaN -> unknown / level left out)
  3. the grade line (build_unit_data.py --grade-cue-gt, A+): grade_line_from_scores(prompt, grade_scores, grade_cue_thr)
     + replace_grade_line; an item is shown only when its disease cue (2 decimals as written) >= grade_cue_thr.
Rounding is the original one: probabilities fnum(x, 4) then "%.2f"; aorta fnum(mm, 3) -> a*mm/10+b "%.1f";
spleen fnum(cm, 3) -> a*cm+b "%.1f"; spleen mL fnum(x, 0); HU int(round(x)).

Job-dir inputs (all written by the vision / classification / cue stages on CT-rate):
  out/case.json              findings[].key / prob (production Platt prob). live.series (DICOM header) = meta fallback.
  work/report_inputs.json    {
     "probs":   {disease: raw prob}            optional; overrides case.json (case.json may hold rounded values)
     "meta":    {phase, manufacturer, manufacturermodelname, Age, Gender}  optional; Merlin metadata.csv keys
     "measure": {"abd_eq_rmax": mm, "sp_cc_main_cm": cm, "sp_ml": mL}   raw image measurements (aaa_extra / sp_geom)
     "hu":      {"liver_hu", "spleen_hu", "wall_max_hu", "wall_n300"}    (bd_hu; nu_hufeat max / sum over 4 crops)
     "unit_scores":  {"kid": [right, left], "vert": [T8..L5 x10]}       A+ kidney / vertebra stack probabilities
     "grade_scores": {"hs_grade", "asc_amount", "ath_grade"}             A+ grade stack probabilities
  }
  (work/cue_scores.json with unit_scores / grade_scores is read when report_inputs.json has none: that is the file the
  per-unit cue scorer writes; see MANIFEST of /media/daikso/Tony/owl_live/models.)
Missing values follow the training format: no meta -> "CT abdomen/pelvis." and no Patient line; missing measurement ->
"unknown"; missing unit scores -> "right kidney hydronephrosis unknown ... vertebral fracture unknown". Each such case is
listed in the output "warnings".

Model-side files (loaded from disk, $OWL_LIVE_MODELS = /media/daikso/Tony/owl_live/models by default):
  report_prompt/measure_calibration.json   (= report_gen/method1/measure_calibration.json, md5 fb338b85...)
  report_prompt/aplus_thresholds.json      grade_cue_thr (= unit_cue_pil.json, method-1 cue thresholds)

Output: <job>/work/report_prompt.jsonl (one row: case_id, split "live", prompt, unit_scores, grade_scores, cue_scores;
the row format of data_unit_pil/val.jsonl without target, read unchanged by m4src/infer.py) and
<job>/work/report_prompt_meta.json (warnings, timing, input md5s).

usage: python build_one_prompt.py <job_dir> [--models DIR] [--out FILE] [--print]
       python build_one_prompt.py --validate 3   (Merlin val: rebuild from stored features == data_unit_pil prompt)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "m4src"))
from build_jsonl import fnum, make_prompt  # noqa: E402
from m4_common import (CUE_PREFIX, DISEASES, GRADE_KEYS, GRADE_PREFIX, UNIT_LEVELS, UNIT_PREFIX,  # noqa: E402
                       grade_line_from_scores, render_unit_line, replace_grade_line, replace_unit_line)

MODELS = Path(os.environ.get("OWL_LIVE_MODELS", "/media/daikso/Tony/owl_live/models"))
MEAS_KEYS = ("abd_eq_rmax", "sp_cc_main_cm", "sp_ml")
HU_KEYS = ("liver_hu", "spleen_hu", "wall_max_hu", "wall_n300")
GRADE_SCORE_KEYS = [k for k, _, _ in GRADE_KEYS]
# live DICOM phase (owl_live.preprocess) -> Merlin metadata phase; unspecified contrast / unknown -> key left out
# (make_prompt then writes "unknown phase"), never guessed.
PHASE_MAP = {"portal_venous": "portal_venous", "arterial": "arterial_late", "non_contrast": "native"}


def _num(x):
    """None / "" / NaN / non-number -> None, else float."""
    if x is None or (isinstance(x, str) and not x.strip()):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _v2(x):
    """build_unit_data.py `v`: round(float(x), 2), missing -> None."""
    v = _num(x)
    return None if v is None else round(v, 2)


def dicom_age(s):
    """'066Y' / '18M' / '3W' / '12D' / '66' -> years (float) or None."""
    m = re.fullmatch(r"\s*0*(\d+(?:\.\d+)?)\s*([YMWD]?)\s*", str(s or ""))
    if not m:
        return None
    n, u = float(m.group(1)), m.group(2) or "Y"
    return n / {"Y": 1, "M": 12, "W": 52.1775, "D": 365.25}[u]


def meta_from_series(series):
    """case.json live.series (DICOM header of the chosen series) -> Merlin metadata-style dict (only known keys)."""
    if not series:
        return None
    m = {}
    ph = PHASE_MAP.get(series.get("phase") or "")
    if ph:
        m["phase"] = ph
    if (series.get("manufacturer") or "").strip():
        m["manufacturer"] = series["manufacturer"].strip()
    if (series.get("model") or "").strip():
        m["manufacturermodelname"] = series["model"].strip()
    age = dicom_age(series.get("patient_age"))
    if age is not None:
        m["Age"] = age
    sx = (series.get("patient_sex") or "").strip().upper()
    if sx in ("M", "F"):
        m["Gender"] = {"M": "Male", "F": "Female"}[sx]
    return m or None


# md5 of the canonical copies in CT-rate /media/daikso/Tony/owl_live/models/report_prompt (a mirror, e.g. on the Mac
# backend, must be byte-identical; measure_calibration.json = report_gen/method1/measure_calibration.json)
EXPECTED_MD5 = {"measure_calibration.json": "fb338b85fc4e31afb8ed7801c5f62832",
                "aplus_thresholds.json": "761abc3ef2698f8aac28fad5147a47eb"}


def load_models(models=MODELS):
    d = Path(models) / "report_prompt"
    md5 = {n: hashlib.md5((d / n).read_bytes()).hexdigest() for n in EXPECTED_MD5}
    bad = {n: v for n, v in md5.items() if v != EXPECTED_MD5[n]}
    if bad:
        raise SystemExit(f"{d}: model files differ from the validated copies: {bad}")
    calib = json.loads((d / "measure_calibration.json").read_text())
    thr = json.loads((d / "aplus_thresholds.json").read_text())["grade_cue_thr"]
    return calib, thr, md5


def render(meta, probs, measure, hu, unit_scores, grade_scores, calib, grade_cue_thr):
    """the A+ prompt, built exactly as build_jsonl.make_prompt -> build_unit_data (unit + grade line).
    probs: {disease: raw prob or None}; unit_scores {"kid": [2], "vert": [10]} or None; grade_scores {key: v} or None."""
    p4 = {d: fnum(probs.get(d), 4) for d in DISEASES} if probs else None
    prompt = make_prompt(meta or None, p4, measure or {}, calib, hu=hu or {}, demographics=True)
    us = unit_scores or {}
    kid = [_v2(x) for x in (us.get("kid") or [None, None])]
    vert = [_v2(x) for x in (us.get("vert") or [None] * len(UNIT_LEVELS))]
    assert len(kid) == 2 and len(vert) == len(UNIT_LEVELS), "unit_scores: kid [right, left], vert [T8..L5]"
    prompt = replace_unit_line(prompt, render_unit_line(kid, vert))
    assert sum(ln.startswith(UNIT_PREFIX) for ln in prompt.split("\n")) == 1
    gs = {k: _v2((grade_scores or {}).get(k)) for k in GRADE_SCORE_KEYS}
    gl = grade_line_from_scores(prompt, gs, grade_cue_thr, GRADE_KEYS)
    prompt = replace_grade_line(prompt, gl)
    assert sum(ln.startswith(GRADE_PREFIX) for ln in prompt.split("\n")) == (1 if gl else 0)
    return prompt, {"kid": kid, "vert": vert}, gs


def build_job(job_dir, models=MODELS, out=None):
    t0 = time.perf_counter()
    job = Path(job_dir)
    case = json.loads((job / "out" / "case.json").read_text(encoding="utf-8"))
    ri_p = job / "work" / "report_inputs.json"
    ri = json.loads(ri_p.read_text(encoding="utf-8")) if ri_p.is_file() else {}
    cs_p = job / "work" / "cue_scores.json"
    cs = json.loads(cs_p.read_text(encoding="utf-8")) if cs_p.is_file() else {}
    warn = []
    if not ri:
        warn.append("work/report_inputs.json missing: raw measurements / HU / cues unknown")
    probs = ri.get("probs")
    if probs is None:
        probs = {f["key"]: _num(f.get("prob")) for f in case.get("findings", []) if f.get("key") in DISEASES}
        warn.append("probs taken from case.json (may be rounded; report_inputs.json 'probs' preferred)")
    miss_p = [d for d in DISEASES if _num(probs.get(d)) is None]
    if miss_p:
        warn.append(f"no probability for {miss_p} (left out of the classifier line, as in training)")
    meta = ri.get("meta")
    if meta is None:
        meta = meta_from_series((case.get("live") or {}).get("series"))
        if meta is None:
            warn.append("no metadata (NIfTI upload?): 'CT abdomen/pelvis.' and no Patient line")
    if meta is not None:
        warn += [f"meta {k} unknown" for k in ("phase", "manufacturer", "Age", "Gender") if k not in meta]
    measure, hu = ri.get("measure") or {}, ri.get("hu") or {}
    warn += [f"measure {k} unknown" for k in MEAS_KEYS if _num(measure.get(k)) is None]
    warn += [f"hu {k} unknown" for k in HU_KEYS if _num(hu.get(k)) is None]
    us = ri.get("unit_scores") or cs.get("unit_scores")
    gsc = ri.get("grade_scores") or cs.get("grade_scores")
    if us is None:
        warn.append("unit_scores missing: unit line written as unknown")
    if gsc is None:
        warn.append("grade_scores missing: no grade line")
    calib, thr, md5 = load_models(models)
    prompt, us2, gs2 = render(meta, probs, measure, {k: _num(hu.get(k)) for k in HU_KEYS} if hu else None,
                              us, gsc, calib, thr)
    cid = str(case.get("case_id") or job.name)
    row = {"case_id": cid, "split": "live", "prompt": prompt, "unit_scores": us2, "grade_scores": gs2,
           "cue_scores": {d: fnum(probs.get(d), 4) for d in DISEASES}}
    outp = Path(out) if out else job / "work" / "report_prompt.jsonl"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    meta_out = {"case_id": cid, "warnings": warn, "elapsed_s": round(time.perf_counter() - t0, 4),
                "models_md5": md5, "m4src_md5": (HERE / "m4src" / "MD5SUMS").read_text().split("\n")[:-1],
                "inputs": {"report_inputs.json": ri_p.is_file(), "cue_scores.json": cs_p.is_file()}}
    (outp.parent / "report_prompt_meta.json").write_text(json.dumps(meta_out, indent=1, ensure_ascii=False))
    return row, meta_out


# ------------------------------------------------------------------ validation on Merlin val (stored features)
BK = "/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL"
VAL_SRC = {
    "scores": f"{BK}/report_gen/m4/inputs/scores_trval_prob.csv",
    # 11-11 data fix (improve/rebuild_cue.py): cells missing in scores_trval_prob.csv (unclear label) were added to the
    # classifier line from the completed file; cells already present were kept. Live: all 14 are always scored.
    "scores_complete": f"{BK}/report_gen/oof/out/scores_trval_prob_complete.csv",
    "measure": f"{BK}/report_gen/m4/inputs/measure_trval.csv",
    "meta": f"{BK}/../merlin_disease14/metadata.csv",
    "hu_ls": f"{BK}/mw_exp/outputs_final/analysis_biliary/hu_all_final.csv",
    "hu_wall": f"{BK}/mw_exp/outputs_final/region_units/atherosclerosis/hu_feats.csv",
    "pillar": f"{BK}/report_gen/m4/improve/probe_pillar/probe_scores_pillar.csv",
    "ref": f"{BK}/report_gen/m4/improve/data_unit_pil/val.jsonl",
}


def validate(n, ids=None, workdir=None):
    """for n Merlin VALIDATION cases: write a job dir from the stored per-case features (exactly the values the A6000
    build read), run build_job, compare with the original data_unit_pil/val.jsonl prompt character by character."""
    from build_jsonl import load_hu
    import tempfile
    ref = {}
    with open(VAL_SRC["ref"]) as f:
        for line in f:
            r = json.loads(line)
            assert r["split"] == "val"
            ref[r["case_id"]] = r["prompt"]
            if not ids and len(ref) >= n:
                break
            if ids and all(i in ref for i in ids):
                break
    ids = ids or list(ref)[:n]
    want = set(ids)
    sc = {r["study_id"]: r for r in csv.DictReader(open(VAL_SRC["scores"])) if r["study_id"] in want}
    scc = {r["study_id"]: r for r in csv.DictReader(open(VAL_SRC["scores_complete"])) if r["study_id"] in want}
    for cid in sc:                                               # rebuild_cue.py merge: old cell kept, missing added
        sc[cid] = {**sc[cid], **{d: scc[cid][d] for d in DISEASES if sc[cid][d] == "" and scc[cid][d] != ""}}
    me = {r["study_id"]: r for r in csv.DictReader(open(VAL_SRC["measure"])) if r["study_id"] in want}
    md = {r["study id"]: r for r in csv.DictReader(open(VAL_SRC["meta"])) if r["study id"] in want}
    hu = load_hu(VAL_SRC["hu_ls"], VAL_SRC["hu_wall"])
    pl = {r["case_id"]: r for r in csv.DictReader(open(VAL_SRC["pillar"])) if r["case_id"] in want}
    root = Path(workdir or tempfile.mkdtemp(prefix="aplus_val_"))
    res = []
    for cid in ids:
        assert sc[cid]["split"] == "val" and pl[cid]["split"] == "val", cid
        job = root / cid
        (job / "out").mkdir(parents=True, exist_ok=True)
        (job / "work").mkdir(exist_ok=True)
        # case.json as the classification stage writes it (prob = stored production calibrated prob)
        case = {"case_id": cid, "split": "live",
                "findings": [{"key": d, "prob": _num(sc[cid][d])} for d in DISEASES]}
        (job / "out" / "case.json").write_text(json.dumps(case))
        m = md.get(cid)                                             # a few Merlin cases have no metadata row
        ri = {"probs": {d: sc[cid][d] for d in DISEASES},           # stored 5-decimal strings, as the A6000 build read
              "meta": {k: m[k] for k in ("phase", "manufacturer", "manufacturermodelname", "Age", "Gender")}
              if m else None,
              "measure": {k: me[cid].get(k) for k in MEAS_KEYS} if cid in me else {},
              "hu": {k: (hu.get(cid) or {}).get(k) for k in HU_KEYS},
              "unit_scores": {"kid": [pl[cid]["kid_right"], pl[cid]["kid_left"]],
                              "vert": [pl[cid][lv] for lv in UNIT_LEVELS]},
              "grade_scores": {k: pl[cid][k] for k in GRADE_SCORE_KEYS}}
        (job / "work" / "report_inputs.json").write_text(json.dumps(ri))
        row, mo = build_job(job)
        same = row["prompt"] == ref[cid]
        res.append({"case_id": cid, "identical": same, "chars": len(ref[cid]), "build_s": mo["elapsed_s"],
                    "grade_line": GRADE_PREFIX in row["prompt"], "warnings": mo["warnings"]})
        if not same:
            a, b = row["prompt"], ref[cid]
            i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
            res[-1]["first_diff"] = {"at": i, "rebuilt": a[max(0, i - 40):i + 40], "original": b[max(0, i - 40):i + 40]}
    print(json.dumps({"workdir": str(root), "all_identical": all(r["identical"] for r in res), "cases": res}, indent=1))
    return all(r["identical"] for r in res)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("job_dir", nargs="?")
    ap.add_argument("--models", default=str(MODELS))
    ap.add_argument("--out", default="")
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--validate", type=int, default=0, help="validate on the first N Merlin val rows")
    ap.add_argument("--ids", default="", help="comma-separated val ids for --validate")
    ap.add_argument("--workdir", default="")
    a = ap.parse_args()
    if a.validate or a.ids:
        sys.exit(0 if validate(a.validate, [x for x in a.ids.split(",") if x] or None, a.workdir or None) else 1)
    if not a.job_dir:
        ap.error("job_dir required")
    row, mo = build_job(a.job_dir, a.models, a.out or None)
    if a.print:
        print(row["prompt"])
    print(json.dumps(mo, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Backend RemoteStage entry points (OWL_Workflow/server runner_config.json, host vision_ctrate). Each call works on
JOB_DIR = /media/daikso/Tony/owl_live/jobs/<job_id> with
  JOB/in/   pushed by the backend: the raw upload (input/: <name>.nii(.gz) | raw/ DICOM files | dicom/ extracted zip | *.zip)
            + ct.nii.gz (backend preprocess: nibabel resample_to_output 3 mm RAS = the grid the viewer shows)
  JOB/out/  pulled back into the backend job's out/ (site contract files only).
Everything else stays in JOB/work/. Volumes written to out/ are put on the backend's in/ct.nii.gz grid (nearest for labels,
linear for attention) so they overlay the viewer's ct.nii.gz exactly; we never overwrite ct.nii.gz / grid.json.

stages:
  segmentation  ingest (raw upload -> work/raw.nii.gz + meta.json) + base (TS --fast Dataset297 + OWL units + emb,
                cg10k_run functions) -> out/units_label.nii.gz + out/labels.json (+ out/segmentation.json timing/meta)
usage: python stage_cli.py segmentation JOB_DIR [--dataset cases]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_live import PY, Job, write_json  # noqa: E402

SKIP = {"ct.nii.gz", "grid.json"}
PILLAR_PY = "/media/daikso/Tony/envs/pillar/bin/python"


def find_upload(job: Job) -> Path:
    items = [p for p in job.inp.iterdir() if not p.name.startswith(".") and p.name not in SKIP]
    nii = [p for p in items if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz"))]
    if nii:
        return nii[0]
    for d in ("dicom", "raw"):
        if (job.inp / d).is_dir():
            return job.inp / d
    zips = [p for p in items if p.suffix.lower() == ".zip"]
    if zips:
        return zips[0]
    dirs = [p for p in items if p.is_dir()]
    if dirs:
        return dirs[0]
    raise SystemExit(f"ERROR: no upload found in {job.inp}")


def run_py(job: Job, step: str, args: list[str]):
    (job.work / "logs").mkdir(parents=True, exist_ok=True)
    t = time.time()
    with open(job.work / "logs" / f"{step}.log", "a") as lg:
        r = subprocess.run([str(PY), "-W", "ignore", *args], stdout=lg, stderr=subprocess.STDOUT, cwd=str(HERE))
    if r.returncode != 0:
        tail = (job.work / "logs" / f"{step}.log").read_text()[-2000:]
        sys.stderr.write(tail)
        raise SystemExit(f"stage step {step} failed (rc {r.returncode})")
    return time.time() - t


def resample_to_ref(arr_xyz, aff, ref_img, order, dtype):
    import nibabel as nib
    import numpy as np
    from nibabel.processing import resample_from_to
    src = nib.Nifti1Image(arr_xyz.astype(np.float32), aff)
    if arr_xyz.shape == ref_img.shape and np.allclose(aff, ref_img.affine, atol=1e-3):
        out = arr_xyz
    else:
        out = np.asarray(resample_from_to(src, (ref_img.shape, ref_img.affine), order=order, mode="constant", cval=0).dataobj)
    out = np.rint(out).astype(dtype) if np.issubdtype(np.dtype(dtype), np.integer) else out.astype(dtype)
    img = nib.Nifti1Image(out, ref_img.affine)
    img.set_qform(ref_img.affine, code=1)
    img.set_sform(ref_img.affine, code=1)
    img.header.set_data_dtype(dtype)
    return img


def export_units(job: Job):
    """units_label (id = E3 unit index + 1; 12 main units, the 17 bone units overwrite lumbar_spine) + labels.json,
    identical to cam_live/cam_merlin, built from work/base prep + masks, then put on the backend grid (nearest)."""
    import nibabel as nib
    import numpy as np
    import yaml
    import cam_live as C
    cid = job.cid
    prep = np.load(job.base / "prep" / f"{cid}.npz")
    hu, aff, umain = prep["hu"], prep["affine"], prep["units"]
    main_names = list(yaml.safe_load(open(C.CGI / "organ_map.yaml")).keys())
    assert list(prep["unit_names"]) == main_names
    bvol, bnames = C.bone_units_volume(job.base, cid, hu, aff)
    names = main_names + bnames
    lab = umain.astype(np.uint8).copy()
    lab[bvol > 0] = bvol[bvol > 0] + len(main_names)
    ref_p = job.inp / "ct.nii.gz"
    if ref_p.exists():
        ref = nib.load(str(ref_p))
        grid = "backend ct.nii.gz (resample_to_output 3 mm), nearest"
    else:                                    # no backend grid pushed: ship the TS prep grid + its CT
        ref = nib.Nifti1Image(np.zeros(hu.shape[::-1], np.int16), aff)
        C.save_nii(hu.astype(np.int16), aff, job.out / "ct.nii.gz", np.int16, "OWL prep 3mm RAS HU")
        grid = "TS prep grid (3 mm canonical RAS)"
    img = resample_to_ref(lab.transpose(2, 1, 0), aff, ref, 0, np.uint8)
    img.header["descrip"] = b"OWL units (id=unit idx+1), TS297 fast"
    nib.save(img, str(job.out / "units_label.nii.gz"))
    labels = [dict(id=k + 1, key=n, name_zh=C.UNIT_ZH[n], color=list(C.COLORS[k]),
                   **({"note": "整體腰椎單元；體素在 units_label 中由 L1–L5（id 18–22）覆蓋"} if n == "lumbar_spine" else {}))
              for k, n in enumerate(names)]
    json.dump(labels, open(job.out / "labels.json", "w"), ensure_ascii=False, indent=1)
    present = sorted(int(v) for v in np.unique(np.asarray(img.dataobj)) if v)
    return dict(grid=grid, n_units=len(present), units_present=[names[v - 1] for v in present])


def segmentation(job: Job, dataset: str):
    t0 = time.time()
    T = {}
    up = find_upload(job)
    T["ingest"] = run_py(job, "ingest", ["ingest.py", str(job.dir), "--input", str(up)] + (["--dataset", dataset] if dataset else []))
    T["base_ts297_emb"] = run_py(job, "base", ["base.py", str(job.dir)])
    t = time.time()
    info = export_units(job)
    T["export_units"] = time.time() - t
    T = {k: round(v, 2) for k, v in T.items()}
    bi = json.loads((job.base / "base_info.json").read_text())
    rec = dict(stage="segmentation", cid=job.cid, mock=False, model="TotalSegmentator --fast (Dataset297, 3 mm) + OWL units",
               host="CT-rate RTX 3080", timing=T, base_timing=bi.get("timing"), total=round(time.time() - t0, 2),
               source=job.meta.get("source"), source_detect=job.meta.get("source_detect"), **info)
    write_json(job.out / "segmentation.json", rec)
    job.timing("stage:segmentation", time.time() - t0)
    print(json.dumps({k: rec[k] for k in ("cid", "n_units", "timing", "total")}, ensure_ascii=False), flush=True)


def features(job: Job, dataset: str):
    """model inputs for every disease whose production model is on disk (models/<d>/manifest.json) + the fracture
    driver when deployed (frac_one.py). Writes out/features.json (summary only)."""
    import live_features
    from common_live import DISEASES, MODELS
    t0 = time.time()
    done, T = [], {}
    live_features.units_row(job)
    for d in DISEASES:
        if d != "fracture" and (MODELS / d / "manifest.json").exists():
            t = time.time()
            try:
                live_features.features_for(job, d)
                done.append(d)
            except Exception as e:  # noqa: BLE001
                T[d + "_error"] = str(e)[:300]
            T[d] = round(time.time() - t, 2)
    if (HERE / "frac_one.py").exists():
        try:
            T["fracture"] = round(run_py(job, "frac_one", ["frac_one.py", str(job.dir)]), 2)
            done.append("fracture")
        except SystemExit as e:              # fracture failure must not block the other findings (-> prob null + reason)
            T["fracture_error"] = str(e)[:300]
    try:
        T["measure"] = round(run_py(job, "measure", ["measure.py", str(job.dir)]), 2)
    except SystemExit as e:
        T["measure_error"] = str(e)[:300]
    try:                                       # Pillar-0 (own env) for the A+ report grade cues
        t = time.time()
        r = subprocess.run([PILLAR_PY, "-W", "ignore", "pillar_one.py", str(job.dir)], cwd=str(HERE),
                           stdout=open(job.work / "logs" / "pillar.log", "a"), stderr=subprocess.STDOUT)
        T["pillar"] = round(time.time() - t, 2) if r.returncode == 0 else f"error rc={r.returncode}"
    except Exception as e:  # noqa: BLE001
        T["pillar_error"] = str(e)[:200]
    rec = dict(stage="features", diseases=done, timing=T, total=round(time.time() - t0, 2))
    write_json(job.out / "features.json", rec)
    job.timing("stage:features", time.time() - t0)
    print(json.dumps(rec, ensure_ascii=False), flush=True)


def write_report_inputs(job: Job, res: dict):
    """work/report_inputs.json for report/build_one_prompt.py (probs + meta now; measure/hu/cues when available).
    Copied to out/ as well so the backend can move it into its work/ (vision_io.merge_classification)."""
    meta = job.meta
    ri = {"probs": {d: r["prob"] for d, r in res.items() if r.get("prob") is not None}}
    m = {}
    if meta.get("phase") and meta["phase"] != "unknown":
        m["phase"] = meta["phase"]
    if meta.get("manufacturer"):
        m["manufacturer"] = meta["manufacturer"]
    if meta.get("model"):
        m["manufacturermodelname"] = meta["model"]
    if meta.get("age"):
        m["Age"] = meta["age"]
    if meta.get("sex"):
        m["Gender"] = meta["sex"]
    if m:
        ri["meta"] = m
    p = job.work / "measure_report.json"
    if p.exists():
        ri.update({k: v for k, v in json.loads(p.read_text()).items() if k in ("measure", "hu") and v})
    hf = job.work / "crops/ath/ath_hufeat.csv"               # aortoiliac wall HU = build_jsonl.load_hu rule
    if hf.exists():
        import csv as _csv
        rows = [r for r in _csv.DictReader(open(hf)) if r["study_id"] == job.cid]
        if rows:
            segs = ["infrarenal", "bifurcation", "cia_right", "cia_left"]
            def f1(x):
                try:
                    return round(float(x), 1)
                except (TypeError, ValueError):
                    return None
            mx = [v for v in (f1(rows[0].get(f"nh_{s}_max")) for s in segs) if v is not None]
            nn = [v for v in (f1(rows[0].get(f"nh_{s}_n300")) for s in segs) if v is not None]
            ri.setdefault("hu", {})
            if mx:
                ri["hu"]["wall_max_hu"] = max(mx)
            if nn:
                ri["hu"]["wall_n300"] = sum(nn)
    p = job.work / "cue_scores.json"
    if p.exists():
        ri.update({k: v for k, v in json.loads(p.read_text()).items() if k in ("unit_scores", "grade_scores") and v})
    write_json(job.work / "report_inputs.json", ri)
    write_json(job.out / "report_inputs.json", ri)


def classification(job: Job, dataset: str):
    import assemble_case
    import models_api
    from source_calib import detect_source
    t0 = time.time()
    src = job.meta.get("source_detect") or detect_source(job.meta)
    res = models_api.score_all(job, src["source"])
    try:
        import cues
        cues.run(job)
    except Exception as e:  # noqa: BLE001  (report cues are optional prompt inputs)
        job.timing("cues_error", 0, err=str(e)[:200])
    write_report_inputs(job, res)
    assemble_case.run(job)
    n = {s: sum(1 for r in res.values() if r.get("status") == s) for s in ("positive", "suspicious", "negative")}
    n["pending"] = sum(1 for r in res.values() if r.get("prob") is None)
    rec = dict(stage="classification", counts=n, source=src, total=round(time.time() - t0, 2),
               scored=[d for d, r in res.items() if r.get("prob") is not None])
    write_json(job.out / "classification.json", rec)
    job.timing("stage:classification", time.time() - t0)
    print(json.dumps(rec, ensure_ascii=False), flush=True)


def attention(job: Job, dataset: str):
    """E3_late CAM on the prep grid (cam_live.py --no-export) -> att_<key> resampled (linear) onto the backend grid,
    attention_meta.json, then case.json attention fields (assemble_case)."""
    import nibabel as nib
    import numpy as np
    import assemble_case
    t0 = time.time()
    T = {"cam": round(run_py(job, "cam", ["cam_live.py", str(job.dir), "--no-export"]), 2)}
    t = time.time()
    d = job.work / "cam" / job.cid
    ref_p = job.inp / "ct.nii.gz"
    ref = nib.load(str(ref_p)) if ref_p.exists() else None
    am = json.loads((d / "attention_meta.json").read_text())
    inv = np.linalg.inv(ref.affine) if ref is not None else None
    def one(f):
        src = d / f"att_{f}.nii.gz"
        if ref is None:
            import shutil
            shutil.copyfile(src, job.out / src.name)
            return
        im = nib.load(str(src))
        out = resample_to_ref(np.asarray(im.dataobj, np.float32), im.affine, ref, 1, np.float32)
        out.header["descrip"] = b"OWL E3_late CAM (auxiliary model)"
        nib.save(out, str(job.out / src.name))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, list(am)))
    for f, m in am.items():
        if ref is not None:
            if m.get("hotspot_ras"):
                ijk = inv @ np.r_[np.array(m["hotspot_ras"], float), 1]
                m["hotspot_ijk_case_grid"] = [int(round(v)) for v in ijk[:3]]
    if ref is None:
        for n in ("ct.nii.gz", "units_label.nii.gz", "labels.json"):
            import shutil
            shutil.copyfile(d / n, job.out / n)
    (job.out / "attention_meta.json").write_text(json.dumps(am, ensure_ascii=False, indent=1))
    T["resample"] = round(time.time() - t, 2)
    if (job.out / "case.json").exists():
        assemble_case.run(job)                 # refresh case.json attention fields (+ absent-organ nulls)
    rec = dict(stage="attention", n_maps=sum(1 for m in am.values() if m.get("hotspot_ras")), timing=T,
               total=round(time.time() - t0, 2), source_model="E3_late (auxiliary)", note_zh="注意力圖來自輔助模型")
    write_json(job.out / "attention.json", rec)
    job.timing("stage:attention", time.time() - t0)
    print(json.dumps(rec, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["segmentation", "features", "classification", "attention"])
    ap.add_argument("job_dir")
    ap.add_argument("--dataset", default="")
    a = ap.parse_args()
    job = Job(a.job_dir)
    {"segmentation": segmentation, "features": features, "classification": classification,
     "attention": attention}[a.stage](job, a.dataset)


if __name__ == "__main__":
    main()

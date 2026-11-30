"""MOCK stages: outputs are copied from a pre-computed demo case (cases/<id>/), resampled onto the
job's own 3 mm grid so the viewer can overlay them. Every output is flagged mock:true.
Replace any of these with a real LocalStage/RemoteStage in runner_config.json; the contract they must
honour is exactly what they write here (see README section in runner_config.json "_contract").
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # OWL_Workflow/
SPEED = float(os.environ.get("OWL_MOCK_SPEED", "1"))  # 0 = no sleeps (tests), 1 = realistic


def _src(ctx: dict, source_case: str | None, source_by_dataset: dict | None) -> Path:
    rel = (source_by_dataset or {}).get(ctx.get("dataset")) or source_case or "cases/AC421364e"
    p = (ROOT / rel).resolve()
    if not (p / "case.json").is_file():
        raise FileNotFoundError(f"mock source case missing: {p}")
    ctx["mock_source"] = rel
    return p


def _sleep_until(t0: float, seconds: float, ctx: dict | None = None) -> None:
    """Sleep until t0 + seconds*SPEED; raises pipeline.JobCancelled if the job is stopped meanwhile."""
    from .pipeline import wait_or_cancel
    rest = seconds * SPEED - (time.time() - t0)
    wait_or_cancel(rest, (ctx or {}).get("_cancelled"), 0.2)


def _mock_steps(ctx: dict, t0: float, seconds: float, steps) -> None:
    """Emit the same sub-step markers as the real stage_cli (ctx["_substep"]), spread over the stage's mock duration."""
    sub = ctx.get("_substep") or (lambda *a, **k: None)
    tot = float(sum(w for _, w in steps)) or 1.0
    acc = 0.0
    for k, (name, w) in enumerate(steps, 1):
        _sleep_until(t0, seconds * acc / tot, ctx)
        sub(k, len(steps), name)
        acc += w
    _sleep_until(t0, seconds, ctx)


def _read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def _resample_onto(src: Path, ref: Path, dst: Path, order: int, cval: float, dtype) -> None:
    """Resample src volume onto the ref grid (world coordinates). Copy as-is if grids already match."""
    import nibabel as nib
    from nibabel.processing import resample_from_to

    s, r = nib.load(str(src)), nib.load(str(ref))
    if s.shape == r.shape and np.allclose(s.affine, r.affine, atol=1e-3):
        shutil.copyfile(src, dst)
        return
    data = np.asarray(s.dataobj, dtype=np.float32)
    out = resample_from_to(nib.Nifti1Image(data, s.affine), (r.shape, r.affine), order=order, mode="constant", cval=cval)
    arr = np.asarray(out.dataobj)
    arr = np.rint(arr).astype(dtype) if np.issubdtype(np.dtype(dtype), np.integer) else arr.astype(dtype)
    img = nib.Nifti1Image(arr, r.affine)
    img.set_qform(r.affine, code=1)
    img.set_sform(r.affine, code=1)
    nib.save(img, str(dst))


def segmentation(job_dir: Path, ctx: dict, seconds: float = 4.0, source_case=None, source_by_dataset=None) -> None:
    t0 = time.time()
    src, out = _src(ctx, source_case, source_by_dataset), job_dir / "out"
    (ctx.get("_progress") or (lambda s: None))(f"（MOCK）沿用示範病例 {src.name} 的器官分割…")
    _resample_onto(src / "units_label.nii.gz", out / "ct.nii.gz", out / "units_label.nii.gz", 0, 0, np.uint8)
    shutil.copyfile(src / "labels.json", out / "labels.json")
    import nibabel as nib
    lab = np.asarray(nib.load(str(out / "units_label.nii.gz")).dataobj)
    ctx["n_units"] = int(len(np.unique(lab[lab > 0])))
    ctx["detail"] = f"{ctx['n_units']} 個器官／結構單元（MOCK：{src.name}）"
    _mock_steps(ctx, t0, seconds, [("ingest", 1), ("base", 8), ("export_units", 1)])


def features(job_dir: Path, ctx: dict, seconds: float = 3.0, source_case=None, source_by_dataset=None) -> None:
    t0 = time.time()
    src = _src(ctx, source_case, source_by_dataset)
    write_json(job_dir / "work" / "features.json", {"mock": True, "source": src.name, "note": "real stage writes OWL unit features here"})
    ctx["detail"] = f"{ctx.get('n_units', 0)} 個器官單元 × 器官專屬視窗（MOCK）"
    _mock_steps(ctx, t0, seconds, [("units", 2), ("feat:hepatic_steatosis", 1), ("feat:splenomegaly", 1),
                                   ("feat:gallstones", 2), ("fracture", 3), ("measure", 1), ("pillar", 2)])


FINDING_KEYS_CLS = ("key", "name_zh", "prob", "t_neg", "t_pos", "t_f1", "status", "spec95_flag")
GT_KEYS = ("gt_positive",)


def classification(job_dir: Path, ctx: dict, seconds: float = 2.0, source_case=None, source_by_dataset=None) -> None:
    t0 = time.time()
    src = _src(ctx, source_case, source_by_dataset)
    sc = _read_json(src / "case.json")
    findings = [{k: f[k] for k in FINDING_KEYS_CLS if k in f} for f in sc.get("findings") or []]
    demo = ctx.get("demographics") or {}
    case = {
        "case_id": ctx["job_id"],
        "split": "live",
        "mock": True,
        "mock_source": src.name,
        "age": (demo.get("patient_age") or "").lstrip("0").rstrip("Y") or None,
        "sex": demo.get("patient_sex") or None,
        "study_desc": ctx.get("study_desc"),
        "findings": findings,
        "measurements": sc.get("measurements") or {},
        "status_rule": sc.get("status_rule"),
        "pred_positive_keys": [f["key"] for f in findings if f.get("status") == "positive"],
        "report": {},
    }
    write_json(job_dir / "out" / "case.json", case)
    n = {s: sum(1 for f in findings if f.get("status") == s) for s in ("positive", "suspicious", "negative")}
    ctx["counts"] = n
    ctx["detail"] = f"陽性 {n['positive']}・可疑 {n['suspicious']}・陰性 {n['negative']}（MOCK）"
    _mock_steps(ctx, t0, seconds, [("score", 5), ("cues", 2), ("report_inputs", 1), ("assemble", 1)])


def attention(job_dir: Path, ctx: dict, seconds: float = 2.5, source_case=None, source_by_dataset=None) -> None:
    t0 = time.time()
    src, out = _src(ctx, source_case, source_by_dataset), job_dir / "out"
    sc = _read_json(src / "case.json")
    by_key = {f["key"]: f for f in sc.get("findings") or [] if f.get("key")}
    case = _read_json(out / "case.json")
    n = 0
    for f in case["findings"]:
        att = (by_key.get(f["key"]) or {}).get("attention")
        if not isinstance(att, dict):
            continue
        att = dict(att)
        if att.get("file") and (src / att["file"]).is_file():
            _resample_onto(src / att["file"], out / "ct.nii.gz", out / att["file"], 1, 0.0, np.float32)
            n += 1
        else:
            att.pop("file", None)
        f["attention"] = att
    if (src / "attention_meta.json").is_file():
        meta = _read_json(src / "attention_meta.json")
        meta["_mock"] = f"copied from demo case {src.name}"
        write_json(out / "attention_meta.json", meta)
    write_json(out / "case.json", case)
    ctx["detail"] = f"{n} 項注意力圖（MOCK）"
    _mock_steps(ctx, t0, seconds, [("cam", 6), ("resample", 2), ("assemble", 1)])


REPORT_FIELDS = ("sentence", "sentence_zh", "sentences_all")


def report(job_dir: Path, ctx: dict, pending_s: float = 6.0, running_s: float = 6.0, source_case=None,
           source_by_dataset=None, simulate_offline: bool = False) -> None:
    """Mock of the async Slurm report job: PENDING (queue wait) -> RUNNING -> COMPLETED, then merge sentences."""
    progress = ctx.get("_progress") or (lambda s: None)
    set_state = ctx.get("_state") or (lambda d: None)
    if simulate_offline:
        from .pipeline import StageError
        progress("連線 sparks → nano5b…（MOCK）")
        time.sleep(min(1.5, 1.5 * SPEED))
        raise StageError("報告伺服器未連線", "simulate_offline=true (mock)")
    sid = (ctx.get("_resume") or {}).get("slurm_job_id") or f"mock-{int(time.time()) % 100000}"
    for state, secs, zh in (("PENDING", pending_s, "排隊中"), ("RUNNING", running_s, "執行中")):
        set_state({"scheduler": "slurm (MOCK)", "slurm_job_id": sid, "state": state, "host": "nano5b (MOCK)"})
        progress(f"{zh}（Slurm {sid}，MOCK）")
        _sleep_until(time.time(), secs, ctx)
    src, out = _src(ctx, source_case, source_by_dataset), job_dir / "out"
    sc = _read_json(src / "case.json")
    by_key = {f["key"]: f for f in sc.get("findings") or [] if f.get("key")}
    case = _read_json(out / "case.json")
    for f in case["findings"]:
        for k in REPORT_FIELDS:
            if k in (by_key.get(f["key"]) or {}):
                f[k] = by_key[f["key"]][k]
    rep = {k: v for k, v in (sc.get("report") or {}).items() if not k.startswith("gt_")}   # never ship GT
    rep["mock"] = True
    case["report"] = rep
    write_json(out / "case.json", case)
    set_state({"scheduler": "slurm (MOCK)", "slurm_job_id": sid, "state": "COMPLETED", "host": "nano5b (MOCK)"})
    ctx["detail"] = "報告草稿完成（MOCK）"

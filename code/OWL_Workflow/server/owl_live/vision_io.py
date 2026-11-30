"""Local merge hooks for the REAL vision RemoteStages (CT-rate 3080 or Spark GB10, see hostpool.py; code in VLM/.../use_merlin_dataset/live_inference/).
merge_segmentation: read out/segmentation.json (pulled from CT-rate) -> ctx detail / n_units / timing for the UI."""
from __future__ import annotations

import json
from pathlib import Path


def merge_segmentation(job_dir: Path, ctx: dict, **_):
    p = Path(job_dir) / "out" / "segmentation.json"
    if not p.exists():
        return
    s = json.loads(p.read_text(encoding="utf-8"))
    ctx["n_units"] = s.get("n_units")
    ctx["segmentation"] = {k: s.get(k) for k in ("cid", "model", "host", "timing", "base_timing", "total", "grid", "source_detect")}
    t = s.get("timing") or {}
    gpu = ctx.get("vision_gpu_zh") or ctx.get("vision_host_zh") or "CT-rate 3080"
    ctx["detail"] = (f"{s.get('n_units')} 個器官／結構單元（TotalSegmentator fast，{gpu}；"
                     f"分割+特徵 {t.get('base_ts297_emb', 0):.0f} s）")


def _read(job_dir: Path, name: str):
    p = Path(job_dir) / "out" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def merge_features(job_dir: Path, ctx: dict, **_):
    s = _read(job_dir, "features.json") or {}
    ctx["features"] = s
    ctx["detail"] = f"{ctx.get('n_units') or 0} 個器官單元 × 5 視窗（OWL）；已備模型輸入 {len(s.get('diseases') or [])} 項疾病"


def _patch_case(job_dir: Path, ctx: dict):
    """move out/report_inputs.json -> work/ (report stage input, not a site file); add the upload's demographics to
    case.json (every pull of the remote out/ brings both back, so classification AND attention merges call this)."""
    import os
    jd = Path(job_dir)
    ri = jd / "out" / "report_inputs.json"
    if ri.exists():
        (jd / "work").mkdir(exist_ok=True)
        os.replace(ri, jd / "work" / "report_inputs.json")
    cp = jd / "out" / "case.json"
    if cp.exists():
        case = json.loads(cp.read_text(encoding="utf-8"))
        demo = ctx.get("demographics") or {}
        case.setdefault("age", (demo.get("patient_age") or "").lstrip("0").rstrip("Y") or None)
        case.setdefault("sex", demo.get("patient_sex") or None)
        case.setdefault("study_desc", ctx.get("study_desc"))
        case["case_id"] = ctx.get("job_id") or case.get("case_id")
        case.setdefault("mock", False)
        case["mock"] = False
        tmp = cp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(case, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, cp)


def merge_classification(job_dir: Path, ctx: dict, **_):
    _patch_case(job_dir, ctx)
    s = _read(job_dir, "classification.json") or {}
    n = s.get("counts") or {}
    # counts = scored findings only; "not_covered" (required organs outside the scan, prob null) and "pending" are
    # reported separately and never counted as positive / suspicious / negative
    ctx["counts"] = {k: n.get(k, 0) for k in ("positive", "suspicious", "negative")}
    ctx["not_covered"] = s.get("not_covered") or {}
    ctx["detail"] = (f"陽性 {n.get('positive', 0)}・可疑 {n.get('suspicious', 0)}・陰性 {n.get('negative', 0)}"
                     + (f"・模型待上線 {n['pending']}" if n.get("pending") else "")
                     + (f"・未涵蓋（掃描範圍外）{n['not_covered']}" if n.get("not_covered") else ""))


def merge_attention(job_dir: Path, ctx: dict, **_):
    _patch_case(job_dir, ctx)
    s = _read(job_dir, "attention.json") or {}
    ctx["detail"] = f"{s.get('n_maps', 0)} 項注意力圖（輔助模型 E3_late）"

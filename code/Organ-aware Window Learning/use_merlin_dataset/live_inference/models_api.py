"""Production-model loader for live scoring: disease -> raw score (calibration scale, calib.SCORE_KIND) or a pending reason.

Order per disease:
  1. fracture: frac_one.py output JOB/work/scores/fracture_raw.json (a6x10w2_tv7 saved models; `selected`).
  2. a refit model dir MODELS/<disease>/ that ships a single-case scorer, discovered in this order:
       MODELS/<disease>/live_score.py        def score(job_dir: str, features: dict) -> {"raw_score": float, ...}
       MODELS/MANIFEST.md / MODELS/<disease>/manifest.json key "live_score": "module_file.py:function"
     features = JOB/work/features/<disease>.json (disease_feats.py; {} if not produced yet).
  3. otherwise -> None with reason "model_pending" (never a substitute number).
A scorer that raises -> None with reason "score_error: ..." (logged), never a fake value.
"""
from __future__ import annotations

import importlib.util
import json
import traceback
from pathlib import Path

from common_live import DISEASES, MODELS, Job


def _load_fn(path: Path, fn: str):
    spec = importlib.util.spec_from_file_location(f"live_score_{path.parent.name}", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, fn)


def find_scorer(disease: str):
    d = MODELS / disease
    if (d / "live_score.py").exists():
        return _load_fn(d / "live_score.py", "score"), str(d / "live_score.py")
    for mf in (d / "manifest.json",):
        if mf.exists():
            m = json.loads(mf.read_text())
            ent = m.get("live_score")
            if ent:
                f, _, fn = ent.partition(":")
                return _load_fn(d / f, fn or "score"), str(d / f)
    return None, None


def _batch1(F: dict) -> dict:
    """single-study features -> live_loader batch format (leading batch dim; feat -> 1-row DataFrame; nested dicts)."""
    import numpy as np
    import pandas as pd
    out = {}
    for k, v in F.items():
        if k == "feat":
            out[k] = pd.DataFrame([v])
        elif k == "crop":
            out[k] = {c: {kk: np.asarray(vv)[None] for kk, vv in d.items()} for c, d in v.items()}
        elif isinstance(v, dict):
            out[k] = {kk: (vv if kk == "units" else np.asarray(vv)[None]) for kk, vv in v.items()}
        else:
            out[k] = np.asarray(v)[None]
    return out


_LL = None


def _live_loader():
    """the refit agent's models/live_loader.py (score(disease, features) -> {prob, raw, heads})."""
    global _LL
    if _LL is None:
        spec = importlib.util.spec_from_file_location("live_loader", str(MODELS / "live_loader.py"))
        _LL = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_LL)
    return _LL


def raw_score(job: Job, disease: str) -> dict:
    if disease == "fracture":
        p = job.work / "scores" / "fracture_raw.json"
        if p.exists():
            r = json.loads(p.read_text())
            if r.get("raw_score") is not None:
                return dict(raw_score=float(r["raw_score"]), model="fracture_a6x10w2_tv7 (saved, S3n·max)",
                            detail={k: r.get(k) for k in ("site_logits", "imputed")})
            return dict(raw_score=None, reason=r.get("reason") or "fracture_driver_failed")
        return dict(raw_score=None, reason="fracture_not_run")
    if (MODELS / disease / "manifest.json").exists() and (MODELS / "live_loader.py").exists():
        try:
            import live_features
            ll = _live_loader()
            F = live_features.features_for(job, disease)
            r = ll.score_batch(disease, _batch1(F))     # own batching: live_loader._batch1 does not nest F['crop']
            heads = {c: float(r["heads"][c].iloc[0]) for c in r["heads"].columns}
            return dict(raw_score=float(r["raw"][0]), model=f"models/{disease} (live_loader)",
                        detail=dict(heads=heads, loader_prob=float(r["prob"][0])))
        except KeyError as e:                       # manifest present but no scorer registered yet
            return dict(raw_score=None, reason=f"model_pending ({e})")
        except Exception as e:  # noqa: BLE001
            (job.work / "scores").mkdir(exist_ok=True)
            (job.work / "scores" / f"{disease}.error.txt").write_text(traceback.format_exc())
            return dict(raw_score=None, reason=f"score_error: {type(e).__name__}: {str(e)[:200]}")
    fn, src = find_scorer(disease)
    if fn is None:
        return dict(raw_score=None, reason="model_pending")
    fp = job.work / "features" / f"{disease}.json"
    feats = json.loads(fp.read_text()) if fp.exists() else {}
    try:
        r = fn(str(job.dir), feats)
        rs = r.get("raw_score") if isinstance(r, dict) else r
        if rs is None:
            return dict(raw_score=None, reason=(r or {}).get("reason", "scorer_returned_none"), model=src)
        return dict(raw_score=float(rs), model=src, detail={k: v for k, v in (r if isinstance(r, dict) else {}).items()
                                                             if k != "raw_score"})
    except Exception as e:  # noqa: BLE001
        (job.work / "scores").mkdir(exist_ok=True)
        (job.work / "scores" / f"{disease}.error.txt").write_text(traceback.format_exc())
        return dict(raw_score=None, reason=f"score_error: {type(e).__name__}: {str(e)[:200]}", model=src)


def score_all(job: Job, source: str) -> dict:
    import calib
    from common_live import write_json
    out = {}
    for d in DISEASES:
        r = raw_score(job, d)
        if r["raw_score"] is None:
            th, tset = calib.thresholds_for(d, source if d == "fracture" else "merlin")
            rec = dict(disease=d, prob=None, raw_score=None, reason=r.get("reason"), status=None, spec95_flag=None,
                       threshold_set=tset, **th)
        else:
            rec = dict(disease=d, raw_score=r["raw_score"], model=r.get("model"), detail=r.get("detail"),
                       **calib.finding(d, r["raw_score"], source if d == "fracture" else "merlin"))
        out[d] = rec
        write_json(job.work / "scores" / f"{d}.json", rec)
    return out

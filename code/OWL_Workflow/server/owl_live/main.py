"""OWL workstation backend: live-inference job API + static site (replaces python -m http.server).

Run:  server/.venv/bin/python -m owl_live.main --port 8840        (cwd = server/)
Bind is always 127.0.0.1.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import pipeline as P
from .jobs import ID_RE, TERMINAL, AlreadyRunning, InstanceLock, JobStore, NotStoppable, OwnedElsewhere, new_job_id

SERVER = Path(__file__).resolve().parents[1]
ROOT = SERVER.parent                                   # OWL_Workflow/
JOBS = Path(os.environ.get("OWL_JOBS_DIR") or SERVER / "jobs")
MAX_UPLOAD = int(os.environ.get("OWL_MAX_UPLOAD_MB", "4096")) * 1024 * 1024

store: JobStore | None = None
LOCK: InstanceLock | None = None                       # taken in main() before the port is bound


@asynccontextmanager
async def lifespan(_app):
    global store
    store = JobStore(JOBS, P.load_config(), LOCK)        # without main(): JobStore takes the lock itself
    try:                                                 # report translations interrupted by a restart
        from .report_io import resume_pending_translations
        resume_pending_translations(JOBS)
    except Exception as e:  # noqa: BLE001
        print("resume_pending_translations:", e)
    yield


app = FastAPI(title="OWL live inference", version="0.1", lifespan=lifespan)


def _viewable(j: dict) -> bool:
    """findings + attention can be opened: results ready, finished, or stopped while only the report was left."""
    return j["status"] in ("results_ready", "done", "partial") or (
        j["status"] == "cancelled" and (j.get("cancel") or {}).get("from_status") == "results_ready")


def _public(j: dict, stats: bool = False) -> dict:
    """job.json minus bulky ctx internals (+ stage_stats: expected stage durations, for the live progress bars)."""
    j = dict(j)
    if stats:
        j["stage_stats"] = store.stage_stats(host=j.get("vision_host_alias"))   # ETA from runs on this job's host
    ctx = dict(j.get("ctx") or {})
    j["ctx"] = {k: v for k, v in ctx.items() if k not in ("dicom",)}
    if ctx.get("dicom"):
        d = ctx["dicom"]
        j["series"] = {"chosen": d.get("chosen"), "n_series": d.get("n_series"), "rule": d.get("rule"),
                       "candidates": d.get("candidates")}
    demo = ctx.get("demographics") or {}
    j["study_desc"] = ctx.get("study_desc")                      # flat convenience fields for the worklist
    j["upload_name"] = ctx.get("input_name")
    j["input_kind"] = ctx.get("input_kind")
    j["age"] = (demo.get("patient_age") or "").lstrip("0").rstrip("Y") or None
    j["sex"] = demo.get("patient_sex") or None
    j["n_pred_positive"] = (ctx.get("counts") or {}).get("positive")
    j["queue_position"] =store.queue_position(j["id"]) if j["status"] == "queued" else None
    j["case_url"] = f"/live/{j['id']}/" if _viewable(j) else None
    j["viewer_url"] = f"/app/index.html?data=live&case={j['id']}" if j["case_url"] else None
    return j


# ---------------- API ----------------
@app.get("/api/health")
def health():
    cfg = store.config
    return {"ok": True, "service": "owl-live", "version": app.version, "time": P.now(),
            "runner_config": Path(cfg["_path"]).name, "pid": os.getpid(), "jobs_dir": str(JOBS),
            "stages": [{"name": s.name, "name_zh": P.STAGE_ZH[s.name], **s.describe()} for s in store.stages],
            "sync_workers": store.n_sync, "host_pools": [p.snapshot() for p in store.pools]}


def _safe_name(name: str) -> str:
    name = name.replace("\\", "/").split("/")[-1]
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)[:120] or "file"


def _safe_rel(rel: str) -> Path | None:
    parts = [p for p in rel.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    return Path(*[re.sub(r"[^A-Za-z0-9._ -]", "_", p)[:120] for p in parts])


@app.post("/api/jobs")
async def create_job(files: list[UploadFile] = File(...), dataset: str = Form("cases"),
                     paths: list[str] | None = Form(None), study_desc: str | None = Form(None)):
    if not re.match(r"^[A-Za-z0-9_-]{1,40}$", dataset):
        raise HTTPException(400, "dataset 格式不正確")
    if not files:
        raise HTTPException(400, "沒有收到檔案")
    jid = new_job_id()
    jdir = JOBS / jid
    inp = jdir / "input"
    inp.mkdir(parents=True)
    total = 0
    saved: list[Path] = []
    try:
        for k, f in enumerate(files):
            rel = _safe_rel(paths[k]) if paths and k < len(paths) and paths[k] else None
            dst = inp / "raw" / (rel or Path(f"{k:05d}_{_safe_name(f.filename or 'file')}"))
            if len(files) == 1 or (f.filename or "").lower().endswith((".nii", ".nii.gz", ".zip")):
                dst = inp / _safe_name(f.filename or "upload")
            dst.parent.mkdir(parents=True, exist_ok=True)
            with open(dst, "wb") as fh:
                while chunk := await f.read(1 << 20):
                    total += len(chunk)
                    if total > MAX_UPLOAD:
                        raise HTTPException(413, f"上傳超過 {MAX_UPLOAD >> 20} MB 上限")
                    fh.write(chunk)
            saved.append(dst)
        names = [p.name.lower() for p in saved]
        nii = [p for p in saved if p.name.lower().endswith((".nii", ".nii.gz"))]
        zips = [p for p in saved if p.name.lower().endswith(".zip")]
        ctx = {"job_id": jid, "dataset": dataset, "n_files": len(saved), "bytes": total}
        if nii:
            if len(nii) > 1:
                raise HTTPException(400, "一次只能上傳一個 NIfTI 檔")
            ctx.update(input_kind="nifti", input_path=str(nii[0].relative_to(jdir)), input_name=nii[0].name)
        elif zips:
            out = inp / "dicom"
            for z in zips:
                _extract_zip(z, out)
            ctx.update(input_kind="dicom", input_path=str(out.relative_to(jdir)), input_name=zips[0].name if len(zips) == 1 else f"{len(zips)} 個 zip")
        else:
            ctx.update(input_kind="dicom", input_path=str((inp / "raw").relative_to(jdir)),
                       input_name=(paths[0].split("/")[0] if paths and paths[0] and "/" in paths[0] else f"{len(saved)} 個 DICOM 檔"))
        del names
        ctx["study_desc"] = study_desc or f"即時推論・{ctx['input_name']}"
    except HTTPException:
        shutil.rmtree(jdir, ignore_errors=True)
        raise
    except zipfile.BadZipFile:
        shutil.rmtree(jdir, ignore_errors=True)
        raise HTTPException(400, "zip 檔損毀或格式不正確")
    j = store.create(jid, ctx)
    return JSONResponse(_public(j), status_code=201)


def _extract_zip(z: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(z) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = _safe_rel(info.filename)
            if rel is None or rel.parts[0] == "__MACOSX" or rel.name.startswith("._"):
                continue
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(dst, "wb") as fh:
                shutil.copyfileobj(src, fh, 1 << 20)


def _get(jid: str) -> dict:
    if not ID_RE.match(jid):
        raise HTTPException(404, "job not found")
    j = store.get(jid)
    if not j:
        raise HTTPException(404, "job not found")
    return j


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": [_public(j) for j in store.list()]}


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    return _public(_get(jid), stats=True)


@app.get("/api/stage_stats")
def stage_stats():
    """expected_s per stage (median elapsed_s of finished non-mock stages, else default), n, source, substeps_s."""
    return store.stage_stats()


@app.post("/api/jobs/{jid}/cancel")
def cancel_job(jid: str):
    """Stop a queued / running / results_ready job (also an orphaned one whose backend died): status "cancelled",
    local work stops at the next check, remote runs are killed best-effort in the background (job.cancel.remote)."""
    _get(jid)
    try:
        j = store.cancel(jid)
    except KeyError:
        raise HTTPException(404, "job not found")
    except NotStoppable as e:
        raise HTTPException(409, str(e))
    except OwnedElsewhere as e:
        raise HTTPException(409, str(e))
    return _public(j)


@app.delete("/api/jobs/{jid}")
def delete_job(jid: str):
    _get(jid)
    if not store.delete(jid):
        raise HTTPException(409, "分析還在進行中，請先按「停止」再刪除")
    return {"ok": True}


@app.get("/api/jobs/{jid}/log")
def job_log(jid: str):
    _get(jid)
    p = JOBS / jid / "work" / "pipeline.log"
    return FileResponse(p, media_type="text/plain; charset=utf-8") if p.is_file() else JSONResponse({"log": ""})


@app.get("/api/jobs/{jid}/events")
async def job_events(jid: str, request: Request):
    """SSE: event 'job' (full public job JSON) on every change; event 'end' once the job is terminal."""
    _get(jid)

    async def gen():
        last, last_beat = -1, time.time()
        yield "retry: 2000\n\n"
        while True:
            if await request.is_disconnected():
                return
            v = store.version(jid)
            if v != last:
                last = v
                j = store.get(jid)
                if j is None:
                    yield "event: end\ndata: {\"deleted\": true}\n\n"
                    return
                yield f"event: job\ndata: {json.dumps(_public(j, stats=True), ensure_ascii=False)}\n\n"
                if j["status"] in TERMINAL:
                    yield f"event: end\ndata: {json.dumps({'status': j['status']})}\n\n"
                    return
            elif time.time() - last_beat > 15:
                last_beat = time.time()
                yield ": keep-alive\n\n"
            await asyncio.sleep(0.25)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


# ---------------- live outputs: /live/index.json + /live/<job_id>/<file> ----------------
LIVE_ZH = {"queued": "排隊中", "running": "推論中", "results_ready": "結果已出・報告生成中",
           "done": "完成", "partial": "完成（報告未產生）", "error": "失敗", "cancelled": "已停止"}


@app.get("/live/index.json")
def live_index():
    cases = []
    for j in store.list():
        ctx = j.get("ctx") or {}
        demo = ctx.get("demographics") or {}
        ready = _viewable(j)
        cur = next((s["name_zh"] for s in j["stages"] if s["status"] == "running"), None)
        e = {
            "case_id": j["id"],
            "age": (demo.get("patient_age") or "").lstrip("0").rstrip("Y") or None,
            "sex": demo.get("patient_sex") or None,
            "study_desc": ctx.get("study_desc"),
            "n_pred_positive": (ctx.get("counts") or {}).get("positive"),
            "n_not_covered": len(ctx.get("not_covered") or {}) or None,       # scan-coverage: not read, not counted
            "not_covered_zh": "、".join(f"{v}" for v in sorted(set((ctx.get("not_covered") or {}).values()))) or None,
            "is_mock": j.get("mock", False),
            "live_status": j["status"], "live_status_zh": LIVE_ZH.get(j["status"], j["status"]),
            "live_stage_zh": cur, "created": j["created"],
            "vision_host_zh": j.get("vision_host_zh"),
            "host_wait": (j.get("host_wait") or {}).get("message"),
            "error": (j.get("error") or {}).get("message"),
        }
        if not ready:
            e["missing"] = True
        cases.append(e)
    return JSONResponse({"cases": cases, "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "live": True},
                        headers={"Cache-Control": "no-store"})


@app.api_route("/live/{jid}/{name:path}", methods=["GET", "HEAD"])
def live_file(jid: str, name: str):
    _get(jid)
    rel = _safe_rel(name or "case.json")
    out = (JOBS / jid / "out").resolve()
    p = (out / rel).resolve() if rel else None
    if not p or out not in p.parents or not p.is_file():
        raise HTTPException(404, "not found")
    mt = "application/json" if p.suffix == ".json" else "application/gzip" if p.name.endswith(".gz") else None
    return FileResponse(p, media_type=mt, headers={"Cache-Control": "no-store"})


# ---------------- static site ----------------
@app.get("/")
def root():
    return RedirectResponse("/app/index.html")


app.mount("/app", StaticFiles(directory=ROOT / "app", html=True), name="app")
for _d in sorted(ROOT.iterdir()):                       # cases, cases_cg, and any other cases* dataset folder
    if _d.is_dir() and _d.name.startswith("cases"):
        app.mount(f"/{_d.name}", StaticFiles(directory=_d), name=_d.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8840)
    a = ap.parse_args()
    global LOCK
    try:
        LOCK = InstanceLock(JOBS, a.port).acquire()
    except AlreadyRunning as e:
        print(str(e), file=sys.stderr, flush=True)
        sys.exit(3)
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()

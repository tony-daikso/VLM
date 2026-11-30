"""Local glue for the remote report stage (method 4 A+ T_unit_gt_pil): prepare -> push -> Slurm job -> pull -> merge.

The real code lives in VLM/code/.../use_merlin_dataset/live_inference/report/ (synced to CT-rate
/media/daikso/Tony/owl_live/code/report and nano5b /work/u3254574/Tony/owl_live/code/report):
  build_one_prompt.py  job -> exact A+ prompt (original method-4 builders, validated on Merlin val)
  report.sh            GPU host: Lingshu-7B + LoRA, greedy -> out/report_raw.jsonl + out/timing.json
  translate.py         English lines -> 中英並列 fields + impression (Spark Qwen :8003 via `ssh sparks`)

Contract:
  prepare  work/report_prompt.jsonl     {case_id, split "live", prompt, unit_scores, grade_scores, cue_scores}
           (inputs: out/case.json findings[].prob + live series; work/report_inputs.json from the vision stage:
            probs, meta, measure, hu, unit_scores, grade_scores — see build_one_prompt.py)
  remote   <remote_dir>/<job_id>/in/report_prompt.jsonl -> out/{report_raw.jsonl, timing.json, gpu_util.csv, DONE}
  pull     work/report_out/
  merge    English at once -> out/case.json report{generated_findings(_en), generated_text_en, impression_en, lines,
           sentences_all, translation{status}} + findings[].sentence; Chinese (generated_text, impression,
           generated_findings_zh, sentences_all_zh, findings[].sentence_zh) immediately when every sentence is in the
           cache (local translate_cache.json + Spark pre-cache), else by a background thread -> translation.status
           pending -> done | failed. report.status / report.error are stamped by jobs._finalize (stage status).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .mock_stages import write_json
from .pipeline import StageError

CODE_DIR = "/Users/tony.tu/Desktop/戴承智慧/VLM/code/Organ-aware Window Learning/use_merlin_dataset/live_inference/report"
MODELS_DIR = str(Path(__file__).resolve().parent.parent / "models_mirror")    # report_prompt/ (md5-checked)
CACHE = str(Path(__file__).resolve().parent.parent / "translate_cache.json")


def _code(code_dir):
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)


def write_prompt(job_dir: Path, ctx: dict, code_dir: str = CODE_DIR, models_dir: str = MODELS_DIR,
                 require_inputs: bool = False) -> None:
    _code(code_dir)
    import build_one_prompt as bop
    if require_inputs and not (job_dir / "work" / "report_inputs.json").is_file():
        raise StageError("報告輸入資料不完整（缺 report_inputs.json）")
    try:
        row, meta = bop.build_job(job_dir, models_dir, out=job_dir / "work" / "report_prompt.jsonl")
    except SystemExit as e:                       # md5 guard / bad inputs
        raise StageError("報告提示組裝失敗", str(e))
    except (KeyError, ValueError, AssertionError, FileNotFoundError) as e:
        raise StageError("報告提示組裝失敗", repr(e))
    ctx["report_prompt"] = {"warnings": meta["warnings"], "build_s": meta["elapsed_s"]}
    (ctx.get("_log") or (lambda s: None))(f"report prompt built ({meta['elapsed_s']}s), warnings: {meta['warnings']}")


_CASE_LOCK = threading.Lock()                     # case.json writes from translation threads
SPARK_CACHE = ("sparks", "~/Desktop/Tony/owl_live/precache/tr_cache.json")   # pre-cache written on Spark (read only)
ZH_FIELDS = ("generated_text", "impression", "generated_findings_zh", "sentences_all_zh")


def _load_cache(cache: str, spark_cache=SPARK_CACHE) -> dict:
    """local translation cache + the Spark pre-cache (val sentences, precache_translations.py); local wins."""
    c = {}
    if spark_cache:
        try:
            p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", spark_cache[0],
                                f"cat {spark_cache[1]}"], capture_output=True, text=True, timeout=20)
            if p.returncode == 0 and p.stdout.strip():
                c.update(json.loads(p.stdout))
        except (subprocess.TimeoutExpired, ValueError, OSError):
            pass
    if cache and Path(cache).is_file():
        try:
            c.update(json.loads(Path(cache).read_text(encoding="utf-8")))
        except ValueError:
            pass
    return c


def _save_cache(cache: str, new: dict) -> None:
    if not cache or not new:
        return
    with _CASE_LOCK:
        p = Path(cache)
        cur = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        cur.update(new)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, ensure_ascii=False, indent=0), encoding="utf-8")
        os.replace(tmp, p)


def _apply(case: dict, r: dict, translated: bool) -> None:
    """report fields of a translate.py row -> case.json. translated=False: English only (zh fields removed)."""
    rep = case.setdefault("report", {})
    for k in ("generated_findings", "generated_findings_en", "generated_text_en", "impression_en", "lines",
              "sentences_all", "source_arm", "notes", *ZH_FIELDS):
        if k in r:
            rep[k] = r[k]
    rep.pop("mock", None)
    if not translated:
        for k in ZH_FIELDS:
            rep.pop(k, None)
        rep["lines"] = [{**y, "zh": None} for y in rep.get("lines") or []]
    gf, gz = r["generated_findings"], (r.get("generated_findings_zh") or {}) if translated else {}
    for f in case.get("findings", []):
        k = f.get("key")
        f["sentence"] = gf.get(k)
        f["sentences_all"] = r["sentences_all"].get(k, [])
        if translated:
            f["sentence_zh"] = gz.get(k)
            f["sentences_all_zh"] = r["sentences_all_zh"].get(k, [])
        else:
            f.pop("sentence_zh", None)
            f.pop("sentences_all_zh", None)


def merge_report(job_dir: Path, ctx: dict, src_dir: str = "work/report_out", code_dir: str = CODE_DIR,
                 translate_transport: str = "ssh:sparks", translate_endpoint: str = "http://127.0.0.1:8003",
                 cache: str = CACHE, spark_cache=SPARK_CACHE) -> None:
    """English report -> case.json at once (report stage done). Chinese: sentences found in the caches are filled
    immediately; if any sentence is new, report.translation.status = "pending" and a background thread translates
    (Spark Qwen) and updates case.json later (status done / failed). The UI shows English with 「中文翻譯中…」."""
    _code(code_dir)
    import translate as trl
    d = job_dir / src_dir
    raw = d / "report_raw.jsonl"
    if not raw.is_file() or not raw.read_text(encoding="utf-8").strip():
        raise StageError("報告伺服器沒有回傳結果", f"missing {src_dir}/report_raw.jsonl")
    timing = json.loads((d / "timing.json").read_text()) if (d / "timing.json").is_file() else {}
    if timing.get("rc", 0) != 0:
        raise StageError(f"報告生成失敗（代碼 {timing.get('rc')}）", f"see {src_dir}/slurm-*.log")
    gen = json.loads(raw.read_text(encoding="utf-8").splitlines()[0])
    cj = job_dir / "out" / "case.json"
    case = json.loads(cj.read_text(encoding="utf-8"))
    sents = [y["en"] for y in trl.parse_lines(gen.get("raw", ""))]
    c = _load_cache(cache, spark_cache)
    seed = json.loads((Path(code_dir) / "tr_seed.json").read_text(encoding="utf-8"))["pairs"]
    tr = {s: c.get(s) or seed.get(s) for s in sents if s in c or s in seed}
    todo = [s for s in dict.fromkeys(sents) if s not in tr]
    info = {"status": "done" if not todo else "pending", "n_sent": len(set(sents)), "n_cached": len(set(sents)) - len(todo),
            "n_sent_to_llm": len(todo), "failed": [], "model": "cache" if not todo else None,
            "started": time.time()}
    r = trl.assemble(gen, case, tr, info)
    _apply(case, r, translated=not todo)
    rep = case["report"]
    rep["translation"] = info
    pr = ctx.get("report_prompt") or {}
    rep["timing"] = {"prompt_build_s": pr.get("build_s"), "queue_wait_s": timing.get("queue_wait_s"),
                     "llm_load_s": timing.get("ready_s"), "llm_generate_s": timing.get("generate_s"),
                     "slurm_job_wall_s": timing.get("job_wall_s"), "translation_s": 0.0 if not todo else None,
                     "gpu": timing.get("gpu"), "slurm_job_id": timing.get("slurm_job_id")}
    rep["prompt_warnings"] = pr.get("warnings") or []
    with _CASE_LOCK:
        write_json(cj, case)
    (d / "report.jsonl").write_text(json.dumps({**r, "translation": info}, ensure_ascii=False) + "\n", encoding="utf-8")
    if todo:
        start_translation(job_dir, src_dir, code_dir, translate_transport, translate_endpoint, cache, spark_cache)
        ctx["detail"] = f"報告草稿完成（英文）；{len(todo)} 句中文翻譯中"
    else:
        ctx["detail"] = "報告草稿完成（中英並列）"


def start_translation(job_dir: Path, src_dir="work/report_out", code_dir=CODE_DIR, transport="ssh:sparks",
                      endpoint="http://127.0.0.1:8003", cache=CACHE, spark_cache=SPARK_CACHE) -> threading.Thread:
    t = threading.Thread(target=_translate_later, name=f"owl-translate-{job_dir.name}", daemon=True,
                         args=(job_dir, src_dir, code_dir, transport, endpoint, cache, spark_cache))
    t.start()
    return t


def _wait_stage_settled(job_dir: Path, timeout=120):
    """let jobs._finalize stamp case.json first (it rewrites the file when the report stage ends)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            j = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
            st = next((s for s in j.get("stages", []) if s.get("name") == "report"), {})
            if st.get("status") not in ("running", "queued", "pending") and j.get("status") in ("done", "partial", "error"):
                return
        except (OSError, ValueError):
            pass
        time.sleep(2)


def _translate_later(job_dir, src_dir, code_dir, transport, endpoint, cache, spark_cache):
    _code(code_dir)
    import translate as trl
    d = job_dir / src_dir
    cj = job_dir / "out" / "case.json"
    t0 = time.perf_counter()
    try:
        gen = json.loads((d / "report_raw.jsonl").read_text(encoding="utf-8").splitlines()[0])
        sents = [y["en"] for y in trl.parse_lines(gen.get("raw", ""))]
        c = _load_cache(cache, spark_cache)
        tr, info = trl.translate_all(sents, trl.Qwen(transport, endpoint), c)
        new = {s: z for s, z in tr.items() if s not in info["failed"]}
        _save_cache(cache, new)
        ok = len(info["failed"]) < len(set(sents)) or not sents
        info["status"] = "done" if ok else "failed"
        if not ok:
            info["error"] = "中文翻譯失敗（翻譯伺服器忙碌或未連線），顯示英文原文"
    except Exception as e:  # noqa: BLE001
        info, tr, ok = {"status": "failed", "error": "中文翻譯失敗", "detail": str(e)[:300], "failed": []}, {}, False
    info["elapsed_s"] = round(time.perf_counter() - t0, 2)
    _wait_stage_settled(job_dir)
    with _CASE_LOCK:
        case = json.loads(cj.read_text(encoding="utf-8"))
        rep = case.setdefault("report", {})
        if ok:
            r = trl.assemble(gen, case, tr, info)
            _apply(case, r, translated=True)
            rep["notes"] = r["notes"]
        rep["translation"] = {**(rep.get("translation") or {}), **info}
        rep.setdefault("timing", {})["translation_s"] = info["elapsed_s"]
        write_json(cj, case)
    (d / "translation_state.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")


def resume_pending_translations(jobs_root: Path, **kw) -> int:
    """server start: restart translation threads of jobs left with report.translation.status == "pending"."""
    n = 0
    for cj in Path(jobs_root).glob("*/out/case.json"):
        try:
            tr = (json.loads(cj.read_text(encoding="utf-8")).get("report") or {}).get("translation") or {}
        except (OSError, ValueError):
            continue
        jd = cj.parent.parent
        if tr.get("status") == "pending" and (jd / "work" / "report_out" / "report_raw.jsonl").is_file():
            start_translation(jd, **kw)
            n += 1
    return n

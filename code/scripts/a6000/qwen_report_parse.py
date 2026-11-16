"""Parse CT reports with a local Qwen (llama.cpp llama-server, OpenAI-compatible API).

One LLM call per report: for each of the 26 RADAR organs, decide mentioned / description /
normal-abnormal in a single JSON-schema-constrained response (replaces the official
check_organ_mention.py + report_parsing.py + report_parsing_normal.py, ~50 calls/report).

Outputs (same formats as the official RADAR jsons):
  <out_dir>/raw.json             {pid: {report, includes_abdomen, organs: {organ: {...}}}}  (resumable)
  <out_dir>/report_mention.json  {pid: {report, mention: {organ: "yes"/"no"}}}
  <out_dir>/organ_report.json    {pid: {report, organ: description}}
  <out_dir>/organ_normal.json    {pid: {report, organ: "normal"/"abnormal"}}

Usage:
  python qwen_report_parse.py --input ../data/CT_bef2022_report_sample.xlsx --out_dir ../data/qwen_out
"""
import argparse
import collections
import json
import os
import queue
import re
import threading
import time
import urllib.request
import zipfile
import xml.etree.ElementTree as ET

ORGANS = [
    "adrenal gland", "aorta", "large bowel", "duodenum", "esophagus", "gallbladder", "heart",
    "iliac artery", "iliac vena", "inferior vena cava", "kidney", "liver", "lung", "pancreas",
    "portal vein", "pulmonary artery", "rib", "sacrum", "small bowel", "spleen", "stomach",
    "trachea", "bladder", "cervical vertebrae", "thoracic vertebrae", "lumbar vertebrae",
]

# Official supplementary knowledge + additions for this hospital's report style.
ANATOMY = """Supplementary anatomical knowledge:
- The large bowel includes the cecum, colon, rectum, and anal canal. The cecum includes the appendix, so information related to the appendix should also be categorized under the large intestine.
- The small bowel includes the jejunum, and ileum.
- The splenic vein is part of the portal venous system.
- C1 to C7 refer to the cervical vertebrae.
- T1 to T12 refer to the thoracic vertebrae.
- L1 to L5 refer to the lumbar vertebrae.
- Pleural effusion is considered a description relating to the lungs.
- "S1" to "S8" written together with the liver (e.g. "S6 of liver") are Couinaud liver segments and belong to the liver, not the sacrum.
- "Se5/Im30", "Se4 Im64" etc. are series/image numbers, not anatomy.
- A spinal level range covers every anatomy it spans: "L5-S1" is both the lumbar vertebrae and the sacrum; "thoracolumbar spine", "T-L spine" or "TL spine" is both the thoracic and the lumbar vertebrae.
- "EVs" (esophageal varices) and "GEVs" refer to the esophagus.
- A hiatal hernia is a description relating to the stomach.
- The pericardium (e.g. pericardial effusion) and the coronary arteries (e.g. coronary calcification) are part of the heart.
- The superior / inferior mesenteric veins (SMV / IMV) are part of the portal venous system. Portal hypertension and portosystemic collaterals are descriptions relating to the portal vein (abnormal)."""

PROMPT = """You are given a CT report. For each of the following anatomies, extract structured information:
{organs}

Rules:
- Only use the imaging findings and impression of THIS examination. Ignore patient history, clinical information, indication, lab data and prior echo/CXR results written before the findings.
- "mentioned": true only if the report actually names the anatomy (or one of its sub-structures listed in the supplementary knowledge). Generic section text that does not name the anatomy (e.g. "Vasculature: Patent.", "Musculoskeletal: Normal.", "No bowel obstruction.") does NOT count. A word used only as a location reference for another structure (e.g. "para-aortic lymph node", "perisplenic space") does NOT count as mentioning that anatomy.
- "description": if mentioned, extract the description relevant to this anatomy directly from the report (copy the original sentences or clauses verbatim, do not abbreviate with "...", include the affected site, no explanations). If the anatomy has bilateral or multiple parts, combine them into one description. Empty string if not mentioned.
- "status": "normal" or "abnormal" for a mentioned anatomy; "not_mentioned" otherwise.
- "includes_abdomen": decide from the examination/technique line: true for abdominal, abdomen-pelvis, liver, chest+abdomen, or whole-body CT; false for brain/head, neck-only, or chest/thorax/lung-only CT (lung bases or upper abdomen incidentally visible on a chest CT do not count).

{anatomy}

CT report:
{report}"""

ORGAN_SCHEMA = {
    "type": "object",
    "properties": {
        "mentioned": {"type": "boolean"},
        "description": {"type": "string"},
        "status": {"type": "string", "enum": ["normal", "abnormal", "not_mentioned"]},
    },
    "required": ["mentioned", "description", "status"],
}
SCHEMA = {
    "type": "object",
    "properties": {
        "includes_abdomen": {"type": "boolean"},
        "organs": {
            "type": "object",
            "properties": {o: ORGAN_SCHEMA for o in ORGANS},
            "required": ORGANS,
        },
    },
    "required": ["includes_abdomen", "organs"],
}

# --schema compact: list only the mentioned anatomies (roughly halves the output tokens).
PROMPT_COMPACT = """You are given a CT report. Go through the following anatomies in this order and list ONLY those mentioned in the report, each at most once:
{organs}

Rules:
- Only use the imaging findings and impression of THIS examination. Ignore patient history, clinical information, indication, lab data and prior echo/CXR results written before the findings.
- An anatomy is mentioned only if the report actually names it (or one of its sub-structures listed in the supplementary knowledge). Generic section text that does not name the anatomy (e.g. "Vasculature: Patent.", "Musculoskeletal: Normal.", "No bowel obstruction.", "Degenerative change of spine." without a spinal level) does NOT count.
- A word used only to locate ANOTHER structure does NOT count as mentioning that anatomy. Examples that do NOT mention the aorta: "para-aortic lymph node", "paraaortic LNs", "cavoaortic nodes". Other examples: "perisplenic space" (not spleen), "SMV" or "hepatic artery" (not aorta / portal vein unless named).
- "description": extract only the part of the report that describes THIS anatomy (copy the original clauses verbatim, do not abbreviate with "...", include the affected site, no explanations). If one long sentence lists several structures, take only the clause about this anatomy (e.g. "esophagus (-)"), not the whole sentence. If the anatomy has bilateral or multiple parts, combine them into one description.
- "status": "normal" or "abnormal".
- "includes_abdomen": decide from the examination/technique line: true for abdominal, abdomen-pelvis, liver, chest+abdomen, or whole-body CT; false for brain/head, neck-only, or chest/thorax/lung-only CT (lung bases or upper abdomen incidentally visible on a chest CT do not count).

{anatomy}

CT report:
{report}"""

SCHEMA_COMPACT = {
    "type": "object",
    "properties": {
        "includes_abdomen": {"type": "boolean"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "organ": {"type": "string", "enum": ORGANS},
                    "description": {"type": "string"},
                    "status": {"type": "string", "enum": ["normal", "abnormal"]},
                },
                "required": ["organ", "description", "status"],
            },
        },
    },
    "required": ["includes_abdomen", "findings"],
}


def expand_compact(out):
    """Convert the compact answer to the full {organs: {organ: {...}}} format (duplicates merged)."""
    organs = {o: {"mentioned": False, "description": "", "status": "not_mentioned"} for o in ORGANS}
    for f in out["findings"]:
        o = organs[f["organ"]]
        if o["mentioned"]:
            o["description"] += " " + f["description"]
            if f["status"] == "abnormal":
                o["status"] = "abnormal"
        else:
            organs[f["organ"]] = {"mentioned": True, "description": f["description"], "status": f["status"]}
    return {"includes_abdomen": out["includes_abdomen"], "organs": organs,
            "n_findings": len(out["findings"])}


def read_xlsx_column(path, header="Report"):
    """Minimal xlsx reader (stdlib only): returns the non-empty cells of the column named `header`."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iter(f"{{{ns['m']}}}row"):
        cells = {}
        for c in row.findall("m:c", ns):
            col = re.match(r"[A-Z]+", c.get("r")).group()
            if c.get("t") == "s":
                val = shared[int(c.find("m:v", ns).text)]
            elif c.get("t") == "inlineStr":
                val = "".join(t.text or "" for t in c.iter(f"{{{ns['m']}}}t"))
            else:
                v = c.find("m:v", ns)
                val = v.text if v is not None else ""
            cells[col] = val
        rows.append(cells)
    col = next(k for k, v in rows[0].items() if v.strip() == header)
    return [r[col] for r in rows[1:] if r.get(col, "").strip()]


def call_llm(report, args, url):
    compact = args.schema == "compact"
    prompt, schema = (PROMPT_COMPACT, SCHEMA_COMPACT) if compact else (PROMPT, SCHEMA)
    body = {
        "model": "qwen",
        "messages": [{"role": "user", "content": prompt.format(
            organs=", ".join(ORGANS), anatomy=ANATOMY, report=report)}],
        "temperature": 0,
        "max_tokens": 4096,
        "response_format": {"type": "json_schema", "json_schema": {"name": "ct", "schema": schema}},
        "chat_template_kwargs": {"enable_thinking": args.thinking},
    }
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                resp = json.load(r)
            out = json.loads(resp["choices"][0]["message"]["content"])
            return (expand_compact(out) if compact else out), resp.get("usage", {})
        except Exception as e:
            if attempt == 2:
                raise
            print(f"retry ({e})")
            time.sleep(2 ** attempt)


def export(raw, out_dir):
    mention, organ_report, organ_normal = {}, {}, {}
    for pid, r in raw.items():
        mention[pid] = {"report": r["report"], "mention": {}}
        organ_report[pid] = {"report": r["report"]}
        organ_normal[pid] = {"report": r["report"]}
        for o in ORGANS:
            v = r["organs"][o]
            yes = v["mentioned"] and v["status"] != "not_mentioned" and v["description"].strip() != ""
            mention[pid]["mention"][o] = "yes" if yes else "no"
            if yes:
                organ_report[pid][o] = v["description"].strip()
                organ_normal[pid][o] = v["status"]
    for name, d in [("report_mention", mention), ("organ_report", organ_report), ("organ_normal", organ_normal)]:
        with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help=".xlsx (column 'Report') or .json {pid: {report: ...}}")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--url", default="http://127.0.0.1:8080",
                   help="one or more servers, comma-separated; they share one work queue")
    p.add_argument("--workers", default="8",
                   help="concurrent requests per server, e.g. '32' (all servers) or '32,24' (per server)")
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--schema", choices=["full", "compact"], default="full",
                   help="full: all 26 organs in the output; compact: only mentioned organs (faster)")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    if args.input.endswith(".xlsx"):
        reports = {f"R{i:05d}": t for i, t in enumerate(read_xlsx_column(args.input), 1)}
    else:
        reports = {k: v["report"] for k, v in json.load(open(args.input)).items()}
    if args.limit:
        reports = dict(list(reports.items())[:args.limit])

    os.makedirs(args.out_dir, exist_ok=True)
    raw_path = os.path.join(args.out_dir, "raw.json")
    raw = json.load(open(raw_path)) if os.path.exists(raw_path) else {}
    todo = [k for k in reports if k not in raw]
    print(f"{len(reports)} reports, {len(raw)} done, {len(todo)} to do")

    urls = [u.strip().rstrip("/") for u in args.url.split(",")]
    workers = [int(w) for w in args.workers.split(",")]
    workers = workers * len(urls) if len(workers) == 1 else workers
    assert len(workers) == len(urls), "--workers must be one number or one per --url"

    # Every worker thread pulls the next report from one shared queue, so faster servers take more.
    # A failed report goes back into the queue (up to MAX_TRIES) and that worker pauses, so a server
    # that goes down mid-run does not burn through the queue marking everything as failed.
    MAX_TRIES = 5
    jobs, results = queue.Queue(), queue.Queue()
    tries = collections.Counter()
    for k in todo:
        jobs.put(k)

    def worker(url):
        while True:
            try:
                pid = jobs.get(timeout=5)
            except queue.Empty:
                if pending[0] == 0:
                    return
                continue
            try:
                results.put((pid, url, *call_llm(reports[pid], args, url), None))
            except Exception as e:
                tries[pid] += 1
                if tries[pid] < MAX_TRIES:
                    print(f"requeue {pid} ({url}, try {tries[pid]}): {e}", flush=True)
                    jobs.put(pid)
                    time.sleep(30)
                else:
                    results.put((pid, url, None, None, e))

    pending = [len(todo)]  # reports without a final result yet; workers exit when it reaches 0

    for url, n in zip(urls, workers):
        for _ in range(n):
            threading.Thread(target=worker, args=(url,), daemon=True).start()

    def save():
        tmp = raw_path + ".tmp"
        json.dump(raw, open(tmp, "w"), ensure_ascii=False, indent=1)
        os.replace(tmp, raw_path)  # never leave a half-written raw.json behind

    # Save every 20 reports for small runs, but at most every SAVE_EVERY seconds for big ones
    # (rewriting a 100 MB raw.json every few seconds would be wasteful).
    SAVE_EVERY = 120
    t0, n_out, failed = time.time(), 0, []
    last_save = t0
    per_server = collections.Counter()
    for i in range(1, len(todo) + 1):
        pid, url, out, usage, err = results.get()
        pending[0] -= 1
        if err is not None:
            failed.append(pid)
            print(f"FAILED {pid} ({url}): {err}", flush=True)
        else:
            n_out += usage.get("completion_tokens", 0)
            per_server[url] += 1
            raw[pid] = {"report": reports[pid], **out, "server": url}
        if i % 20 == 0 or i == len(todo):
            if len(todo) <= 1000 or time.time() - last_save > SAVE_EVERY or i == len(todo):
                save()
                last_save = time.time()
            dt = time.time() - t0
            split = "  ".join(f"{u}: {c}" for u, c in per_server.items()) if len(urls) > 1 else ""
            print(f"{i}/{len(todo)}  {dt / i:.2f}s/report  {n_out / dt:.0f} out tok/s  {split}", flush=True)
    save()
    export(raw, args.out_dir)
    print(f"done, failed: {failed}")


if __name__ == "__main__":
    main()

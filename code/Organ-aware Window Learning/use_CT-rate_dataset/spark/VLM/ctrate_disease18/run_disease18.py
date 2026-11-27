#!/usr/bin/env python3
"""Label the 18 CT-RATE abnormalities from each chest CT report with Qwen on an OpenAI-compatible vLLM endpoint.

Based on run_cg10k.py (Merlin disease14 recipe: guided JSON, thinking off, temperature 0, quotes + category +
detail + why + p), with these changes for CT-RATE:
  - 4 categories (yes / probably_yes / probably_no / no) plus a boolean `mentioned` per finding
  - 18 findings with their own detail fields; OFFICIAL maps each key to the CT-RATE label column
  - every output line carries quotes_ok / quotes_bad (are the quotes exact substrings of the report?)
    and rule_bad (mentioned=false must come with no quotes and category "no")

Each output line keeps the raw model text and parse_ok. Resumable: text_ids with a parse_ok line in --out are
skipped; failed parses and HTTP errors are retried on the next run. A half-written last line is tolerated.

Usage:
  python run_disease18.py --reports reports_ctrate.json --out labels.jsonl \
      [--url http://127.0.0.1:8000/v1] [--model qwen] [--jobs 32] [--max-tokens 6000] \
      [--ids ids.txt | --ids id1,id2] [--split validation] [--limit 50] [--dry-run]

reports_ctrate.json (from make_reports_json.py): {text_id: {"report": "FINDINGS:\\n...\\n\\nIMPRESSION:\\n...", "split": ...}}
"""
import argparse
import json
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))

# Fixed first line of the user message (no per-patient metadata for now).
EXAM_LINE = "Exam: chest CT, non-contrast unless the report says otherwise."

CATEGORIES = ["yes", "probably_yes", "probably_no", "no"]
SIDE = ["left", "right", "bilateral", "not_stated"]
GRADE = ["mild", "moderate", "severe", "not_stated"]
AMOUNT = ["minimal", "mild", "moderate", "large", "not_stated"]
NUM = {"type": ["number", "null"]}


def enum(*v):
    return {"type": "string", "enum": list(v)}


def multi(*v):
    return {"type": "array", "items": enum(*v), "maxItems": len(v)}


# key -> official CT-RATE label column (multi_abnormality_labels csv), in the official column order
OFFICIAL = {
    "medical_material": "Medical material",
    "arterial_wall_calcification": "Arterial wall calcification",
    "cardiomegaly": "Cardiomegaly",
    "pericardial_effusion": "Pericardial effusion",
    "coronary_artery_wall_calcification": "Coronary artery wall calcification",
    "hiatal_hernia": "Hiatal hernia",
    "lymphadenopathy": "Lymphadenopathy",
    "emphysema": "Emphysema",
    "atelectasis": "Atelectasis",
    "lung_nodule": "Lung nodule",
    "lung_opacity": "Lung opacity",
    "pulmonary_fibrotic_sequela": "Pulmonary fibrotic sequela",
    "pleural_effusion": "Pleural effusion",
    "mosaic_attenuation_pattern": "Mosaic attenuation pattern",
    "peribronchial_thickening": "Peribronchial thickening",
    "consolidation": "Consolidation",
    "bronchiectasis": "Bronchiectasis",
    "interlobular_septal_thickening": "Interlobular septal thickening",
}

DETAIL = {
    "medical_material": {"types": multi("vascular_catheter_port", "cardiac_device", "sternotomy_wire", "stent_graft",
                                        "valve_prosthesis", "tube_drain", "surgical_clip_suture",
                                        "orthopedic_hardware", "breast_implant", "other")},
    "arterial_wall_calcification": {"site": enum("aorta", "aortic_branches", "both", "not_stated"),
                                    "severity": enum(*GRADE)},
    "cardiomegaly": {"degree": enum("borderline", *GRADE), "extent": enum("global", "chamber_only", "not_stated")},
    "pericardial_effusion": {"amount": enum(*AMOUNT), "thickness_mm": NUM},
    "coronary_artery_wall_calcification": {"severity": enum(*GRADE)},
    "hiatal_hernia": {"size": enum("small", "moderate", "large", "not_stated"),
                      "type": enum("sliding", "paraesophageal", "not_stated")},
    "lymphadenopathy": {"short_axis_mm": NUM,
                        "sites": multi("mediastinal", "hilar", "axillary", "supraclavicular", "other")},
    "emphysema": {"type": enum("centrilobular", "paraseptal", "panlobular", "bullous", "mixed", "not_stated"),
                  "side": enum(*SIDE)},
    "atelectasis": {"type": enum("linear_subsegmental", "compressive", "segmental_lobar", "not_stated"),
                    "side": enum(*SIDE)},
    "lung_nodule": {"largest_mm": NUM, "calcified": enum("yes", "no", "mixed", "not_stated"), "side": enum(*SIDE)},
    "lung_opacity": {"pattern": enum("ground_glass", "consolidation_only", "mixed", "other", "not_stated"),
                     "side": enum(*SIDE)},
    "pulmonary_fibrotic_sequela": {"type": enum("sequela_band_scar", "interstitial_fibrosis", "not_stated"),
                                   "side": enum(*SIDE)},
    "pleural_effusion": {"side": enum(*SIDE), "amount": enum(*AMOUNT), "thickness_mm": NUM},
    "mosaic_attenuation_pattern": {"side": enum(*SIDE)},
    "peribronchial_thickening": {"side": enum(*SIDE)},
    "consolidation": {"side": enum(*SIDE)},
    "bronchiectasis": {"type": enum("cylindrical", "varicose", "cystic", "traction", "not_stated"),
                       "side": enum(*SIDE)},
    "interlobular_septal_thickening": {"side": enum(*SIDE)},
}
FINDINGS = list(OFFICIAL)
assert FINDINGS == list(DETAIL), "OFFICIAL and DETAIL must list the same findings in the same order"


def strict(obj):
    return {"type": "object", "properties": obj, "required": list(obj), "additionalProperties": False}


def schema():
    return strict({f: strict({"quotes": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
                              "mentioned": {"type": "boolean"},
                              "category": enum(*CATEGORIES),
                              "detail": strict(d),
                              "why": {"type": "string"},
                              "p": {"type": "integer", "minimum": 0, "maximum": 100}})
                   for f, d in DETAIL.items()})


def user_message(report):
    return f"{EXAM_LINE}\n\n# Report\n\n{report}"


def build_body(report, prompt, a):
    return {"model": a.model, "temperature": 0, "max_tokens": a.max_tokens,
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": user_message(report)}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "labels", "schema": schema()}},
            "chat_template_kwargs": {"enable_thinking": False}}


def check_answer(ans, report):
    """quotes_bad: findings with a quote that is not an exact substring of the report.
    rule_bad: findings that break "mentioned=false -> no quotes and category no"."""
    quotes_bad, rule_bad = [], []
    for f in FINDINGS:
        x = ans[f]
        if any(not q or q not in report for q in x["quotes"]):
            quotes_bad.append(f)
        if not x["mentioned"] and (x["quotes"] or x["category"] != "no"):
            rule_bad.append(f)
    return quotes_bad, rule_bad


def ask(report, prompt, a):
    headers = {"Content-Type": "application/json"}
    if a.api_key:
        headers["Authorization"] = f"Bearer {a.api_key}"
    req = urllib.request.Request(a.url.rstrip("/") + "/chat/completions",
                                 json.dumps(build_body(report, prompt, a)).encode(), headers)
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=a.timeout))
    raw = r["choices"][0]["message"]["content"]
    out = {"answer": None, "parse_ok": False, "quotes_ok": None, "quotes_bad": None, "rule_bad": None}
    try:
        ans = json.loads(raw)
        quotes_bad, rule_bad = check_answer(ans, report)  # KeyError / TypeError here = incomplete answer
        out = {"answer": ans, "parse_ok": True, "quotes_ok": not quotes_bad, "quotes_bad": quotes_bad,
               "rule_bad": rule_bad}
    except Exception:  # noqa: BLE001  truncated or malformed JSON; raw is kept and the id is retried next run
        pass
    return {**out, "raw": raw, "usage": r.get("usage"), "finish": r["choices"][0]["finish_reason"],
            "sec": round(time.time() - t, 1)}


def read_ids(arg):
    """--ids: a file with one text_id per line, or a comma-separated list."""
    if os.path.exists(arg):
        return [l.strip() for l in open(arg) if l.strip()]
    return [s.strip() for s in arg.split(",") if s.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", required=True, help="{text_id: {report, split}} from make_reports_json.py")
    ap.add_argument("--out", required=True, help="jsonl, appended to")
    ap.add_argument("--ids", help="file with one text_id per line, or id1,id2,... (default: all, in file order)")
    ap.add_argument("--split", help="only reports whose split contains this value, e.g. validation")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many reports (pilot)")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible base url")
    ap.add_argument("--model", default="qwen", help="vLLM --served-model-name")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--prompt", default=os.path.join(HERE, "prompt.md"))
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--dry-run", action="store_true", help="print the first request body and exit; nothing is sent")
    a = ap.parse_args()

    prompt = open(a.prompt, encoding="utf-8").read()
    reports = json.load(open(a.reports, encoding="utf-8"))
    ids = read_ids(a.ids) if a.ids else list(reports)
    missing = [s for s in ids if s not in reports]
    if missing:
        raise SystemExit(f"{len(missing)} ids not in {a.reports}, e.g. {missing[:3]}")
    if a.split:
        ids = [s for s in ids if a.split in (reports[s].get("split") or "").split(",")]

    done = set()
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            try:
                j = json.loads(l)
            except Exception:  # noqa: BLE001  half-written last line after a kill
                continue
            if j.get("parse_ok"):
                done.add(j["text_id"])
    todo = [s for s in ids if s not in done][: a.limit or None]
    print(f"{len(todo)} to do, {len(done)} done", flush=True)

    if a.dry_run:
        if todo:
            print(json.dumps(build_body(reports[todo[0]]["report"], prompt, a), indent=2, ensure_ascii=False))
        return

    t0, n, bad, qbad, lock = time.time(), [0], [0], [0], threading.Lock()

    def one(tid):
        rec = reports[tid]
        try:
            r = ask(rec["report"], prompt, a)
        except Exception as e:  # noqa: BLE001  log and keep going; rerun picks it up
            print(f"{tid} FAILED {str(e)[:300]}", flush=True)
            return
        line = json.dumps({"text_id": tid, "split": rec.get("split"), **r}, ensure_ascii=False) + "\n"
        with lock:
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(line)
            n[0] += 1
            bad[0] += not r["parse_ok"]
            qbad[0] += r["quotes_ok"] is False
            if n[0] % 20 == 0 or n[0] == len(todo):
                el = time.time() - t0
                print(f"[{time.strftime('%m-%d %H:%M')}] {n[0]}/{len(todo)}  {el / n[0]:.2f}s/report  "
                      f"parse_fail {bad[0]}  quotes_bad {qbad[0]}  "
                      f"eta {(len(todo) - n[0]) * el / n[0] / 60:.0f} min", flush=True)

    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, todo))


if __name__ == "__main__":
    main()

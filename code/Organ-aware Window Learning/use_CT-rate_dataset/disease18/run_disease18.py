#!/usr/bin/env python3
"""Label the 18 CT-RATE abnormalities from each chest CT report with Qwen on an OpenAI-compatible vLLM endpoint.

Based on run_cg10k.py (Merlin disease14 recipe: guided JSON, thinking off, temperature 0). Two prompt versions,
chosen with --version (default v2):

  v1  prompt_CT-rate_v1.md. Per finding: quotes (max 2) -> mentioned -> category -> detail -> why -> p.
      4 categories (yes / probably_yes / probably_no / no) plus a boolean `mentioned`.
      rule_bad: mentioned=false must come with no quotes and category "no".
  v2  prompt_CT-rate_v2.md. Per finding: quotes (max 3) -> why -> status -> detail.
      5 statuses (present / probable / uncertain / absent / unmentioned); no `mentioned`, no `p`.
      rule_bad: status "unmentioned" must come with no quotes, every other status with at least one quote.

Both: 18 findings with their own detail fields; OFFICIAL maps each key to the CT-RATE label column; every output
line carries version, quotes_ok / quotes_bad (are the quotes exact substrings of the report?) and rule_bad.

Binary labels (binarise): v1 yes, probably_yes -> 1; probably_no, no -> 0.
                          v2 present, probable -> 1; absent, unmentioned -> 0; uncertain -> None (masked).

Each output line keeps the raw model text and parse_ok. Resumable: text_ids with a parse_ok line of the same
version in --out are skipped; failed parses and HTTP errors are retried on the next run. A half-written last line
is tolerated. v1 and v2 need separate --out files: a file that already holds lines of the other version is
refused (lines without a `version` field are v1).

Usage:
  python run_disease18.py --version v2 --reports reports_ctrate.json --out labels_v2.jsonl \
      [--url http://127.0.0.1:8000/v1] [--model qwen] [--jobs 32] [--max-tokens 6000] \
      [--ids ids.txt | --ids id1,id2] [--split validation] [--limit 50] [--dry-run]
  python run_disease18.py --version v1 --reports reports_ctrate.json --out labels_v1.jsonl ...
  python run_disease18.py --write-schema        # writes prompt_CT-rate_v2_schema.json (the schema sent for v2)

reports_ctrate.json (from make_reports_json.py): {text_id: {"report": "FINDINGS:\\n...\\n\\nIMPRESSION:\\n...", "split": ...}}
"""
import argparse
import json
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))

# Fixed first line of the user message (no per-patient metadata for now).
EXAM_LINE = "Exam: chest CT, non-contrast unless the report says otherwise."

VERSIONS = ["v1", "v2"]
PROMPT_FILE = {"v1": "prompt_CT-rate_v1.md", "v2": "prompt_CT-rate_v2.md"}
LABEL_FIELD = {"v1": "category", "v2": "status"}  # the per-finding key that holds the label

CATEGORIES = ["yes", "probably_yes", "probably_no", "no"]  # v1
STATUSES = ["present", "probable", "uncertain", "absent", "unmentioned"]  # v2
LEVELS = {"v1": CATEGORIES, "v2": STATUSES}
POSITIVE = {"v1": {"yes", "probably_yes"}, "v2": {"present", "probable"}}
MASKED = {"v1": set(), "v2": {"uncertain"}}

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

DETAIL_V1 = {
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

# v2 detail fields, taken from the "detail:" line of each finding in prompt_CT-rate_v2.md and its
# "Shared detail fields" paragraph (side, lobes).
LOBES = multi("RUL", "RML", "RLL", "LUL", "LLL")
AMOUNT_V2 = ["minimal", "small", "moderate", "large", "not_stated"]
DETAIL_V2 = {
    "medical_material": {"types": multi("vascular_catheter_port", "cardiac_device", "sternal_wire",
                                        "stent_or_stent_graft", "valve_prosthesis", "tube_or_drain",
                                        "clip_suture_staple_mesh", "orthopedic_hardware_cement",
                                        "embolisation_coil", "breast_implant", "other")},
    "arterial_wall_calcification": {"sites": multi("thoracic_aorta", "abdominal_aorta", "arch_branches", "iliac",
                                                   "other")},
    "cardiomegaly": {"degree": enum(*GRADE), "chambers": multi("LA", "LV", "RA", "RV")},
    "pericardial_effusion": {"amount": enum(*AMOUNT_V2), "thickness_mm": NUM},
    "coronary_artery_wall_calcification": {"vessels": multi("LM", "LAD", "LCX", "RCA")},
    "hiatal_hernia": {"size": enum("small", "moderate", "large", "not_stated"),
                      "type": enum("sliding", "paraesophageal", "not_stated")},
    "lymphadenopathy": {"short_axis_mm": NUM,
                        "sites": multi("mediastinal", "hilar", "axillary", "supraclavicular_or_neck",
                                       "abdominal_or_retroperitoneal", "pelvic_or_inguinal", "other")},
    "emphysema": {"type": enum("centrilobular", "paraseptal", "panlobular", "bullous", "mixed", "not_stated"),
                  "side": enum(*SIDE)},
    "atelectasis": {"type": enum("linear_subsegmental", "passive_compressive", "segmental_lobar", "not_stated"),
                    "side": enum(*SIDE), "lobes": LOBES},
    "lung_nodule": {"largest_mm": NUM,
                    "attenuation": enum("solid", "part_solid", "ground_glass", "calcified", "mixed", "not_stated"),
                    "side": enum(*SIDE), "lobes": LOBES},
    "lung_opacity": {"pattern": enum("ground_glass", "consolidation", "mixed", "other", "not_stated"),
                     "side": enum(*SIDE), "lobes": LOBES},
    "pulmonary_fibrotic_sequela": {"type": enum("scar_or_band", "interstitial_fibrosis", "not_stated"),
                                   "side": enum(*SIDE), "lobes": LOBES},
    "pleural_effusion": {"side": enum(*SIDE), "amount": enum(*AMOUNT_V2), "thickness_mm": NUM},
    "mosaic_attenuation_pattern": {"side": enum(*SIDE)},
    "peribronchial_thickening": {"side": enum(*SIDE), "lobes": LOBES},
    "consolidation": {"side": enum(*SIDE), "lobes": LOBES},
    "bronchiectasis": {"type": enum("cylindrical", "varicose", "cystic", "traction", "not_stated"),
                       "side": enum(*SIDE), "lobes": LOBES},
    "interlobular_septal_thickening": {"side": enum(*SIDE)},
}
DETAIL = {"v1": DETAIL_V1, "v2": DETAIL_V2}
FINDINGS = list(OFFICIAL)
assert FINDINGS == list(DETAIL_V1) == list(DETAIL_V2), "OFFICIAL and DETAIL must list the same findings in order"


def strict(obj):
    return {"type": "object", "properties": obj, "required": list(obj), "additionalProperties": False}


def schema(version):
    if version == "v1":
        return strict({f: strict({"quotes": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
                                  "mentioned": {"type": "boolean"},
                                  "category": enum(*CATEGORIES),
                                  "detail": strict(d),
                                  "why": {"type": "string"},
                                  "p": {"type": "integer", "minimum": 0, "maximum": 100}})
                       for f, d in DETAIL_V1.items()})
    return strict({f: strict({"quotes": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                              "why": {"type": "string"},
                              "status": enum(*STATUSES),
                              "detail": strict(d)})
                   for f, d in DETAIL_V2.items()})


def row_version(row):
    """Version of an output line; lines written before the `version` field existed are v1."""
    return row.get("version") or "v1"


def binarise(version, label):
    """1 / 0 / None (masked: v2 uncertain) for a v1 category or a v2 status."""
    if label in MASKED[version]:
        return None
    return int(label in POSITIVE[version])


def user_message(report):
    return f"{EXAM_LINE}\n\n# Report\n\n{report}"


def build_body(report, prompt, a):
    return {"model": a.model, "temperature": 0, "max_tokens": a.max_tokens,
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": user_message(report)}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "labels", "schema": schema(a.version)}},
            "chat_template_kwargs": {"enable_thinking": False}}


def check_answer(ans, report, version):
    """quotes_bad: findings with a quote that is not an exact substring of the report.
    rule_bad: v1 findings that break "mentioned=false -> no quotes and category no";
              v2 findings that break "unmentioned <-> no quotes" (unmentioned with quotes, or any other status
              without a quote)."""
    quotes_bad, rule_bad = [], []
    for f in FINDINGS:
        x = ans[f]
        if version != "v1" and x["status"] == "unmentioned" and x["quotes"]:
            # The model often quotes the sentence it judged not to count. The status is what matters, so the
            # quotes are dropped from the parsed answer (the untouched output stays in `raw`).
            x["quotes"] = []
        if any(not q or q not in report for q in x["quotes"]):
            quotes_bad.append(f)
        if version == "v1":
            if not x["mentioned"] and (x["quotes"] or x["category"] != "no"):
                rule_bad.append(f)
        else:
            if x["status"] not in STATUSES:
                raise ValueError(f"{f}: status {x['status']!r}")
            if (x["status"] == "unmentioned") != (not x["quotes"]):
                rule_bad.append(f)
    return quotes_bad, rule_bad


OPACITY_WORDS = ("ground", "frosted", "infiltrat", "opacit", "consolid", "crazy", "tree", "bud", "haz", "patch",
                 "pneumon", "nonspecific", "non-specific", "dependent")
# A plain "density increase" / "increase in density" / "increased density": the word before it is missing or a
# function word. "linear density increases", "resorption density increases" (a describing word in front) do not count.
DENSITY_INCREASE = re.compile(r"densit(?:y|ies) increas(?:e|es|ed)\b|increas(?:e|es) in (?:the )?densit(?:y|ies)"
                              r"|increased densit(?:y|ies)")
FUNCTION_WORDS = {"a", "an", "the", "of", "and", "or", "with", "is", "are", "was", "were", "as", "in", "to", "some",
                  "this", "these", "that", "those", "there", "show", "shows", "showing", "area", "areas"}


def plain_density_increase(quote):
    """True when the (lower-cased) quote has a density-increase phrase with no describing word right before it."""
    for m in DENSITY_INCREASE.finditer(quote):
        before = re.findall(r"[a-z]+", quote[:m.start()])
        if not before or before[-1] in FUNCTION_WORDS:
            return True
    return False


def review_flags(ans):
    """Findings to look at by hand. Nothing is changed in the answer.
    lung_opacity: called positive, yet every quote speaks only of scar-type / mosaic / septal findings and none
    names an opacity pattern. This is the one error the prompt has not been able to remove reliably."""
    def quotes(f):
        return [q.lower() for q in ans[f]["quotes"]]

    def has(f, words):
        return any(w in q for q in quotes(f) for w in words)

    flags = []
    pos = ("present", "probable")
    # lung_opacity called positive although no quote names an opacity pattern (the quotes speak of scars, mosaic,
    # septa, a diagnosis...). "density" alone is not a pattern word: it is what the scar-type phrases contain too.
    # A plain "density increase" (plain_density_increase) is an opacity wording too and is not flagged.
    if ans["lung_opacity"]["status"] in pos and quotes("lung_opacity") and not has("lung_opacity", OPACITY_WORDS) \
            and not any(plain_density_increase(s) for s in quotes("lung_opacity")):
        flags.append("lung_opacity")
    # lung_opacity positive or uncertain on a quote that speaks of nodules (a nodule may have been taken for an opacity)
    if ans["lung_opacity"]["status"] in pos + ("uncertain",) and has("lung_opacity", ("nodul",)) \
            and "lung_opacity" not in flags:
        flags.append("lung_opacity")
    # consolidation positive or uncertain with no consolidation / air bronchogram word in the quotes
    if ans["consolidation"]["status"] in pos + ("uncertain",) and quotes("consolidation") \
            and not has("consolidation", ("consolid", "bronchogram")):
        flags.append("consolidation")
    # lung_nodule positive on a consolidation quote that names no nodule, mass or tumour
    if ans["lung_nodule"]["status"] in pos and has("lung_nodule", ("consolid",)) \
            and not has("lung_nodule", ("nodule", "mass", "tumor", "tumour", "metasta", "granulom")):
        flags.append("lung_nodule")
    # fibrotic sequela positive when every quote is about calcific nodules / calcifications
    q = quotes("pulmonary_fibrotic_sequela")
    if ans["pulmonary_fibrotic_sequela"]["status"] in pos and q and all(
            "calcif" in s and not any(w in s for w in ("fibro", "scar", "band", "recession", "densit")) for s in q):
        flags.append("pulmonary_fibrotic_sequela")
    # fibrotic sequela positive with a "calcific nodule" in any quote
    if ans["pulmonary_fibrotic_sequela"]["status"] in pos and any("calcific nodul" in s for s in q) \
            and "pulmonary_fibrotic_sequela" not in flags:
        flags.append("pulmonary_fibrotic_sequela")
    return flags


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
        quotes_bad, rule_bad = check_answer(ans, report, a.version)  # KeyError / TypeError here = incomplete answer
        out = {"answer": ans, "parse_ok": True, "quotes_ok": not quotes_bad, "quotes_bad": quotes_bad,
               "rule_bad": rule_bad}
        if a.version != "v1":
            out["review_flags"] = review_flags(ans)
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
    ap.add_argument("--version", choices=VERSIONS, default="v2", help="prompt + schema version (default v2)")
    ap.add_argument("--reports", help="{text_id: {report, split}} from make_reports_json.py")
    ap.add_argument("--out", help="jsonl, appended to; one file per version")
    ap.add_argument("--write-schema", nargs="?", const="", metavar="PATH",
                    help="write the JSON schema of --version and exit "
                         "(default path: prompt_CT-rate_<version>_schema.json next to this script)")
    ap.add_argument("--ids", help="file with one text_id per line, or id1,id2,... (default: all, in file order)")
    ap.add_argument("--split", help="only reports whose split contains this value, e.g. validation")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many reports (pilot)")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible base url")
    ap.add_argument("--model", default="qwen", help="vLLM --served-model-name")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--prompt", help="default: prompt_CT-rate_<version>.md next to this script")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--dry-run", action="store_true", help="print the first request body and exit; nothing is sent")
    a = ap.parse_args()

    if a.write_schema is not None:
        path = a.write_schema or os.path.join(HERE, f"prompt_CT-rate_{a.version}_schema.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(schema(a.version), f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"{a.version} schema ({len(json.dumps(schema(a.version)))} chars compact) -> {path}")
        return
    if not a.reports or not a.out:
        ap.error("--reports and --out are required")
    a.prompt = a.prompt or os.path.join(HERE, PROMPT_FILE[a.version])

    prompt = open(a.prompt, encoding="utf-8").read()
    reports = json.load(open(a.reports, encoding="utf-8"))
    ids = read_ids(a.ids) if a.ids else list(reports)
    missing = [s for s in ids if s not in reports]
    if missing:
        raise SystemExit(f"{len(missing)} ids not in {a.reports}, e.g. {missing[:3]}")
    if a.split:
        ids = [s for s in ids if a.split in (reports[s].get("split") or "").split(",")]

    done, other = set(), 0
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            try:
                j = json.loads(l)
            except Exception:  # noqa: BLE001  half-written last line after a kill
                continue
            if not isinstance(j, dict):
                continue
            if row_version(j) != a.version:
                other += 1
            elif j.get("parse_ok"):
                done.add(j["text_id"])
    if other:
        raise SystemExit(f"{a.out} holds {other} lines of another version than {a.version}; "
                         f"use a separate --out per version")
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
        line = json.dumps({"text_id": tid, "split": rec.get("split"), "version": a.version, **r}, ensure_ascii=False) + "\n"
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

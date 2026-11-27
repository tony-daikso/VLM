#!/usr/bin/env python3
"""Z arms (multi-attribute QA): Qwen extraction of (finding, attribute type, value) items + question / answer from the
Merlin report text, offline vLLM on one nano5b H100 (Qwen3-32B-FP8 dense, thinking off, temperature 0; the MoE Qwen3-30B-A3B failed:
vLLM's _moe_C needs GLIBC 2.29, nano5b has 2.28).

  python extract_qa.py --model <qwen dir> --reports data_Z/reports_trval.jsonl --ids ids.txt --out data_Z/qa_raw.jsonl
       [--limit N] [--max-tokens 1400]
Only rows whose split is train / val are ever read (the input file holds no test rows; checked again here).
Output per case: {case_id, split, items: [{finding, organ, attr, q, a, flag}], ok, n_out_tokens, finish}.
Resumable: case ids already in --out with ok=true are skipped.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

ATTRS = ["presence", "location", "side", "level", "size", "count", "severity", "character", "density", "chronicity",
         "type", "complication", "extent", "shape", "cause", "status"]
FLAGS = ["none", "ascites_character", "appendicitis_complication", "biliary_dilation_site", "fracture_site",
         "bowel_obstruction_type"]

SYS = "You are a careful radiology data annotator. You output valid JSON only."
INSTR = """Convert the CT abdomen/pelvis report below into question-answer items about IMAGE FINDINGS, for training a model that looks at the CT images and answers questions.

Return JSON only, exactly: {"items": [ ... ]}. Each item is an object:
- "finding": the finding the item is about (short noun phrase, e.g. "right renal cyst", "ascites", "sigmoid diverticulosis", "L1 compression fracture")
- "organ": organ or region (e.g. liver, kidney, ureter, bladder, pancreas, spleen, adrenal, bowel, colon, appendix, peritoneum, aorta, vessels, lymph nodes, spine, rib, pelvis bone, abdominal wall, lung base, uterus, prostate, gallbladder, bile ducts)
- "attr": one of presence, location, side, level, size, count, severity, character, density, chronicity, type, complication, extent, shape, cause, status
- "q": a natural question a radiologist could answer from the images alone. Vary the style: open questions ("Where is ...?", "What is the size of ...?"), yes/no questions ("Is the ... calcified?"), and either-or choices ("Is the cyst simple or complex?").
- "a": short answer, 1 to 12 words, faithful to the report (e.g. "Left lower pole.", "Yes.", "Moderate.", "1.2 cm.", "Simple.")
- "flag": "none", or one of these tags when the item touches the topic:
    "ascites_character": character / density / blood content of ascites or free peritoneal fluid, hemoperitoneum
    "appendicitis_complication": perforation, abscess, phlegmon or other complication of appendicitis
    "biliary_dilation_site": whether bile duct dilation is intrahepatic, extrahepatic or both
    "fracture_site": which bone(s) or where a fracture is (any fracture location, including vertebral level)
    "bowel_obstruction_type": small vs large bowel obstruction, ileus, dilated bowel loops, transition point

Rules:
- Use only facts stated in the report. Do not invent values.
- Skip comparisons with prior exams (interval change, "unchanged", "new"), recommendations, clinical history and lines about technique.
- Prefer abnormal findings and their attributes (location, side, vertebral level, size, number, severity, character, acuity, type, complications).
- Also add 1 or 2 presence items for findings the report explicitly calls absent or normal (answer "No." or "Normal.").
- 4 to 12 items in total; each question must be answerable without seeing the other items.

REPORT:
"""


def parse_items(text):
    t = text.split("</think>")[-1].strip()
    t = re.sub(r"^```(json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    s, e = t.find("{"), t.rfind("}")
    if s < 0 or e < 0:
        return None
    try:
        d = json.loads(t[s:e + 1])
    except Exception:  # noqa: BLE001
        return None
    items = d.get("items") if isinstance(d, dict) else None
    if not isinstance(items, list):
        return None
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        q, a = str(it.get("q", "")).strip(), str(it.get("a", "")).strip()
        if not q or not a:
            continue
        attr = str(it.get("attr", "")).strip().lower()
        flag = str(it.get("flag", "none")).strip().lower()
        out.append({"finding": str(it.get("finding", "")).strip(), "organ": str(it.get("organ", "")).strip(),
                    "attr": attr if attr in ATTRS else "other", "q": q, "a": a,
                    "flag": flag if flag in FLAGS else "none"})
    return out


def clean_report(r):
    return re.sub(r"[ \t]+", " ", r).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--reports", required=True)
    ap.add_argument("--ids", default="", help="optional case-id list to keep")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=1400)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    a = ap.parse_args()
    keep = set(open(a.ids).read().split()) if a.ids else None
    done = set()
    if Path(a.out).exists():
        for l in open(a.out):
            r = json.loads(l)
            if r.get("ok"):
                done.add(r["case_id"])
    rows = []
    for l in open(a.reports):
        r = json.loads(l)
        if r["split"] not in ("train", "val"):
            raise SystemExit("test split is locked")
        if keep is not None and r["case_id"] not in keep:
            continue
        if r["case_id"] in done:
            continue
        rows.append(r)
        if a.limit and len(rows) >= a.limit:
            break
    print(f"[extract] {len(rows)} reports to do ({len(done)} done)", flush=True)
    if not rows:
        return
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              max_num_seqs=a.max_num_seqs, enable_prefix_caching=True, seed=0)
    msgs = [[{"role": "system", "content": SYS}, {"role": "user", "content": INSTR + clean_report(r["report"])}]
            for r in rows]
    t0 = time.time()
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    ctk = {"enable_thinking": False}
    outs = llm.chat(msgs, sp, use_tqdm=True, chat_template_kwargs=ctk)
    retry = []
    res = {}
    ntok = 0
    for r, o in zip(rows, outs):
        g = o.outputs[0]
        ntok += len(g.token_ids)
        items = parse_items(g.text)
        res[r["case_id"]] = (items, len(g.token_ids), g.finish_reason)
        if items is None:
            retry.append(r)
    print(f"[extract] pass 1 {time.time() - t0:.0f}s, {ntok} out tokens, {len(retry)} unparsable -> retry", flush=True)
    if retry:
        sp2 = SamplingParams(temperature=0.3, max_tokens=a.max_tokens + 600, seed=1)
        outs2 = llm.chat([[{"role": "system", "content": SYS},
                           {"role": "user", "content": INSTR + clean_report(r["report"])}] for r in retry], sp2,
                         chat_template_kwargs=ctk)
        for r, o in zip(retry, outs2):
            g = o.outputs[0]
            ntok += len(g.token_ids)
            res[r["case_id"]] = (parse_items(g.text), len(g.token_ids), g.finish_reason)
    nbad = 0
    with open(a.out, "a") as f:
        for r in rows:
            items, n, fin = res[r["case_id"]]
            nbad += items is None
            f.write(json.dumps({"case_id": r["case_id"], "split": r["split"], "items": items or [],
                                "ok": items is not None, "n_out_tokens": n, "finish": fin}) + "\n")
    print(f"[extract] done {len(rows)} in {time.time() - t0:.0f}s, out tokens {ntok}, failed {nbad}", flush=True)


if __name__ == "__main__":
    main()

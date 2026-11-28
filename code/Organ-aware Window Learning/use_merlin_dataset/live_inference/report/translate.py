#!/usr/bin/env python3
"""Live report stage, step 3: A+ generation -> 中英並列 report fields for case.json (user decision 11-27: the English
original is primary; each sentence gets a Traditional-Chinese (Taiwan) translation).

Translation: the existing Qwen vLLM on Spark (docker merlin-qwen-fp8-w, http://127.0.0.1:8003, model id "qwen"),
reached with `ssh sparks curl ...` (or directly when this runs on Spark). The service is only called, never restarted
or reconfigured. Greedy (temperature 0), thinking off, all sentences of a report in ONE request (JSON array in / out),
a medical glossary (our 14 disease names + common report terms) and the hand-checked demo pairs (tr_seed.json) as
examples. Sentences already in tr_seed.json or in the translation cache are not sent again. Checks on every
translation: CJK present, every number / vertebral level / unit of the English sentence kept; a failed item is retried
alone once, then falls back to the English sentence (flagged in translation.failed).

Assembly (same rules as the 11-26 demo build.py):
  lines            raw "[tags] sentence" lines of infer.py, identical sentences kept once (first position)
  sentences_all    per finding: every line whose tags include it
  impression       the first line of each finding whose status (case.json, production prob vs t_f1) is positive,
                   numbered, section prefix ("Spleen: ") stripped when >= 4 words remain; none ->
                   "1. No acute abnormality in the 14 assessed categories." / "1. 14 項評估類別均無明顯異常。"
                   The model writes no impression; this is assembled (stated in report.notes).
Output row (owl_live.report_io merge contract, + extras):
  generated_findings / generated_findings_en {disease: en}, generated_findings_zh {disease: zh},
  generated_text_en (en lines), generated_text (zh lines), lines [{keys, en, zh}], impression(_en),
  sentences_all {disease: [en]}, sentences_all_zh, translation {model, elapsed_s, n_sent, n_cached, failed}, notes
usage: python translate.py --gen report_raw.jsonl --case case.json --out report.jsonl [--cache tr_cache.json]
       [--transport ssh:sparks | local] [--endpoint http://127.0.0.1:8003]
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "m4src"))
from m4_common import DISEASES, NAME, ZH  # noqa: E402

TAG_LINE = re.compile(r"^\s*\[([^\]]*)\]\s*(.*?)\s*$")
GLOSSARY = {  # EN term -> 台灣醫學用語 (the 14 disease names are the project's fixed Chinese names)
    "hepatic steatosis": "脂肪肝", "fatty liver": "脂肪肝", "surgically absent gallbladder": "膽囊切除術後",
    "cholecystectomy": "膽囊切除術", "splenomegaly": "脾腫大", "hydronephrosis": "腎水腫",
    "abdominal aortic aneurysm": "腹主動脈瘤", "aneurysm": "動脈瘤", "aneurysmal": "動脈瘤樣擴張",
    "atherosclerosis": "動脈粥狀硬化", "atherosclerotic calcification": "粥狀硬化鈣化", "osteopenia": "骨質減少",
    "bowel obstruction": "腸阻塞", "small bowel obstruction": "小腸阻塞", "appendicitis": "闌尾炎", "ascites": "腹水",
    "free air": "腹腔游離氣體", "pneumoperitoneum": "腹腔游離氣體", "gallstones": "膽結石", "cholelithiasis": "膽結石",
    "biliary ductal dilation": "膽管擴張", "biliary dilatation": "膽管擴張", "fracture": "骨折",
    "free fluid": "游離積液", "hydroureter": "輸尿管積水", "nephrolithiasis": "腎結石", "transition point": "轉折點",
    "decompressed": "塌陷", "compression deformity": "壓迫性變形", "vertebral body": "椎體",
    "pericholecystic fluid": "膽囊周圍積液", "fat stranding": "脂肪浸潤", "appendicolith": "闌尾糞石",
    "common bile duct": "總膽管", "intrahepatic": "肝內", "extrahepatic": "肝外", "attenuation": "密度",
    "hyperemia": "充血", "pneumatosis": "腸壁積氣", "degenerative changes": "退化性變化", "tortuous": "迂曲",
    "Liver and biliary tree": "肝臟與膽道", "Gallbladder": "膽囊", "Spleen": "脾臟", "Kidneys and ureters": "腎臟與輸尿管",
    "Gastrointestinal tract": "胃腸道", "Peritoneal cavity": "腹膜腔", "Vasculature": "血管",
    "Musculoskeletal": "肌肉骨骼", "Pancreas": "胰臟", "Adrenal glands": "腎上腺", "Lymph nodes": "淋巴結",
    "trace": "微量", "small amount": "少量", "moderate": "中度／中量", "large": "大量", "mild": "輕度", "severe": "嚴重",
    "enhancement": "顯影增強", "urothelial": "尿路上皮", "wall thickening": "壁增厚", "dilated": "擴張",
    "stone": "結石", "loops of small bowel": "小腸腸圈", "mesenteric": "腸繫膜", "pelvis": "骨盆腔",
    "acute": "急性", "chronic": "陳舊性／慢性", "subacute": "亞急性", "rib": "肋骨", "pubic ramus": "恥骨枝",
    "sacrum": "薦椎", "iliac": "髂", "acetabulum": "髖臼",
}
SYSTEM = (
    "You translate sentences of an English abdominal CT radiology report into Traditional Chinese as written by "
    "radiologists in Taiwan (繁體中文，台灣醫學用語). Rules: translate faithfully, sentence by sentence; never add, drop "
    "or soften a finding; keep every number, unit (cm, mm, mL, HU), vertebral level (e.g. T12, L1), side (左/右) and "
    "negation exactly; write measurements as '3.7 公分' for cm and '5 毫米' for mm; keep a leading section label "
    "('Spleen:') as its Chinese label followed by a full-width colon '：'; use the glossary terms below. Output ONLY a "
    "JSON array of strings, one translation per input sentence, same order and length.")
NUM = re.compile(r"\b[CTLS]\s?-?\d{1,2}\b|\d+(?:\.\d+)?")


def glossary_text():
    return "\n".join(f"{k} = {v}" for k, v in GLOSSARY.items())


def parse_lines(raw):
    """infer.py raw text -> [{keys, en}] (tags kept as written; identical sentences once, first position)."""
    out = []
    for x in (raw or "").split("\n"):
        m = TAG_LINE.match(x)
        if not m or not m.group(2).strip():
            continue
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        s = m.group(2).strip()
        hit = next((y for y in out if y["en"] == s), None)
        if hit:
            hit["keys"] += [k for k in keys if k not in hit["keys"]]
        else:
            out.append({"keys": keys, "en": s})
    return out


def check(en, zh):
    if not isinstance(zh, str) or not re.search(r"[一-鿿]", zh):
        return False
    norm = lambda s: s.replace(" ", "").replace("-", "")  # noqa: E731
    z = norm(zh)
    return all(norm(t) in z for t in NUM.findall(en))


class Qwen:
    def __init__(self, transport="ssh:sparks", endpoint="http://127.0.0.1:8003", model="qwen", timeout=600):
        self.transport, self.endpoint, self.model, self.timeout = transport, endpoint.rstrip("/"), model, timeout

    def chat(self, messages, max_tokens):
        body = json.dumps({"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                           "chat_template_kwargs": {"enable_thinking": False}})
        url = self.endpoint + "/v1/chat/completions"
        if self.transport == "local":
            req = urllib.request.Request(url, body.encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                resp = json.loads(r.read())
        else:
            host = self.transport.split(":", 1)[1]
            cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host,
                   f"curl -s -m {self.timeout} -H 'Content-Type: application/json' -d @- {shlex.quote(url)}"]
            p = subprocess.run(cmd, input=body, capture_output=True, text=True, timeout=self.timeout + 30)
            if p.returncode != 0 or not p.stdout.strip():
                raise RuntimeError(f"Qwen endpoint unreachable via {host} (rc {p.returncode}): {p.stderr[-300:]}")
            resp = json.loads(p.stdout)
        return resp["choices"][0]["message"]["content"]

    def translate(self, sents, examples):
        ex_in = [e for e, _ in examples]
        ex_out = [z for _, z in examples]
        msgs = [{"role": "system", "content": SYSTEM + "\n\nGlossary:\n" + glossary_text()},
                {"role": "user", "content": json.dumps(ex_in, ensure_ascii=False)},
                {"role": "assistant", "content": json.dumps(ex_out, ensure_ascii=False)},
                {"role": "user", "content": json.dumps(sents, ensure_ascii=False)}]
        txt = self.chat(msgs, max_tokens=120 + 120 * len(sents)).strip()
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt)
        arr = json.loads(txt)
        if not isinstance(arr, list) or len(arr) != len(sents):
            raise ValueError(f"expected {len(sents)} items, got {len(arr) if isinstance(arr, list) else type(arr)}")
        return [str(x).strip() for x in arr]


def translate_all(sents, qwen, cache):
    """-> ({en: zh}, info). cache: {en: zh} (seed pairs + earlier translations), updated in place."""
    seed = json.loads((HERE / "tr_seed.json").read_text(encoding="utf-8"))["pairs"]
    examples = list(seed.items())[:12]
    todo = [s for s in dict.fromkeys(sents) if s not in cache and s not in seed]
    out = {s: (cache.get(s) or seed.get(s)) for s in sents if s in cache or s in seed}
    info = {"model": f"{qwen.model} ({qwen.transport} {qwen.endpoint})", "n_sent": len(set(sents)),
            "n_cached": len(set(sents)) - len(todo), "n_sent_to_llm": len(todo), "failed": [], "llm_calls": 0}
    t0 = time.perf_counter()
    if todo:
        down = False
        try:
            info["llm_calls"] += 1
            res = qwen.translate(todo, examples)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:   # endpoint unreachable / timeout: no retries
            info["batch_error"] = str(e)[:300]
            res, down = [None] * len(todo), True
        except Exception as e:  # noqa: BLE001                            # malformed answer: retry items one by one
            info["batch_error"] = str(e)[:300]
            res = [None] * len(todo)
        for s, z in zip(todo, res):
            if not check(s, z) and not down:
                try:
                    info["llm_calls"] += 1
                    z = qwen.translate([s], examples)[0]
                except Exception as e:  # noqa: BLE001
                    info.setdefault("errors", []).append(str(e)[:200])
                    z = None
            if check(s, z):
                out[s] = cache[s] = z
            else:
                out[s] = s
                info["failed"].append(s)
    info["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return out, info


def assemble(gen, case, tr, info):
    lines = parse_lines(gen.get("raw", ""))
    for y in lines:
        y["zh"] = tr.get(y["en"], y["en"])
    status = {f["key"]: f.get("status") for f in case.get("findings", [])}
    gf = {d: s for d, s in (gen.get("findings") or {}).items()}
    imp_en, imp_zh = [], []
    for d in DISEASES:
        if status.get(d) != "positive":
            continue
        s = next((y for y in lines if d in y["keys"]), None)
        en = s["en"] if s else NAME[d].capitalize() + "."     # positive class without a generated sentence
        if en not in imp_en:
            imp_en.append(en)
            imp_zh.append(s["zh"] if s else ZH[d] + "。")

    def strip(s):
        t = re.sub(r"^[A-Za-z ]+:\s*", "", s)
        return t if len(t.split()) >= 4 else s

    def stripz(s):
        t = re.sub(r"^[^：]+：", "", s)
        return t if len(t) >= 8 else s

    sa = {d: [y["en"] for y in lines if d in y["keys"]] for d in DISEASES}
    return {
        "case_id": gen.get("case_id"),
        "generated_findings": gf, "generated_findings_en": gf,
        "generated_findings_zh": {d: tr.get(s, s) for d, s in gf.items()},
        "generated_text_en": "\n".join(y["en"] for y in lines),
        "generated_text": "\n".join(y["zh"] for y in lines),
        "lines": lines,
        "impression_en": "\n".join(f"{k + 1}. {strip(s)}" for k, s in enumerate(imp_en)) if imp_en
        else "1. No acute abnormality in the 14 assessed categories.",
        "impression": "\n".join(f"{k + 1}. {stripz(s)}" for k, s in enumerate(imp_zh)) if imp_zh
        else "1. 14 項評估類別均無明顯異常。",
        "sentences_all": sa, "sentences_all_zh": {d: [tr.get(s, s) for s in v] for d, v in sa.items()},
        "translation": info,
        "source_arm": "method 4 A+ T_unit_gt_pil (Lingshu-7B + LoRA, greedy)",
        "notes": ("英文為模型原文（主要版本），中文為逐句機器翻譯（Spark Qwen，套用專有名詞表），僅供對照；"
                  "重複句只保留一次；impression 由 status = positive 的類別對應的第一句生成句組成（模型本身不產生 impression）。"
                  + (f" 有 {len(info['failed'])} 句翻譯未通過檢查，以英文原文顯示。" if info.get("failed") else "")),
    }


def run(gen_path, case_path, out_path, cache_path="", transport="ssh:sparks", endpoint="http://127.0.0.1:8003"):
    gen = json.loads(Path(gen_path).read_text(encoding="utf-8").splitlines()[0])
    case = json.loads(Path(case_path).read_text(encoding="utf-8"))
    cache = {}
    if cache_path and Path(cache_path).is_file():
        cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    sents = [y["en"] for y in parse_lines(gen.get("raw", ""))]
    tr, info = translate_all(sents, Qwen(transport, endpoint), cache)
    row = assemble(gen, case, tr, info)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    if cache_path:
        Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gen", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="")
    ap.add_argument("--transport", default="ssh:sparks")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8003")
    a = ap.parse_args()
    row = run(a.gen, a.case, a.out, a.cache, a.transport, a.endpoint)
    for y in row["lines"]:
        print(f"{y['en']}\n  {y['zh']}")
    print("IMPRESSION\n" + row["impression_en"] + "\n" + row["impression"])
    print(json.dumps(row["translation"], ensure_ascii=False))


if __name__ == "__main__":
    main()

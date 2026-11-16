#!/usr/bin/env python3
"""Evaluator for CT-RATE chest findings generation (method 1 templates, method 4 LLM, baselines).

Port of use_merlin_dataset/report_gen/eval/evaluate.py (Merlin file untouched). Pure python (no numpy: the Spark
host python has none). Same idea as Merlin: the generated text is re-labelled with the same Qwen recipe that made
the reference labels -- disease18/run_disease18.py (--version v2 schema, ask(), EXAM_LINE) with
prompt_CT-rate_v6.md, imported, not copied; md5 of both is written into metrics.json and is part of the cache key.

The user message of the re-extraction is
    EXAM_LINE + "# Report" + "FINDINGS:\\n<generated text>\\n\\nIMPRESSION:\\n(none)"
and the reference is the v6 label of the WHOLE report (Findings + Impression; full_v6_merged.jsonl, by text_id).

Inputs
  --gen        generated jsonl, one row per case (key case_id / volume): {"text": ...} or {"findings": {d: sent}}
               (--gen-field picks another text field, e.g. "findings" for targets_dev.jsonl = original Findings)
  --targets    targets_{split}.jsonl: volume -> text_id, split, original Findings (reference for BLEU / ROUGE-L)
  --labels     full_v6_merged.jsonl (reference v6 labels, keyed by text_id). Only lines whose text_id belongs to a
               case of --targets are parsed: labels of other splits (test_locked) are never read.
  --d18-dir    dir with run_disease18.py + prompt_CT-rate_v6.md

Metrics
  * presence per class + micro / macro: sens / spec / PPV / F1.
      reference definition "A" (main): pos present|probable; neg absent|unmentioned; uncertain excluded.
      reference definition "B": neg only absent (unmentioned excluded too).
      generated: strict = present|probable; lenient = + uncertain.
  * critical error: reference positive, generated absent; omission: reference positive, generated unmentioned.
  * attributes (v6 detail) on cases positive in both: side, lobes, nodule size (+-2 mm), effusion amount, ...
  * text: corpus BLEU-1..4, mean ROUGE-L F1 vs the original Findings (BERTScore only with --bertscore-model and
    torch + transformers available; skipped otherwise).
  * --decision-field (method 1B rows carry {"decisions": {d: pos|neg}}): the classifier decisions themselves vs the
    reference, so the loss from "decision -> template text -> Qwen" can be read off.

Qwen requests are cached (--cache; key = prompt md5 + run_disease18 md5 + model tag + max_tokens + user message),
so a rerun only requests what is missing (resumable). Concurrency capped at MAX_JOBS = 64 (merlin-qwen-fp8
max-num-seqs). test_locked is refused unless --allow-test.

usage (on Spark):
  python3 evaluate_ctrate.py --gen out/method1/oracle_dev.jsonl --name oracle_dev600 --ids out/dev600_ids.txt \\
      --targets out/targets_dev.jsonl --labels src/full_v6_merged.jsonl --url http://127.0.0.1:8003/v1 --jobs 24
  python3 evaluate_ctrate.py --summarize --names findings_dev600,oracle_dev600,m1B_dev600 --out-root ...
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAN = float("nan")

POS = {"present", "probable"}
UNC = "uncertain"
STATUSES = ["present", "probable", "uncertain", "absent", "unmentioned"]
MAX_JOBS = 64
IMPRESSION_NONE = "(none)"

ZH = {
    "medical_material": "醫療器材", "arterial_wall_calcification": "動脈壁鈣化", "cardiomegaly": "心臟肥大",
    "pericardial_effusion": "心包膜積液", "coronary_artery_wall_calcification": "冠狀動脈鈣化",
    "hiatal_hernia": "食道裂孔疝氣", "lymphadenopathy": "淋巴結腫大", "emphysema": "肺氣腫", "atelectasis": "肺塌陷",
    "lung_nodule": "肺結節", "lung_opacity": "肺浸潤", "pulmonary_fibrotic_sequela": "纖維化後遺症",
    "pleural_effusion": "肋膜積液", "mosaic_attenuation_pattern": "馬賽克衰減",
    "peribronchial_thickening": "支氣管周圍增厚", "consolidation": "實質化", "bronchiectasis": "支氣管擴張",
    "interlobular_septal_thickening": "小葉間隔增厚",
}
DISEASES = list(ZH)  # = run_disease18.FINDINGS (official column order; asserted after import)

ORD_GRADE = ["mild", "moderate", "severe"]
ORD_AMOUNT = ["minimal", "small", "moderate", "large"]
ORD_SIZE = ["small", "moderate", "large"]
# (disease, field, kind, arg); kinds as in Merlin: cat exact; ord exact + one step; num |diff|<=arg; set exact + overlap
ATTRS = [
    ("medical_material", "types", "set", None),
    ("arterial_wall_calcification", "sites", "set", None),
    ("cardiomegaly", "degree", "ord", ORD_GRADE),
    ("pericardial_effusion", "amount", "ord", ORD_AMOUNT),
    ("coronary_artery_wall_calcification", "vessels", "set", None),
    ("hiatal_hernia", "size", "ord", ORD_SIZE),
    ("lymphadenopathy", "sites", "set", None),
    ("lymphadenopathy", "short_axis_mm", "num", 2.0),
    ("emphysema", "type", "cat", None),
    ("emphysema", "side", "cat", None),
    ("atelectasis", "type", "cat", None),
    ("atelectasis", "side", "cat", None),
    ("atelectasis", "lobes", "set", None),
    ("lung_nodule", "largest_mm", "num", 2.0),
    ("lung_nodule", "attenuation", "cat", None),
    ("lung_nodule", "side", "cat", None),
    ("lung_nodule", "lobes", "set", None),
    ("lung_opacity", "pattern", "cat", None),
    ("lung_opacity", "side", "cat", None),
    ("lung_opacity", "lobes", "set", None),
    ("pulmonary_fibrotic_sequela", "side", "cat", None),
    ("pleural_effusion", "side", "cat", None),
    ("pleural_effusion", "amount", "ord", ORD_AMOUNT),
    ("consolidation", "side", "cat", None),
    ("consolidation", "lobes", "set", None),
    ("bronchiectasis", "type", "cat", None),
    ("bronchiectasis", "side", "cat", None),
]
ATTR_ZH = {"types": "類型", "sites": "部位", "degree": "程度", "amount": "量", "vessels": "血管", "size": "大小",
           "short_axis_mm": "短徑(±2 mm)", "type": "類型", "side": "側別", "lobes": "肺葉", "largest_mm": "最大徑(±2 mm)",
           "attenuation": "密度型態", "pattern": "型態"}


# --------------------------------------------------------------------------------------------- io helpers
def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def read_jsonl(p):
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_d18(d18_dir):
    spec = importlib.util.spec_from_file_location("run_disease18", str(Path(d18_dir) / "run_disease18.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert list(mod.FINDINGS) == DISEASES, "disease18 schema mismatch"
    return mod


def case_id_of(r):
    for k in ("case_id", "volume", "study_id", "id"):
        if k in r:
            return str(r[k])
    raise KeyError(f"no case_id in row keys {list(r)[:8]}")


def gen_text(r, field):
    if field:
        v = r.get(field)
        if isinstance(v, str):
            return v.strip()
        raise KeyError(f"row {case_id_of(r)} has no string field {field!r}")
    for k in ("text", "report", "draft", "generated"):
        if isinstance(r.get(k), str):
            return r[k].strip()
    if isinstance(r.get("findings"), str):
        return r["findings"].strip()
    if isinstance(r.get("findings"), dict):  # dict findings without text: de-duplicated, in dict order
        seen, lines = set(), []
        for s in r["findings"].values():
            s = (s or "").strip()
            if s and s not in seen:
                seen.add(s)
                lines.append(s)
        return " ".join(lines)
    raise KeyError(f"generated row {case_id_of(r)} has no text")


def report_of(text):
    return f"FINDINGS:\n{text}\n\nIMPRESSION:\n{IMPRESSION_NONE}"


TID_RE = re.compile(r'^\{"text_id":\s*"([^"]+)"')


def load_labels(path, need):
    """{text_id: answer} for the text_ids in `need` only; other lines are not json-parsed."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = TID_RE.match(line)
            if m:
                if m.group(1) not in need:
                    continue
            elif not line.strip():
                continue
            r = json.loads(line)
            if r["text_id"] in need and r.get("parse_ok"):
                out[r["text_id"]] = r["answer"]
    return out


# --------------------------------------------------------------------------------------------- Qwen re-extraction
class QwenCache:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.d = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if r.get("parse_ok") or r["key"] not in self.d:
                        self.d[r["key"]] = r
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def get(self, k):
        return self.d.get(k)

    def put(self, row):
        data = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        with self.lock:
            self.d[row["key"]] = row
            # one os.write on an O_APPEND fd: several evaluate runs can share the cache without interleaved lines
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o664)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)


def extract_all(items, d18, prompt, args, key_parts):
    """items: [(case_id, text)] -> {case_id: answer}. Identical texts are requested once."""
    cache = QwenCache(args.cache)
    jobs = min(args.jobs, MAX_JOBS)
    ns = argparse.Namespace(url=args.url, model=args.model, api_key="", max_tokens=args.max_tokens,
                            timeout=args.timeout, version="v2")
    out, todo, by_key = {}, {}, {}
    for cid, text in items:
        rep = report_of(text)
        key = hashlib.sha256(json.dumps([*key_parts, args.qwen_model_tag, args.max_tokens,
                                         d18.user_message(rep)]).encode()).hexdigest()
        hit = cache.get(key)
        if hit is not None and hit.get("parse_ok"):
            out[cid] = hit["answer"]
        else:
            by_key.setdefault(key, []).append(cid)
            todo[key] = (rep, cid)
    print(f"[qwen] {len(items)} texts: {len(items) - sum(map(len, by_key.values()))} cached, "
          f"{len(todo)} unique to request (jobs={jobs})", flush=True)
    if todo and args.no_request:
        print("[qwen] --no-request: uncached texts are left unscored", flush=True)
        return out
    t0, n, nfail = time.time(), [0], [0]
    jl = list(todo.items())

    def one(job):
        key, (rep, cid) = job
        try:
            r = d18.ask(rep, prompt, ns)
            ok = bool(r["parse_ok"]) and r["finish"] == "stop"
            row = {"key": key, "case_id": cid, "parse_ok": ok, "answer": r["answer"], "usage": r["usage"],
                   "finish": r["finish"], "sec": r["sec"], "quotes_bad": r.get("quotes_bad"),
                   "rule_bad": r.get("rule_bad")}
            if not ok:
                row["raw"] = r.get("raw")
        except Exception as e:  # noqa: BLE001  logged; a rerun retries
            row = {"key": key, "case_id": cid, "parse_ok": False, "error": str(e)[:300]}
        cache.put(row)
        if row["parse_ok"]:
            for c in by_key[key]:
                out[c] = row["answer"]
        else:
            nfail[0] += 1
        n[0] += 1
        if n[0] % 20 == 0 or n[0] == len(jl):
            el = time.time() - t0
            print(f"[qwen {time.strftime('%m-%d %H:%M')}] {n[0]}/{len(jl)}  {el / n[0]:.1f}s/text (wall, {jobs} jobs)"
                  f"  fail {nfail[0]}  eta {(len(jl) - n[0]) * el / n[0] / 60:.0f} min", flush=True)

    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(one, jl))
    return out


# --------------------------------------------------------------------------------------------- metrics
def ref_label(st, definition):
    if st in POS:
        return 1
    if st == "absent":
        return 0
    if definition == "A" and st == "unmentioned":
        return 0
    return None


def div(a, b):
    return a / b if b else NAN


def prf(pred, y):
    """pred: list of bool; y: list of 1 / 0 / None (None excluded)."""
    tp = fp = fn = tn = 0
    for p, t in zip(pred, y):
        if t is None:
            continue
        if t == 1:
            tp += p
            fn += not p
        else:
            fp += p
            tn += not p
    return dict(N=tp + fp + fn + tn, n_pos=tp + fn, TP=tp, FP=fp, FN=fn, TN=tn, sens=div(tp, tp + fn),
                spec=div(tn, tn + fp), PPV=div(tp, tp + fp), F1=div(2 * tp, 2 * tp + fp + fn))


def nanmean(xs):
    xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else NAN


def stated(v):
    if v is None or v == "not_stated":
        return False
    if isinstance(v, (list, set)) and not v:
        return False
    if isinstance(v, float) and math.isnan(v):
        return False
    return True


def attr_compare(kind, arg, rv, gv):
    if not stated(gv):
        return False, False
    if kind == "cat":
        return rv == gv, rv == gv
    if kind == "ord":
        if rv not in arg or gv not in arg:
            return rv == gv, rv == gv
        d = abs(arg.index(rv) - arg.index(gv))
        return d == 0, d <= 1
    if kind == "num":
        try:
            ok = abs(float(rv) - float(gv)) <= arg + 1e-9
        except (TypeError, ValueError):
            ok = False
        return ok, ok
    if kind == "set":
        rs, gs = set(rv), set(gv)
        return rs == gs, bool(rs & gs)
    raise ValueError(kind)


# ---------------------------------------------------------------- BLEU / ROUGE-L (same as Merlin, lower-cased words)
TOK_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?|[^\sa-z0-9]")


def tok(s):
    return TOK_RE.findall((s or "").lower())


def ngrams(t, n):
    return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))


def corpus_bleu(hyps, refs, max_n=4):
    match, total = [0] * max_n, [0] * max_n
    hl = rl = 0
    for h, r in zip(hyps, refs):
        hl, rl = hl + len(h), rl + len(r)
        for n in range(1, max_n + 1):
            hc, rc = ngrams(h, n), ngrams(r, n)
            match[n - 1] += sum(min(c, rc[g]) for g, c in hc.items())
            total[n - 1] += max(len(h) - n + 1, 0)
    if hl == 0:
        return {f"BLEU-{n}": 0.0 for n in range(1, max_n + 1)}
    bp = 1.0 if hl > rl else math.exp(1 - rl / hl)
    out = {}
    for n in range(1, max_n + 1):
        ps = [match[k] / total[k] if total[k] and match[k] else 0.0 for k in range(n)]
        out[f"BLEU-{n}"] = bp * math.exp(sum(math.log(p) for p in ps) / n) if all(ps) else 0.0
    return out


def lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(h, r):
    l_ = lcs(h, r)
    if not l_:
        return 0.0
    p, rc = l_ / len(h), l_ / len(r)
    return 2 * p * rc / (p + rc)


def style_metrics(hyp_txt, ref_txt):
    H, R = [tok(x) for x in hyp_txt], [tok(x) for x in ref_txt]
    return {"n_pairs": len(H), **corpus_bleu(H, R),
            "ROUGE-L": nanmean([rouge_l(h, r) for h, r in zip(H, R)]),
            "mean_words_gen": nanmean([len(h) for h in H]), "mean_words_ref": nanmean([len(r) for r in R])}


def bertscore(cands, refs, model_path, layer=17, batch=16, device="cpu", threads=4):
    """Same as Merlin (roberta-large layer 17, no idf, no rescale). Needs torch + transformers."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(threads)
    tk = AutoTokenizer.from_pretrained(model_path)
    m = AutoModel.from_pretrained(model_path).to(device).eval()
    if hasattr(m, "encoder") and hasattr(m.encoder, "layer") and len(m.encoder.layer) > layer:
        m.encoder.layer = m.encoder.layer[:layer]
    is_roberta = "roberta" in type(m).__name__.lower()

    def emb(texts):
        texts = [(" " + t.strip()) if is_roberta else t.strip() for t in texts]
        enc = tk(texts, padding=True, truncation=True, max_length=510, return_tensors="pt",
                 return_special_tokens_mask=True).to(device)
        sp = enc.pop("special_tokens_mask").bool()
        with torch.no_grad():
            hs = m(**enc, output_hidden_states=True).hidden_states[layer]
        hs = torch.nn.functional.normalize(hs.float(), dim=-1)
        keep = enc["attention_mask"].bool() & ~sp
        return [hs[i][keep[i]] for i in range(len(texts))]

    n = len(cands)
    P, R, F = [0.0] * n, [0.0] * n, [0.0] * n
    order = sorted(range(n), key=lambda i: len(cands[i]) + len(refs[i]))
    for i in range(0, n, batch):
        idx = order[i:i + batch]
        ce, re_ = emb([cands[j] for j in idx]), emb([refs[j] for j in idx])
        for j, c, r in zip(idx, ce, re_):
            if len(c) == 0 or len(r) == 0:
                continue
            s = c @ r.T
            p, rr = s.max(1).values.mean().item(), s.max(0).values.mean().item()
            P[j], R[j], F[j] = p, rr, (2 * p * rr / (p + rr) if p + rr > 0 else 0.0)
    return nanmean(P), nanmean(R), nanmean(F)


# --------------------------------------------------------------------------------------------- main
def presence_tables(ok_ids, ref, gen_cat):
    """ref / gen_cat: {cid: {d: status}} -> list of rows (definition A / B x strict / lenient, per class + micro /
    macro)."""
    pres = []
    for definition in ("A", "B"):
        for mode, s in (("strict", POS), ("lenient", POS | {UNC})):
            allp, ally = [], []
            sub = []
            for d in DISEASES:
                y = [ref_label(ref[c][d], definition) for c in ok_ids]
                p = [gen_cat[c][d] in s for c in ok_ids]
                row = dict(definition=definition, mode=mode, disease=d, 疾病=ZH[d], **prf(p, y))
                pres.append(row)
                sub.append(row)
                allp += p
                ally += y
            pres.append(dict(definition=definition, mode=mode, disease="ALL_micro", 疾病="合計（micro）",
                             **prf(allp, ally)))
            pres.append(dict(definition=definition, mode=mode, disease="ALL_macro", 疾病="平均（macro）",
                             **{k: nanmean([r[k] for r in sub]) for k in ("sens", "spec", "PPV", "F1")}))
    return pres


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", default="")
    ap.add_argument("--gen-field", default="", help="text field of --gen rows (default: text / report / ...)")
    ap.add_argument("--alt-text-field", default="", help="also compute BLEU / ROUGE-L on this field "
                                                         "(e.g. text_filler of method 1)")
    ap.add_argument("--decision-field", default="", help="rows carry {d: pos|neg} decisions (method 1B): "
                                                         "score them directly as well")
    ap.add_argument("--name", default="")
    ap.add_argument("--targets", default="")
    ap.add_argument("--labels", default="")
    ap.add_argument("--d18-dir", default=str(HERE), help="dir with run_disease18.py + the prompt")
    ap.add_argument("--prompt-file", default="prompt_CT-rate_v6.md")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--allow-test", action="store_true", help="ONLY after the user unlocked test_locked")
    ap.add_argument("--ids", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--url", default="http://127.0.0.1:8003/v1")
    ap.add_argument("--model", default="qwen", help="vLLM served-model-name")
    ap.add_argument("--jobs", type=int, default=24, help=f"concurrent Qwen requests (capped at {MAX_JOBS})")
    ap.add_argument("--max-tokens", type=int, default=6000, help="same as the v6 label run")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--qwen-model-tag", default="Qwen3.8-27B-FP8", help="part of the cache key")
    ap.add_argument("--cache", default="")
    ap.add_argument("--no-qwen", action="store_true")
    ap.add_argument("--no-request", action="store_true")
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--bertscore-model", default="")
    ap.add_argument("--bertscore-layer", type=int, default=17)
    ap.add_argument("--out-root", default="")
    ap.add_argument("--summarize", action="store_true", help="write <out-root>/SUMMARY.md from --names")
    ap.add_argument("--names", default="")
    ap.add_argument("--summary-out", default="", help="--summarize output file (default <out-root>/SUMMARY.md)")
    ap.add_argument("--title", default="CT-RATE 報告生成基準評估（dev600）", help="--summarize heading")
    a = ap.parse_args()

    if a.summarize:
        return summarize(Path(a.out_root), [x for x in a.names.split(",") if x], a.title, a.summary_out)
    for k in ("gen", "name", "targets", "labels", "out_root"):
        if not getattr(a, k) and not (k == "labels" and a.no_qwen):
            ap.error(f"--{k.replace('_', '-')} is required")
    out = Path(a.out_root) / a.name
    out.mkdir(parents=True, exist_ok=True)
    if a.split != "dev" and not a.allow_test:
        sys.exit("only split dev is open; test_locked needs --allow-test after the user unlocked it")

    # ---- targets (case -> text_id, split, original Findings)
    tgt = {}
    for r in read_jsonl(a.targets):
        if r.get("split") != a.split:
            continue
        tgt[case_id_of(r)] = r
    ids_keep = set(l.strip() for l in open(a.ids) if l.strip()) if a.ids else None
    rows, dropped = [], Counter()
    for r in read_jsonl(a.gen):
        cid = case_id_of(r)
        if cid not in tgt:
            dropped["not in targets split"] += 1
            continue
        if ids_keep is not None and cid not in ids_keep:
            dropped["not in --ids"] += 1
            continue
        rows.append(r)
    if a.limit:
        rows = rows[: a.limit]
    gen = {case_id_of(r): gen_text(r, a.gen_field) for r in rows}
    ids = list(gen)
    print(f"{len(ids)} generated cases in split {a.split}; dropped {dict(dropped)}", flush=True)
    if ids_keep is not None and len(ids) != len(ids_keep) and not a.limit:
        print(f"WARNING: --ids has {len(ids_keep)} ids, {len(ids)} found in --gen", flush=True)

    metrics = {"name": a.name, "gen_file": str(a.gen), "gen_field": a.gen_field or "auto", "split": a.split,
               "ids_file": a.ids, "n_cases": len(ids), "dropped": dict(dropped), "time": time.strftime("%Y-%m-%d %H:%M")}

    if not a.no_qwen:
        d18 = load_d18(a.d18_dir)
        ppath = Path(a.d18_dir) / a.prompt_file
        prompt = ppath.read_text(encoding="utf-8")
        pm, rm = md5(ppath), md5(Path(a.d18_dir) / "run_disease18.py")
        metrics["qwen"] = {"prompt_file": a.prompt_file, "prompt_md5": pm, "run_disease18_md5": rm, "schema": "v2",
                           "url": a.url, "model_tag": a.qwen_model_tag, "max_tokens": a.max_tokens,
                           "temperature": 0, "thinking": False, "impression": IMPRESSION_NONE}
        cache = a.cache or str(Path(a.out_root).parent / "cache" / "qwen_extract_cache_v6.jsonl")
        a.cache = cache
        ext = extract_all([(c, gen[c]) for c in ids], d18, prompt, a, [pm, rm])
        need = {tgt[c]["text_id"] for c in ids}
        labels = load_labels(a.labels, need)
        ok_ids = [c for c in ids if c in ext and tgt[c]["text_id"] in labels]
        metrics["qwen"]["n_extracted_ok"] = len(ok_ids)
        metrics["qwen"]["n_failed_or_unlabelled"] = len(ids) - len(ok_ids)
        if a.extract_only:
            (out / "extract_status.json").write_text(json.dumps({
                "n_cases": len(ids), "n_extracted_ok": len(ok_ids), "n_failed_or_unlabelled": len(ids) - len(ok_ids),
                "time": time.strftime("%Y-%m-%d %H:%M")}))
            print(f"extract-only: {len(ok_ids)}/{len(ids)} ok", flush=True)
            return
        ref = {c: {d: labels[tgt[c]["text_id"]][d]["status"] for d in DISEASES} for c in ok_ids}
        refd = {c: labels[tgt[c]["text_id"]] for c in ok_ids}
        gcat = {c: {d: ext[c][d]["status"] for d in DISEASES} for c in ok_ids}
        with open(out / "per_case_categories.jsonl", "w") as f:  # [reference, generated]; no report text
            for c in ok_ids:
                f.write(json.dumps({"case_id": c, **{d: [ref[c][d], gcat[c][d]] for d in DISEASES}}) + "\n")

        metrics["presence"] = presence_tables(ok_ids, ref, gcat)
        if a.decision_field:
            dec = {case_id_of(r): r[a.decision_field] for r in rows}
            dcat = {c: {d: ("present" if dec[c][d] == "pos" else "absent") for d in DISEASES} for c in ok_ids}
            metrics["decision_presence"] = [r for r in presence_tables(ok_ids, ref, dcat) if r["mode"] == "strict"]

        crit = []
        tp = tc = to = 0
        for d in DISEASES:
            npos = c_ = o_ = 0
            for c in ok_ids:
                if ref[c][d] in POS:
                    npos += 1
                    c_ += gcat[c][d] == "absent"
                    o_ += gcat[c][d] == "unmentioned"
            tp, tc, to = tp + npos, tc + c_, to + o_
            crit.append(dict(disease=d, 疾病=ZH[d], ref_pos=npos, critical=c_, critical_rate=div(c_, npos),
                             omitted=o_, omission_rate=div(o_, npos)))
        crit.append(dict(disease="ALL", 疾病="合計", ref_pos=tp, critical=tc, critical_rate=div(tc, tp), omitted=to,
                         omission_rate=div(to, tp)))
        metrics["critical"] = crit
        metrics["status_agreement_5way"] = {d: nanmean([float(ref[c][d] == gcat[c][d]) for c in ok_ids])
                                            for d in DISEASES}
        metrics["status_agreement_5way_all"] = nanmean([float(ref[c][d] == gcat[c][d]) for c in ok_ids
                                                        for d in DISEASES])
        conf = {}
        for d in DISEASES:
            conf[d] = dict(Counter(f"{ref[c][d]}->{gcat[c][d]}" for c in ok_ids))
        metrics["status_confusion"] = conf

        arows = []
        for d, field, kind, arg in ATTRS:
            n_elig = n_gen_stated = n_exact = n_within = n_halluc = n_both = 0
            for c in ok_ids:
                if ref[c][d] not in POS or gcat[c][d] not in POS:
                    continue
                n_both += 1
                rv = refd[c][d]["detail"].get(field)
                gv = ext[c][d]["detail"].get(field)
                if not stated(rv):
                    n_halluc += int(stated(gv))
                    continue
                n_elig += 1
                n_gen_stated += int(stated(gv))
                e, w = attr_compare(kind, arg, rv, gv)
                n_exact += int(e)
                n_within += int(w)
            arows.append(dict(disease=d, 疾病=ZH[d], field=field, 屬性=ATTR_ZH[field], kind=kind, both_pos=n_both,
                              ref_stated=n_elig, gen_stated=n_gen_stated, acc=div(n_exact, n_elig),
                              acc_if_stated=div(n_exact, n_gen_stated), within=div(n_within, n_elig),
                              gen_only_stated=n_halluc, gen_only_rate=div(n_halluc, n_both - n_elig)))
        metrics["attributes"] = arows

    # ---- text metrics vs the original Findings
    pair_ids = [c for c in ids if (tgt[c].get("findings") or "").strip()]
    ref_txt = [tgt[c]["findings"].strip() for c in pair_ids]
    style = {**style_metrics([gen[c] for c in pair_ids], ref_txt), "n_no_reference": len(ids) - len(pair_ids),
             "reference": "original Findings (targets findings)"}
    if a.alt_text_field:
        alt = {case_id_of(r): (r.get(a.alt_text_field) or "") for r in rows}
        style["alt"] = {"field": a.alt_text_field, **style_metrics([alt[c] for c in pair_ids], ref_txt)}
    if a.bertscore_model and pair_ids:
        try:
            t0 = time.time()
            P, R, F = bertscore([gen[c] for c in pair_ids], ref_txt, a.bertscore_model, a.bertscore_layer)
            style.update({"BERTScore_P": P, "BERTScore_R": R, "BERTScore_F": F,
                          "BERTScore_model": f"{a.bertscore_model} layer {a.bertscore_layer}",
                          "BERTScore_sec": round(time.time() - t0, 1)})
        except Exception as e:  # noqa: BLE001
            style["BERTScore_skipped"] = str(e)[:200]
    else:
        style["BERTScore_skipped"] = "no --bertscore-model"
    metrics["style"] = style

    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1))
    write_md(out / "report.md", metrics)
    print(f"wrote {out}/metrics.json, report.md", flush=True)


def fmt(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


DEF_TITLE = {"A": "定義 A（主要：陰性＝absent＋unmentioned，uncertain 排除）",
             "B": "定義 B（陰性只算 absent；unmentioned、uncertain 排除）"}


def write_md(path, m):
    L = [f"# 評估結果：{m['name']}", "",
         f"- 生成檔：`{m['gen_file']}`（欄位 {m['gen_field']}）；split：{m['split']}；病例 {m['n_cases']}；"
         f"排除 {m['dropped'] or '無'}；時間 {m['time']}"]
    if "qwen" in m:
        q = m["qwen"]
        L += [f"- Qwen 反抽：{q['prompt_file']} md5 `{q['prompt_md5']}`、run_disease18.py md5 `{q['run_disease18_md5']}`"
              f"（schema v2），Impression＝{q['impression']}；成功 {q['n_extracted_ok']} 例、失敗或無標籤 "
              f"{q['n_failed_or_unlabelled']} 例", "- 參考＝整份報告（Findings＋Impression）的 v6 標籤", ""]
        for definition in ("A", "B"):
            L += [f"## 疾病有無：{DEF_TITLE[definition]}", "",
                  "| 疾病 | N | 陽性 | 敏感度 | 特異度 | PPV | F1 | 敏感度（寬鬆） | F1（寬鬆） |",
                  "|---|---|---|---|---|---|---|---|---|"]
            S = {r["disease"]: r for r in m["presence"] if r["definition"] == definition and r["mode"] == "strict"}
            Ln = {r["disease"]: r for r in m["presence"] if r["definition"] == definition and r["mode"] == "lenient"}
            for d in DISEASES + ["ALL_micro", "ALL_macro"]:
                s, l_ = S[d], Ln[d]
                L.append(f"| {s['疾病']} | {s.get('N', '')} | {s.get('n_pos', '')} | {fmt(s['sens'])} | {fmt(s['spec'])} | "
                         f"{fmt(s['PPV'])} | {fmt(s['F1'])} | {fmt(l_['sens'])} | {fmt(l_['F1'])} |")
            L += ["", "嚴格：生成反抽為 present / probable 才算陽性；寬鬆：再加 uncertain。", ""]
        if "decision_presence" in m:
            L += ["## 分類器決策本身（不經樣板與 Qwen，定義 A）", "", "| 疾病 | 敏感度 | 特異度 | PPV | F1 |", "|---|---|---|---|---|"]
            for r in m["decision_presence"]:
                if r["definition"] == "A":
                    L.append(f"| {r['疾病']} | {fmt(r['sens'])} | {fmt(r['spec'])} | {fmt(r['PPV'])} | {fmt(r['F1'])} |")
            L.append("")
        L += ["## 關鍵錯誤（原報告陽性、生成反抽為 absent）與漏寫（生成反抽為 unmentioned）", "",
              "| 疾病 | 原報告陽性 | 關鍵錯誤 | 關鍵錯誤率 | 漏寫 | 漏寫率 |", "|---|---|---|---|---|---|"]
        for r in m["critical"]:
            L.append(f"| {r['疾病']} | {r['ref_pos']} | {r['critical']} | {fmt(r['critical_rate'])} | {r['omitted']} | "
                     f"{fmt(r['omission_rate'])} |")
        L += ["", "## 屬性正確率（原報告與生成皆陽性的病例）", "",
              "| 疾病 | 屬性 | 皆陽性 | 參考有寫 | 生成有寫 | 正確率 | 生成有寫時正確率 | 差一級內／部分重疊 | 參考沒寫但生成寫了 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in m["attributes"]:
            L.append(f"| {r['疾病']} | {r['屬性']} | {r['both_pos']} | {r['ref_stated']} | {r['gen_stated']} | {fmt(r['acc'])} | "
                     f"{fmt(r['acc_if_stated'])} | {fmt(r['within'])} | {r['gen_only_stated']} |")
        L += ["", "正確率分母＝參考有寫該屬性的病例（生成沒寫算錯）。", "",
              "## 反抽與參考的 5 類狀態完全一致率", "", "| 疾病 | 一致率 |", "|---|---|"]
        for d in DISEASES:
            L.append(f"| {ZH[d]} | {fmt(m['status_agreement_5way'][d])} |")
        L += [f"| 全部（病例×疾病） | {fmt(m['status_agreement_5way_all'])} |", ""]
    s = m["style"]
    L += ["## 文字相似度（參考＝原 Findings）", "",
          f"- 配對 {s['n_pairs']} 例；平均字數 生成 {fmt(s['mean_words_gen'], 1)} / 原 Findings {fmt(s['mean_words_ref'], 1)}",
          f"- BLEU-1/2/3/4：{fmt(s['BLEU-1'])} / {fmt(s['BLEU-2'])} / {fmt(s['BLEU-3'])} / {fmt(s['BLEU-4'])}（corpus，小寫字詞）",
          f"- ROUGE-L（F1，逐例平均）：{fmt(s['ROUGE-L'])}"]
    if "alt" in s:
        t = s["alt"]
        L.append(f"- 另一欄位 `{t['field']}`：BLEU-4 {fmt(t['BLEU-4'])}、ROUGE-L {fmt(t['ROUGE-L'])}、平均字數 {fmt(t['mean_words_gen'], 1)}")
    if "BERTScore_F" in s:
        L.append(f"- BERTScore P/R/F：{fmt(s['BERTScore_P'])} / {fmt(s['BERTScore_R'])} / {fmt(s['BERTScore_F'])}")
    else:
        L.append(f"- BERTScore：略過（{s.get('BERTScore_skipped')}）")
    L.append("")
    Path(path).write_text("\n".join(L), encoding="utf-8")


def summarize(root, names, title="CT-RATE 報告生成基準評估（dev600）", out_file=""):
    M = {n: json.loads((root / n / "metrics.json").read_text()) for n in names}

    def pres(m, definition, d, mode="strict", key="presence"):
        for r in m.get(key, []):
            if r["definition"] == definition and r["mode"] == mode and r["disease"] == d:
                return r
        return {}

    hdr = "| 指標 | " + " | ".join(names) + " |"
    sep = "|---|" + "---|" * len(names)
    L = [f"# {title}", "", hdr, sep]
    rows = [("病例（反抽成功）", lambda m: str(m.get("qwen", {}).get("n_extracted_ok", "—")))]
    for definition in ("A", "B"):
        rows += [(f"macro F1（定義 {definition}，嚴格）", lambda m, D=definition: fmt(pres(m, D, "ALL_macro")["F1"])),
                 (f"micro F1（定義 {definition}，嚴格）", lambda m, D=definition: fmt(pres(m, D, "ALL_micro")["F1"])),
                 (f"macro 敏感度（定義 {definition}）", lambda m, D=definition: fmt(pres(m, D, "ALL_macro")["sens"])),
                 (f"macro 特異度（定義 {definition}）", lambda m, D=definition: fmt(pres(m, D, "ALL_macro")["spec"])),
                 (f"macro F1（定義 {definition}，寬鬆）",
                  lambda m, D=definition: fmt(pres(m, D, "ALL_macro", "lenient")["F1"]))]
    rows += [("分類器決策 macro F1（定義 A）",
              lambda m: fmt(pres(m, "A", "ALL_macro", key="decision_presence").get("F1")) if "decision_presence" in m else "—"),
             ("關鍵錯誤率（合計）", lambda m: fmt(m["critical"][-1]["critical_rate"])),
             ("漏寫率（合計）", lambda m: fmt(m["critical"][-1]["omission_rate"])),
             ("5 類狀態一致率", lambda m: fmt(m.get("status_agreement_5way_all"))),
             ("BLEU-1", lambda m: fmt(m["style"]["BLEU-1"])),
             ("BLEU-4", lambda m: fmt(m["style"]["BLEU-4"])),
             ("ROUGE-L", lambda m: fmt(m["style"]["ROUGE-L"])),
             ("平均字數（生成）", lambda m: fmt(m["style"]["mean_words_gen"], 1)),
             ("BLEU-4（含填充句 text_filler）", lambda m: fmt(m["style"]["alt"]["BLEU-4"]) if "alt" in m["style"] else "—"),
             ("ROUGE-L（含填充句 text_filler）", lambda m: fmt(m["style"]["alt"]["ROUGE-L"]) if "alt" in m["style"] else "—")]
    for title, f in rows:
        L.append(f"| {title} | " + " | ".join(f(M[n]) for n in names) + " |")
    for definition in ("A", "B"):
        L += ["", f"## 逐類 F1（{DEF_TITLE[definition]}，嚴格）", "",
              "| 疾病 | 陽性數 | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
        for d in DISEASES + ["ALL_macro"]:
            npos = pres(M[names[0]], definition, d).get("n_pos", "")
            L.append(f"| {ZH.get(d, '平均（macro）')} | {npos} | " +
                     " | ".join(fmt(pres(M[n], definition, d)["F1"]) for n in names) + " |")
    L += ["", "## 逐類 關鍵錯誤率／漏寫率", "", "| 疾病 | 陽性數 | " +
          " | ".join(f"{n} 關鍵錯誤 | {n} 漏寫" for n in names) + " |", "|---|---|" + "---|---|" * len(names)]
    for i, d in enumerate(DISEASES + ["ALL"]):
        r0 = M[names[0]]["critical"][i]
        L.append(f"| {r0['疾病']} | {r0['ref_pos']} | " + " | ".join(
            f"{fmt(M[n]['critical'][i]['critical_rate'])} | {fmt(M[n]['critical'][i]['omission_rate'])}" for n in names) + " |")
    L += ["", "## 屬性正確率（皆陽性且參考有寫；分母在括號）", "", "| 疾病 | 屬性 | " + " | ".join(names) + " |",
          "|---|---|" + "---|" * len(names)]
    for i, r0 in enumerate(M[names[0]]["attributes"]):
        L.append(f"| {r0['疾病']} | {r0['屬性']} | " + " | ".join(
            f"{fmt(M[n]['attributes'][i]['acc'])}（{M[n]['attributes'][i]['ref_stated']}）" for n in names) + " |")
    dst = Path(out_file) if out_file else root / "SUMMARY.md"
    dst.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()

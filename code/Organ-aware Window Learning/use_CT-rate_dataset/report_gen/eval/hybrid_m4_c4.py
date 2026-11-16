#!/usr/bin/env python3
"""Hybrid post-processing: method-4 generated text + method-1 1B decisions (c4: OWL+RADAR stack, Platt, t_f1 from
train OOF) forced to agree. No new Qwen calls here: the current per-finding status of each generated text and its v6
quotes come from the evaluate_ctrate.py Qwen cache (same cache key as the evaluation of the method-4 run).

  H1 (add only): c4 positive and the generated text re-extracted as absent / unmentioned -> add the method1_v2
     positive template sentence of that finding. If it was absent, the sentence(s) holding its absent quotes are deleted
     first (the new sentence goes where the first deleted one was), unless that sentence is quoted present / probable
     by another finding (then it is kept, and only the template sentence is added).
  H2 (add + delete) = H1, plus: c4 negative and the generated text re-extracted as present / probable -> delete the
     sentence(s) holding that finding's quotes. A sentence also quoted present / probable for another finding that c4
     calls positive is kept.
  uncertain re-extractions are left alone in both.
  H1u = H1, plus c4 positive with an uncertain re-extraction: the sentence(s) holding the uncertain quotes are deleted
     (same guard: kept when another finding quotes them present / probable), then the positive template is added.

Sentences = the tagged lines of the method-4 output (tags removed, duplicates dropped = m4_common.parse_output_text),
so " ".join(sentences) is the evaluated text. A quote is located by its character span in that text; every sentence
overlapping the span is "the sentence holding the quote". Quotes that cannot be found are counted, not guessed.
New template sentences without a deleted slot go right after the last generated sentence tagged (method-4 tag) with a
finding of the same region (mediastinum: material, calcifications, heart, pericardium, hiatal hernia, nodes; lung:
the rest); with no such sentence, at round(pos_mean * n_sentences) (pos_mean from the method-1 bank).

Outputs: <out>/H1.jsonl, <out>/H2.jsonl, <out>/H1u.jsonl ({case_id, text, edits}) and <out>/hybrid_stats.json. dev only.

usage (Spark):
  python3 code/eval/hybrid_m4_c4.py --gen out/m4/U_gt_owlradar/gen_dev600.jsonl \\
      --decisions out/method1_v2_owlstackcal/m1B_dev_owlstackcal.jsonl --bank out/method1_v2/m1_bank.json \\
      --cache out/eval/cache/qwen_extract_cache_v6.jsonl --out out/m4_hybrid/U_gt_owlradar_c4
"""
import argparse
import hashlib
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAG_RE = re.compile(r"^\s*\[([^\]]*)\]\s*(.*)$")
POS = {"present", "probable"}
NEG = {"absent", "unmentioned"}
# region of a finding in the CT-RATE findings order (mediastinum / heart / vessels first, then lungs and pleura);
# a new template sentence goes right after the last generated sentence tagged with a finding of the same region
MEDIASTINUM = {"medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
               "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy"}


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sentences_of(row):
    """-> (sentences, tags per sentence); duplicates dropped exactly like m4_common.parse_output_text."""
    src = row.get("raw")
    if not isinstance(src, str):
        raise SystemExit(f"{row['case_id']}: no raw tagged output")
    out, tags = [], []
    for line in src.splitlines():
        m = TAG_RE.match(line)
        s = (m.group(2) if m else line).strip()
        if s and s not in out:
            out.append(s)
            tags.append({t.strip() for t in m.group(1).split(",")} if m else set())
    assert " ".join(out) == row["text"], row["case_id"]
    return out, tags


def region(d):
    return "med" if d in MEDIASTINUM else "lung"


def spans(sents):
    out, pos = [], 0
    for s in sents:
        out.append((pos, pos + len(s)))
        pos += len(s) + 1
    return out


def holders(quote, text, sp):
    """indices of the sentences overlapping the first occurrence of quote in text (None if not found)."""
    q = (quote or "").strip()
    if not q:
        return None
    i = text.find(q)
    if i < 0:
        return None
    j = i + len(q)
    return [k for k, (a, b) in enumerate(sp) if a < j and i < b]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--decisions", required=True, help="m1B jsonl with {case_id, decisions: {d: pos|neg}}")
    ap.add_argument("--bank", required=True, help="method-1 m1_bank.json (positive template sentences)")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--d18-dir", default=str(HERE))
    ap.add_argument("--prompt-file", default="prompt_CT-rate_v6.md")
    ap.add_argument("--qwen-model-tag", default="Qwen3.8-27B-FP8")
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ev = load_mod("evaluate_ctrate", HERE / "evaluate_ctrate.py")
    d18 = ev.load_d18(a.d18_dir)
    pm, rm = ev.md5(Path(a.d18_dir) / a.prompt_file), ev.md5(Path(a.d18_dir) / "run_disease18.py")
    cache = ev.QwenCache(a.cache)
    D = ev.DISEASES
    bank = json.load(open(a.bank))["positive"]
    dec = {json.loads(l)["case_id"]: json.loads(l)["decisions"] for l in open(a.decisions) if l.strip()}
    rows = [json.loads(l) for l in open(a.gen) if l.strip()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    MODES = ("H1", "H2", "H1u")
    st = {h: Counter() for h in MODES}
    fo = {h: open(out / f"{h}.jsonl", "w") for h in MODES}
    missing = 0
    for r in rows:
        cid = r["case_id"]
        sents, tags = sentences_of(r)
        text = r["text"]
        key = hashlib.sha256(json.dumps([pm, rm, a.qwen_model_tag, a.max_tokens,
                                         d18.user_message(ev.report_of(text))]).encode()).hexdigest()
        hit = cache.get(key)
        if hit is None or not hit.get("parse_ok"):
            missing += 1
            for h in fo:
                fo[h].write(json.dumps({"case_id": cid, "text": text, "edits": ["no_cached_extraction"]}) + "\n")
            continue
        ans, dc = hit["answer"], dec[cid]
        sp = spans(sents)
        qpos = {}                                    # sentence index -> findings quoting it as present / probable
        for d in D:
            if ans[d]["status"] in POS:
                for q in ans[d]["quotes"]:
                    for k in holders(q, text, sp) or []:
                        qpos.setdefault(k, set()).add(d)

        for h in MODES:
            S = st[h]
            fix = NEG | {"uncertain"} if h == "H1u" else NEG       # statuses that get the template when c4 says pos
            replace = {"absent", "uncertain"} if h == "H1u" else {"absent"}   # their quoted sentence is deleted first
            delete, insert, edits = set(), [], []   # insert: (slot index or None, sentence)
            for d in D:
                g = ans[d]["status"]
                if dc[d] == "pos" and g in fix:
                    S[f"add:{d}"] += 1
                    slot = None
                    if g in replace:
                        for q in ans[d]["quotes"]:
                            ks = holders(q, text, sp)
                            if ks is None:
                                S["quote_not_found"] += 1
                                continue
                            for k in ks:
                                if qpos.get(k, set()) - {d}:
                                    S["neg_sentence_kept_other_pos"] += 1
                                    continue
                                delete.add(k)
                                slot = k if slot is None else min(slot, k)
                        if slot is not None:
                            S[f"del_{g}:{d}"] += 1
                    s_new = bank[d]["sentence"]
                    if s_new in sents:
                        S["template_already_present"] += 1
                    else:
                        insert.append((slot, s_new, bank[d].get("pos_mean"), d))
                        edits.append(f"add {d}" + (" (replaced absent sentence)" if slot is not None else ""))
                elif h == "H2" and dc[d] == "neg" and g in POS:
                    S[f"del_pos_try:{d}"] += 1
                    done = False
                    for q in ans[d]["quotes"]:
                        ks = holders(q, text, sp)
                        if ks is None:
                            S["quote_not_found"] += 1
                            continue
                        for k in ks:
                            if {x for x in qpos.get(k, set()) - {d} if dc[x] == "pos"}:
                                S["pos_sentence_kept_other_c4pos"] += 1
                                continue
                            delete.add(k)
                            done = True
                    if done:
                        S[f"del_pos:{d}"] += 1
                        edits.append(f"delete {d}")
            # rebuild: slotted insertions replace the first deleted sentence; the rest by pos_mean
            n = len(sents)
            at = {}
            for slot, s_new, pmn, d in insert:
                if slot is None:
                    same = [i for i, t in enumerate(tags) if any(region(x) == region(d) for x in t if x in D)]
                    if same:
                        slot = max(same) + 1                       # right after the last same-region sentence
                        S["placed_after_same_region"] += 1
                    else:
                        slot = min(n, max(0, round((pmn if pmn is not None else 0.5) * n)))
                        S["placed_by_pos_mean"] += 1
                at.setdefault(slot, []).append(s_new)
            new = []
            for k in range(n + 1):
                new += at.get(k, [])
                if k < n and k not in delete:
                    new.append(sents[k])
            dedup = []
            for s in new:
                if s not in dedup:
                    dedup.append(s)
            S["cases"] += 1
            S["cases_changed"] += int(dedup != sents)
            S["sentences_deleted"] += len(delete)
            S["sentences_added"] += sum(len(v) for v in at.values())
            fo[h].write(json.dumps({"case_id": cid, "text": " ".join(dedup), "edits": edits}, ensure_ascii=False) + "\n")
    for f in fo.values():
        f.close()
    stats = {"missing_cached_extraction": missing, **{h: dict(sorted(c.items())) for h, c in st.items()},
             "gen": a.gen, "decisions": a.decisions, "bank": a.bank}
    (out / "hybrid_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps({"missing": missing, **{h: {k: v for k, v in c.items() if ":" not in k} for h, c in st.items()}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()

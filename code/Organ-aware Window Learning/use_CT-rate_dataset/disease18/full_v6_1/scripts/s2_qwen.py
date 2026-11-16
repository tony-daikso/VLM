#!/usr/bin/env python3
"""v6.1 step 2: targeted Qwen re-judgement of the candidates (one finding of one report per request).

  python s2_qwen.py --pool open|locked --cands work/<pool>_cands.jsonl --out work/<pool>_qwen.jsonl
                    [--ids-file sample.txt (text_id|finding keys)] [--url http://127.0.0.1:8003/v1] [--jobs 24] [--quiet]

Resumable (keys with a parse_ok line are skipped). Guided JSON, temperature 0, thinking off.
With --quiet (always used for the locked pool) only progress counts are printed.
"""
import argparse
import json
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import rejudge_prompt as RP

ap = argparse.ArgumentParser()
ap.add_argument("--pool", required=True, choices=["open", "locked"])
ap.add_argument("--cands", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ids-file")
ap.add_argument("--url", default="http://127.0.0.1:8003/v1")
ap.add_argument("--model", default="qwen")
ap.add_argument("--jobs", type=int, default=24)
ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
quiet = a.quiet or a.pool == "locked"

reports = json.load(open(f"work/{a.pool}_reports.json"))
cands = [json.loads(l) for l in open(a.cands)]
if a.ids_file:
    keep = set(l.strip() for l in open(a.ids_file) if l.strip())
    cands = [c for c in cands if f"{c['text_id']}|{c['finding']}" in keep]
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        try:
            j = json.loads(l)
        except Exception:
            continue
        if j.get("parse_ok"):
            done.add(f"{j['text_id']}|{j['finding']}")
todo = [c for c in cands if f"{c['text_id']}|{c['finding']}" not in done]
print(f"{len(todo)} to do, {len(done)} done", flush=True)


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def ask(c):
    rep = reports[c["text_id"]]["report"]
    b = RP.body(rep, c["finding"], c["mt_sentences"], model=a.model)
    req = urllib.request.Request(a.url.rstrip("/") + "/chat/completions", json.dumps(b).encode(),
                                 {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    raw = r["choices"][0]["message"]["content"]
    out = {**c, "parse_ok": False, "raw": raw, "finish": r["choices"][0]["finish_reason"]}
    try:
        ans = json.loads(raw)
        assert ans["status"] in RP.STATUSES
        out.update(parse_ok=True, status=ans["status"], lost_negation=ans["lost_negation"], quotes=ans["quotes"],
                   why=ans["why"], quotes_ok=all(norm(q) in norm(rep) for q in ans["quotes"] if q.strip()))
    except Exception:
        pass
    return out


lock, n, t0 = threading.Lock(), [0], time.time()


def one(c):
    try:
        o = ask(c)
    except Exception as e:
        if not quiet:
            print("FAILED", c["text_id"], c["finding"], str(e)[:200], flush=True)
        return
    with lock:
        with open(a.out, "a") as f:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
        n[0] += 1
        if n[0] % 50 == 0 or n[0] == len(todo):
            el = time.time() - t0
            print(f"[{time.strftime('%H:%M')}] {n[0]}/{len(todo)} {el / n[0]:.2f}s/req", flush=True)


with ThreadPoolExecutor(a.jobs) as ex:
    list(ex.map(one, todo))
print("finished", n[0], flush=True)

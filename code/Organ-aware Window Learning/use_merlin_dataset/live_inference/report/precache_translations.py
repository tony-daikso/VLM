#!/usr/bin/env python3
"""Pre-fill the translate.py cache with the distinct sentences of the Merlin VALIDATION generations (method-4 arms'
val_full.jsonl; test-split outputs are never read), so most live sentences are translated instantly.

Runs on Spark (nohup, under ~/Desktop/Tony/owl_live/precache/), talks to the existing Qwen vLLM at 127.0.0.1:8003
directly (transport local). The service is only called: never restarted or reconfigured.
Throttle: at most --workers (<= 2) requests in flight; before each request the vLLM /metrics gauges are read and the
request waits while num_requests_running + num_requests_waiting > --max-load (low-load only).
Same prompt / glossary / checks as live translation (translate.Qwen + translate.check); a batch whose answer is
malformed is retried sentence by sentence; sentences that still fail are listed in failed.json, not cached.

  make list (CT-rate):  python precache_translations.py --make-list sentences.json --gen <arm>/val_full.jsonl ...
  run (Spark):          nohup python precache_translations.py --list sentences.json --cache tr_cache.json \
                            > precache.log 2>&1 &
  status:               python precache_translations.py --list sentences.json --cache tr_cache.json --status
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import translate as trl  # noqa: E402

TAG = re.compile(r"^\s*\[([^\]]*)\]\s*(.*?)\s*$")


def make_list(gens, out):
    """distinct sentences of val generations, most frequent first (first file = priority arm)."""
    order, cnt, src = [], collections.Counter(), {}
    for g in gens:
        c = collections.Counter()
        for line in open(g):
            r = json.loads(line)
            if str(r.get("split", "val")) == "test" or "/test" in g:
                raise SystemExit(f"{g}: test split refused")
            for x in (r.get("raw") or "").split("\n"):
                m = TAG.match(x)
                if m and m.group(2).strip():
                    c[m.group(2).strip()] += 1
        for s, _ in c.most_common():
            if s not in src:
                order.append(s)
                src[s] = Path(g).parent.name
        cnt.update(c)
    rows = [{"en": s, "n": cnt[s], "arm": src[s]} for s in order]
    Path(out).write_text(json.dumps({"gens": gens, "n_distinct": len(rows), "n_occ": sum(cnt.values()),
                                     "sentences": rows}, ensure_ascii=False, indent=0))
    print(f"{len(rows)} distinct sentences, {sum(cnt.values())} occurrences -> {out}")


def load_now(endpoint):
    try:
        txt = urllib.request.urlopen(endpoint + "/metrics", timeout=10).read().decode()
    except OSError:
        return None
    v = 0.0
    for k in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
        m = re.search(rf"^{k}\{{[^}}]*\}} ([0-9.]+)$", txt, re.M)
        v += float(m.group(1)) if m else 0
    return v


def coverage(lst, cache):
    rows = lst["sentences"]
    seed = json.loads((HERE / "tr_seed.json").read_text(encoding="utf-8"))["pairs"]
    have = lambda s: s in cache or s in seed  # noqa: E731
    out = {"distinct_cached": sum(have(r["en"]) for r in rows), "distinct": len(rows),
           "occ_cached": sum(r["n"] for r in rows if have(r["en"])), "occ": sum(r["n"] for r in rows)}
    by = collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        b = by[r["arm"]]
        b[0] += have(r["en"]); b[1] += 1; b[2] += r["n"] * have(r["en"]); b[3] += r["n"]
    out["pct_distinct"] = round(100 * out["distinct_cached"] / max(out["distinct"], 1), 1)
    out["pct_occ"] = round(100 * out["occ_cached"] / max(out["occ"], 1), 1)
    out["first_seen_arm"] = {k: v for k, v in by.items()}
    return out


def run(a):
    lst = json.loads(Path(a.list).read_text(encoding="utf-8"))
    cache_p = Path(a.cache)
    cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.is_file() else {}
    seed = json.loads((HERE / "tr_seed.json").read_text(encoding="utf-8"))["pairs"]
    examples = list(seed.items())[:12]
    todo = [r["en"] for r in lst["sentences"] if r["en"] not in cache and r["en"] not in seed]
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    q = trl.Qwen("local", a.endpoint, timeout=a.timeout)
    lock = threading.Lock()
    failed = {}
    stats = {"start": time.strftime("%F %T"), "batches": len(batches), "done": 0, "waits": 0, "calls": 0}
    print(f"[precache] {len(todo)} sentences to translate in {len(batches)} batches; workers {a.workers}, "
          f"max load {a.max_load}", flush=True)

    def save():
        tmp = cache_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
        os.replace(tmp, cache_p)
        Path(a.cache).with_name("failed.json").write_text(json.dumps(failed, ensure_ascii=False, indent=0))
        cov = coverage(lst, cache)
        Path(a.cache).with_name("coverage.json").write_text(json.dumps({**stats, **cov, "updated": time.strftime("%F %T")}, indent=1))
        return cov

    def gate():
        while True:
            ld = load_now(a.endpoint)
            if ld is not None and ld <= a.max_load:
                return ld
            with lock:
                stats["waits"] += 1
            time.sleep(a.wait_s)

    def worker(wid):
        while True:
            with lock:
                if not batches:
                    return
                b = batches.pop(0)
            ld = gate()
            res = None
            try:
                with lock:
                    stats["calls"] += 1
                res = q.translate(b, examples)
            except Exception as e:  # noqa: BLE001
                print(f"[w{wid}] batch error ({e!s:.120}) -> one by one", flush=True)
            got = {}
            for i, s in enumerate(b):
                z = res[i] if res else None
                if not trl.check(s, z):
                    gate()
                    try:
                        with lock:
                            stats["calls"] += 1
                        z = q.translate([s], examples)[0]
                    except Exception as e:  # noqa: BLE001
                        z = None
                        failed[s] = str(e)[:200]
                if trl.check(s, z):
                    got[s] = z
                    failed.pop(s, None)
                elif s not in failed:
                    failed[s] = f"check failed: {z!r:.120}"
            with lock:
                cache.update(got)
                stats["done"] += 1
                cov = save()
            print(f"[w{wid}] {time.strftime('%T')} load {ld:.0f} batch {stats['done']}/{stats['batches']} "
                  f"+{len(got)}/{len(b)} cached {cov['pct_distinct']}% distinct / {cov['pct_occ']}% occ", flush=True)

    th = [threading.Thread(target=worker, args=(i,)) for i in range(min(a.workers, 2))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    cov = save()
    print("[precache] finished", json.dumps(cov), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-list", default="")
    ap.add_argument("--gen", nargs="*", default=[])
    ap.add_argument("--list", default="")
    ap.add_argument("--cache", default="tr_cache.json")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8003")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--max-load", type=float, default=8, help="run only while vLLM running+waiting <= this")
    ap.add_argument("--wait-s", type=float, default=60)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.make_list:
        return make_list(a.gen, a.make_list)
    if a.status:
        lst = json.loads(Path(a.list).read_text(encoding="utf-8"))
        cache = json.loads(Path(a.cache).read_text(encoding="utf-8")) if Path(a.cache).is_file() else {}
        print(json.dumps(coverage(lst, cache), indent=1))
        return
    run(a)


if __name__ == "__main__":
    main()

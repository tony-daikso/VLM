"""H3: Qwen (vLLM, merlin-qwen-fp8 on :8003) re-reads CT-RATE train reports of fibrosis 'unmentioned'
negatives for any fibrosis / fibrotic-sequela description. stdlib only. temperature 0, thinking off.
Usage: python3 run_llm.py IN.jsonl OUT.jsonl [--limit N] [--workers W]
Resumable: volumes already in OUT are skipped."""
import json, sys, time, re, argparse, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

URL = "http://127.0.0.1:8003/v1/chat/completions"
TERMS = ["fibrosis_or_fibrotic_change", "sequela", "scar", "fibrotic_strand_or_band", "linear_or_band_like_opacity",
         "reticulation", "interstitial_change_or_ILA", "traction_bronchiectasis", "honeycombing",
         "architectural_distortion", "subpleural_changes"]
PROMPT_VERSION = "v2"
SYSTEM = open(__file__.rsplit("/", 1)[0] + "/prompt_v2.txt").read().strip()

def call(rec, max_tokens=500, tries=3):
    user = f"FINDINGS:\n{rec['findings']}\n\nIMPRESSION:\n{rec['impression']}"
    body = {"model": "qwen", "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "chat_template_kwargs": {"enable_thinking": False}}
    err = None
    for t in range(tries):
        try:
            req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                j = json.load(r)
            txt = j["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", txt, re.S)
            out = json.loads(m.group(0))
            assert out.get("category") in ("possible_fibrosis_miss", "weak_hint", "none")
            return dict(volume=rec["volume"], split=rec["split"], group=rec["group"], ok=True, **out,
                        usage=j.get("usage"))
        except Exception as e:
            err = repr(e)[:300]
            body["max_tokens"] = 900
    return dict(volume=rec["volume"], split=rec["split"], group=rec["group"], ok=False, error=err)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.inp)]
    done = set()
    try:
        for l in open(a.out):
            d = json.loads(l)
            if d.get("ok"): done.add(d["volume"])
    except FileNotFoundError:
        pass
    todo = [r for r in recs if r["volume"] not in done]
    if a.limit: todo = todo[:a.limit]
    print(f"total {len(recs)} done {len(done)} todo {len(todo)}", flush=True)
    t0 = time.time(); n = 0
    with open(a.out, "a") as f, ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(call, r) for r in todo]
        for fu in as_completed(futs):
            f.write(json.dumps(fu.result()) + "\n"); f.flush(); n += 1
            if n % 100 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"{n}/{len(todo)} {el:.0f}s {n/el:.2f} rep/s eta {(len(todo)-n)/(n/el)/60:.1f} min", flush=True)
    print("DONE", time.time() - t0, flush=True)

if __name__ == "__main__":
    main()

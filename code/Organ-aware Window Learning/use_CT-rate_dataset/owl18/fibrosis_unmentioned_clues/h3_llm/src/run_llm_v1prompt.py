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
SYSTEM = """You are a thoracic radiologist auditing chest CT report labels. You will read one CT report (findings + impression) and decide whether the LUNGS / lung parenchyma are described with any finding that could indicate pulmonary fibrosis or a fibrotic sequela.

Check these terms (synonyms and translation variants count; reports are machine-translated from Turkish):
- fibrosis_or_fibrotic_change: fibrosis, fibrotic changes/areas/foci, fibroatelectasis, post-radiation fibrosis
- sequela: sequela / sequelae / sequel changes in the lung (e.g. "sequelae changes", "sequela fibrotic")
- scar: scar / scarring / cicatricial change in the lung parenchyma
- fibrotic_strand_or_band: fibrotic strands, fibrous bands, fibrotic bands, parenchymal bands described as fibrotic
- linear_or_band_like_opacity: linear, band-like, strip, plate-like or reticulo-linear density/opacity NOT explicitly called fibrotic
- reticulation: reticulation, reticular pattern/opacities/densities
- interstitial_change_or_ILA: interstitial changes, interstitial thickening, interstitial lung abnormality/disease, UIP/NSIP pattern
- traction_bronchiectasis: traction bronchiectasis / bronchiolectasis
- honeycombing: honeycombing / honeycomb appearance
- architectural_distortion: architectural distortion / parenchymal distortion / volume loss with distortion
- subpleural_changes: subpleural changes/densities/thickening/opacities (nonspecific)

Rules:
- Only lung parenchyma counts. Ignore liver fibrosis, myocardial/breast/skin scars, surgical scars of the chest wall, pleural thickening alone, pleural plaques, emphysema, nodules, ground-glass alone, consolidation alone, simple atelectasis, interlobular septal thickening alone (treat septal thickening as a weak hint only if described as interstitial).
- status = "affirmed" if the report says it is present (even "minimal", "slight", "few", "possible", "compatible with"); "negated" if the report explicitly says it is absent.
- quote = the exact words from the report (verbatim, at most 30 words).
- List only terms that are mentioned (affirmed or negated); omit unmentioned terms.

Overall category (based only on AFFIRMED lung terms):
- "possible_fibrosis_miss": any clear fibrotic description: fibrosis/fibrotic change, sequela, scar, fibrotic strand/band, reticulation, interstitial change/ILA, traction bronchiectasis, honeycombing, architectural distortion.
- "weak_hint": none of the above, but only nonspecific hints such as linear/band-like opacity or subpleural changes.
- "none": nothing affirmed.

Answer with ONLY a JSON object, no other text:
{"terms": [{"term": "<one of the term keys>", "status": "affirmed|negated", "quote": "..."}], "category": "possible_fibrosis_miss|weak_hint|none", "reason": "<= 15 words"}"""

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

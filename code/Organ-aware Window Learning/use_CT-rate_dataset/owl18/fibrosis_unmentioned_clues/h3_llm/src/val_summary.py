import json, collections, sys
rs = [json.loads(l) for l in open(sys.argv[1])]
print(sorted(collections.Counter((r["group"], r.get("category", "FAIL")) for r in rs).items()))
for r in rs:
    bad = (r["group"].startswith("pos") and r.get("category") != "possible_fibrosis_miss") or \
          (r["group"].startswith("neg") and r.get("category") != "none")
    if bad:
        print(r["group"], r["volume"], r.get("category"), json.dumps(r.get("terms"))[:300])

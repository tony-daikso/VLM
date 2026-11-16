import json, collections, random, sys
sys.path.insert(0, "code")
from rg_common import FINDINGS, POS, ZH
seen=set(); c=collections.Counter(); tot=collections.Counter(); nos=collections.Counter()
for line in open("out/targets_train.jsonl"):
    r=json.loads(line)
    if r["text_id"] in seen: continue
    seen.add(r["text_id"])
    for d in FINDINGS:
        x=r["d"][d]
        if x["status"] in POS:
            tot[d]+=1
            parts={p for p,_ in x["sent"]}
            if parts=={"I"}: c[d]+=1
            if not parts: nos[d]+=1
print("finding | train positive texts | positive only in Impression | no mapped sentence")
for d in FINDINGS: print(f"{ZH[d]} | {tot[d]} | {c[d]/tot[d]:.3f} | {nos[d]/tot[d]:.3f}")
print("ALL", sum(tot.values()), round(sum(c.values())/sum(tot.values()),3), round(sum(nos.values())/sum(tot.values()),3))
# dev600: one volume per patient, seeded
rows=[json.loads(l) for l in open("out/targets_dev.jsonl")]
byp=collections.defaultdict(list)
for r in rows: byp[r["patient_id"]].append(r["volume"])
rng=random.Random(20261113)
pats=sorted(byp); rng.shuffle(pats)
ids=sorted(sorted(byp[p])[0] for p in pats[:600])
open("out/dev600_ids.txt","w").write("\n".join(ids)+"\n")
print("dev600", len(ids), "from", len(byp), "dev patients")

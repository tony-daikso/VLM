#!/usr/bin/env python3
"""Print Qwen re-judge results of the OPEN pool, train role only, for manual spot checks.
  python review_dump.py work/pilot_qwen.jsonl [n_start n_end]
Refuses any text that is not in the open pool with role train."""
import json, re, sys
import pandas as pd
ids = pd.read_csv("work/open_ids.csv"); role = dict(zip(ids.text_id, ids.role))
rep = json.load(open("work/open_reports.json"))
KW = {"lung_opacity": r"opacit|ground|frosted|infiltrat|consolid|density|densities|crazy|budd|tree|nodul|mosaic|haz|patch|pneumon",
      "consolidation": r"consolid|condolid|bronchogram|infiltrat|pneumon|density|densities",
      "lung_nodule": r"nodul|mass|granulom|consolid|lesion|metasta",
      "pleural_effusion": r"effusion|fluid|pleura", "pericardial_effusion": r"pericard|effusion",
      "lymphadenopathy": r"lymph|lap\b|node"}
rows = [json.loads(l) for l in open(sys.argv[1])]
rows = [r for r in rows if role.get(r["text_id"]) == "train"]
rows.sort(key=lambda r: (r["finding"], "+".join(r["reasons"])))
a, b = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, len(rows))
for i, r in enumerate(rows[a:b], a):
    t = rep[r["text_id"]]["report"]
    sents = [s.strip() for s in re.split(r"(?<=[.;])\s+|\n+", t) if s.strip()]
    hit = [s for s in sents if re.search(KW[r["finding"]], s, re.I)] if "mtneg" not in r["reasons"] else sents
    print(f"#{i} {r['text_id']} {r['finding']} {'+'.join(r['reasons'])}  v6={r['v6_status']} -> qwen={r.get('status')} "
          f"lostneg={r.get('lost_negation')}")
    print("  WHY:", r.get("why"))
    if r["mt_sentences"]:
        print("  FLAG:", r["mt_sentences"])
    print("  TEXT:", " / ".join(hit)[:1500])
    print()

#!/usr/bin/env python3
"""v6.1 step 3: apply the text-only cleaning (R3 calcification rule + targeted Qwen re-judgement) to v6.

  python s3_apply.py            (run on Spark from ~/Desktop/Tony/CT-rate/label_v6_1)

Inputs : in/full_v6_labels.csv, in/labels_disease18.csv, in/labels_disease18_status.csv, in/split.csv,
         work/{open,locked}_calc.jsonl, work/{open,locked}_qwen.jsonl
Outputs: out/full_v6_1_labels.csv          5-level status per text (same layout as full_v6_labels.csv)
         out/full_v6_1_labels_binary.csv   1 / 0 / empty (uncertain = masked)
         out/change_log.csv                one row per changed cell, OPEN pool only (train / dev / exclude texts)
         out/change_counts_locked.csv      LOCKED pool: totals only (cells, texts, Qwen requests)
         out/labels_disease18_v6_1.csv        owl18 per-scan file, 18 v6.1 binary columns + unchanged off_* columns
         out/labels_disease18_status_v6_1.csv owl18 per-scan 5-level status
         out/stats_train.csv               train (owl18 train texts) transition counts per finding and source
Rules applied, in order:
  1. R3 (s1_candidates.calc_rule): calcification `uncertain` -> `present` when the quote names a plaque /
     calcification at an in-scope site.
  2. Qwen re-judge (s2_qwen.py): the status replaces v6 for that cell when the answer parsed and its quotes are in
     the report (or the status is `unmentioned`); otherwise v6 is kept. For a rule-decided lost denial of an
     effusion / lymph-node template, a positive or uncertain Qwen answer whose only quotes are the lost-denial
     sentence itself is set to `absent` (mt_rule_override).
  3. v6 consistency rule: lung_opacity is at least as strong as consolidation (present > probable > uncertain);
     applied only to texts whose consolidation or lung_opacity cell was changed in 1-2.
Prints open-pool numbers; for the locked pool only totals.
"""
import json
import os
import re

import pandas as pd

F = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion",
     "coronary_artery_wall_calcification", "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis",
     "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela", "pleural_effusion", "mosaic_attenuation_pattern",
     "peribronchial_thickening", "consolidation", "bronchiectasis", "interlobular_septal_thickening"]
RANK = {"present": 0, "probable": 1, "uncertain": 2, "absent": 3, "unmentioned": 4}


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def binar(s):
    return "" if s == "uncertain" else str(int(s in ("present", "probable")))


os.makedirs("out", exist_ok=True)
v6 = pd.read_csv("in/full_v6_labels.csv")
assert list(v6.columns[2:]) == F
new = v6.copy().set_index("text_id")
ids = pd.read_csv("work/open_ids.csv")
role = dict(zip(ids.text_id, ids.role))
locked = set(l.strip() for l in open("work/locked_ids.txt") if l.strip())
assert not (locked & set(role)) and len(locked) + len(role) == len(v6)

changes = []  # (text_id, finding, old, new, source, note)
nreq = {"open": 0, "locked": 0}
for pool in ("open", "locked"):
    for l in open(f"work/{pool}_calc.jsonl"):
        r = json.loads(l)
        if r["new_status"] != r["v6_status"]:
            changes.append((r["text_id"], r["finding"], r["v6_status"], r["new_status"], r["rule"], ""))
    path = f"work/{pool}_qwen.jsonl"
    seen = {}
    for l in open(path):
        r = json.loads(l)
        if r.get("parse_ok"):
            seen[(r["text_id"], r["finding"])] = r  # last parse_ok line wins
    cands = [json.loads(l) for l in open(f"work/{pool}_cands.jsonl")]
    missing = [c for c in cands if (c["text_id"], c["finding"]) not in seen]
    if missing:
        raise SystemExit(f"{pool}: {len(missing)} candidates without a Qwen answer; rerun s2_qwen.py")
    nreq[pool] = len(cands)
    for c in cands:
        r = seen[(c["text_id"], c["finding"])]
        src = "qwen_" + "+".join(c["reasons"])
        if not (r["quotes_ok"] or r["status"] == "unmentioned"):
            continue  # v6 kept
        status = r["status"]
        # rule-decided lost denial of an effusion / lymph-node template: if Qwen still calls the finding
        # positive or uncertain and its only evidence is the lost-denial sentence itself, the denial wins.
        if c["mt_sentences"] and set(c.get("mt_templates", [])) & {"effusion_template", "pathological_lymph_node"} \
                and status in ("present", "probable", "uncertain") and r["quotes"] and \
                all(any(norm(q) in norm(m) or norm(m) in norm(q) for m in c["mt_sentences"]) for q in r["quotes"]):
            status = "absent"
            src += ">mt_rule_override"
        if status != c["v6_status"]:
            note = "" if pool == "locked" else f"lost_negation={r['lost_negation']}; {r['why'][:300]}"
            changes.append((c["text_id"], c["finding"], c["v6_status"], status, src, note))

for t, f, old, nw, src, note in changes:
    assert new.at[t, f] == old, (t, f)
    new.at[t, f] = nw
# consistency: lung_opacity >= consolidation
touched = {t for t, f, *_ in changes if f in ("lung_opacity", "consolidation")}
for t in touched:
    c, o = new.at[t, "consolidation"], new.at[t, "lung_opacity"]
    if RANK[c] <= RANK["uncertain"] and RANK[o] > RANK[c]:
        changes.append((t, "lung_opacity", o, c, "consistency_opacity_ge_consolidation", ""))
        new.at[t, "lung_opacity"] = c

new = new.reset_index()[v6.columns]
new.to_csv("out/full_v6_1_labels.csv", index=False)
b = new.copy()
for f in F:
    b[f] = b[f].map(binar)
b.to_csv("out/full_v6_1_labels_binary.csv", index=False)

# net change per cell (a cell may be touched twice: qwen then consistency)
net = {}
for t, f, old, nw, src, note in changes:
    if (t, f) in net:
        net[(t, f)] = (net[(t, f)][0], nw, net[(t, f)][2] + ">" + src, net[(t, f)][3])
    else:
        net[(t, f)] = (old, nw, src, note)
log = [dict(text_id=t, role=role[t], finding=f, v6_status=o, v6_1_status=n, v6_binary=binar(o),
            v6_1_binary=binar(n), source=s, note=note)
       for (t, f), (o, n, s, note) in net.items() if t in role and o != n]
pd.DataFrame(log).sort_values(["role", "finding", "source", "text_id"]).to_csv("out/change_log.csv", index=False)
lk = [(t, f) for (t, f), (o, n, s, _) in net.items() if t in locked and o != n]
pd.DataFrame([dict(pool="test_locked (official valid texts)", texts=len(locked), qwen_requests=nreq["locked"],
                   changed_cells=len(lk), changed_texts=len({t for t, _ in lk}))]).to_csv(
    "out/change_counts_locked.csv", index=False)

# owl18 per-scan files
st = pd.read_csv("in/labels_disease18_status.csv")
lab = pd.read_csv("in/labels_disease18.csv", dtype=str)
nidx = new.set_index("text_id")
bidx = b.set_index("text_id")
for f in F:
    st[f] = st.text_id.map(nidx[f])
    lab[f] = lab.text_id.map(bidx[f])
st.to_csv("out/labels_disease18_status_v6_1.csv", index=False)
lab.to_csv("out/labels_disease18_v6_1.csv", index=False)

# train stats (open pool, role train): text level and owl18 train-scan level
L = pd.DataFrame(log)
L["trans"] = L.v6_binary.replace("", "M") + "→" + L.v6_1_binary.replace("", "M")
tr = L[L.role == "train"]
split = pd.read_csv("in/split.csv")
nscan = split[split.split == "train"].groupby("text_id").size()
tr = tr.assign(scans=tr.text_id.map(nscan).fillna(0).astype(int))
g = tr.groupby(["finding", "source", "v6_status", "v6_1_status", "trans"]).agg(texts=("text_id", "size"),
                                                                              train_scans=("scans", "sum"))
g.reset_index().to_csv("out/stats_train.csv", index=False)
print("open-pool changed cells:", len(L), "| by role:", L.role.value_counts().to_dict())
print("train transitions (texts / scans):")
print(tr.groupby(["finding", "trans"]).agg(texts=("text_id", "size"), scans=("scans", "sum")).to_string())
print("dev changed cells:", int((L.role == "dev").sum()), "texts:", L[L.role == "dev"].text_id.nunique())
print("locked: qwen requests", nreq["locked"], "changed cells", len(lk), "changed texts", len({t for t, _ in lk}))

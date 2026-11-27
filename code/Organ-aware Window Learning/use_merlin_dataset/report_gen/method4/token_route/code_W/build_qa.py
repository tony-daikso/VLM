#!/usr/bin/env python3
"""Z arms: Qwen QA items -> training QA files (Z1 = held-out removed, Z2 = all + canonical held-out questions from the
train labels), val600 trained-attribute QA eval set, full-val held-out direct-question eval set, filter stats.

  python build_qa.py --raw data_Z/qa_raw.jsonl --labels data_Z/labels_d14_trval.jsonl --train data/train.jsonl \
      --val data/val.jsonl --val600 data/val600_ids.txt --out data_Z
Held-out attributes (never asked in Z1 training): 腹水出血性 ascites.hemorrhagic, 闌尾炎穿孔 appendicitis.perforated,
膽管擴張部位 biliary_ductal_dilation.site, 骨折部位－非椎體 fracture.sites (non-vertebral), 腸阻塞類型 bowel_obstruction.type.
An item is removed from Z1 when Qwen's flag OR any wording rule (question + answer + finding text) hits; the reason
list is kept per item (data_Z/qa_removed.jsonl). Test split: no test row exists in the inputs; refused anyway.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

POS = {"yes", "probably_yes"}
HO = ["ascites.hemorrhagic", "appendicitis.perforated", "biliary_ductal_dilation.site", "fracture.sites_nonvert",
      "bowel_obstruction.type"]
HO_ZH = {"ascites.hemorrhagic": "腹水出血性", "appendicitis.perforated": "闌尾炎穿孔",
         "biliary_ductal_dilation.site": "膽管擴張部位", "fracture.sites_nonvert": "骨折部位－非椎體",
         "bowel_obstruction.type": "腸阻塞類型"}
# fixed evaluation wording (also one of the Z2 training variants)
EVAL_Q = {"ascites.hemorrhagic": "Is the ascites hemorrhagic? Answer yes or no.",
          "appendicitis.perforated": "Is the appendicitis perforated? Answer yes or no.",
          "biliary_ductal_dilation.site": "Is the biliary ductal dilation intrahepatic, extrahepatic, or both?",
          "fracture.sites_nonvert": "Which bones are fractured?",
          "bowel_obstruction.type": "Is the bowel obstruction a small bowel obstruction, a large bowel obstruction, or both?"}
Z2_Q = {"ascites.hemorrhagic": [EVAL_Q["ascites.hemorrhagic"], "Does the free fluid look like blood?",
                                "Is there hemoperitoneum, or is the fluid simple?"],
        "appendicitis.perforated": [EVAL_Q["appendicitis.perforated"], "Is there perforation of the inflamed appendix?",
                                    "Is this perforated or non-perforated appendicitis?"],
        "biliary_ductal_dilation.site": [EVAL_Q["biliary_ductal_dilation.site"], "Where are the bile ducts dilated?",
                                         "Which part of the biliary tree is dilated?"],
        "fracture.sites_nonvert": [EVAL_Q["fracture.sites_nonvert"], "Where are the fractures?",
                                   "Which bones show a fracture?"],
        "bowel_obstruction.type": [EVAL_Q["bowel_obstruction.type"], "Which part of the bowel is obstructed?",
                                   "Is this a small or large bowel obstruction?"]}
SITE_WORD = {"vertebra": "vertebra", "rib": "rib", "sacrum": "sacrum", "pelvis": "pelvis", "hip_femur": "hip/femur",
             "other": "other bone"}
NONVERT = ["rib", "sacrum", "pelvis", "hip_femur", "other"]


def z2_answer(key, v):
    if key in ("ascites.hemorrhagic", "appendicitis.perforated"):
        return "Yes." if v == "yes" else "No."
    if key == "biliary_ductal_dilation.site":
        return {"intrahepatic": "Intrahepatic.", "extrahepatic": "Extrahepatic.",
                "both": "Both intrahepatic and extrahepatic."}[v]
    if key == "bowel_obstruction.type":
        return {"SBO": "Small bowel obstruction.", "LBO": "Large bowel obstruction.", "both": "Both."}[v]
    if key == "fracture.sites_nonvert":
        return ", ".join(SITE_WORD[s] for s in v).capitalize() + "."
    raise KeyError(key)


def ref_value(ans, key):
    """labels answer -> stated reference value of a held-out attribute, or None (disease not positive / not stated)."""
    d, f = key.split(".")
    a = ans.get(d)
    if not a or a.get("category") not in POS:
        return None
    if key == "fracture.sites_nonvert":
        v = a.get("detail", {}).get("sites")
        if not isinstance(v, list) or not v:
            return None
        nv = sorted(set(v) - {"vertebra"})
        return nv or None                       # eligible only when a non-vertebral site is named (as attr_table)
    v = a.get("detail", {}).get(f)
    if v in (None, "not_stated"):
        return None
    return v


# ------------------------------------------------------------------------------------------------- filter rules
FLUID = r"(ascit|free fluid|peritoneal fluid|pelvic fluid|fluid in the (abdomen|pelvis)|intraperitoneal fluid|" \
        r"perihepatic fluid|perisplenic fluid|paracolic|morison|hemoperiton|cul-de-sac fluid|free intraperitoneal fluid)"
FLUID_CHAR = r"(hemorrhag|blood|bloody|hemoperiton|hematocrit|high[- ]?densit|hyperdens|simple|complex|loculat|" \
             r"attenuat|densit|\bhu\b|exudat|transudat|proteinaceous|character|nature)"
APPX = r"(appendi|periappendic)"
APPX_COMP = r"(perforat|ruptur|abscess|phlegmon|complicat|extraluminal|walled[- ]off|free air|gangren)"
BIL = r"(biliar|bile duct|common duct|\bcbd\b|choledoch|hepatic duct|cholangi|ductal dilat|pneumobilia)"
BIL_SITE = r"(intrahepatic|extrahepatic|intra-hepatic|extra-hepatic|intra- and extra|intra and extra|central|" \
           r"peripheral|both lobes|left lobe|right lobe|common hepatic|distal|proximal)"
FX = r"(fractur|\bfx\b|compression deformit|wedge deformit|height loss|loss of height|wedging)"
NONVERT_BONE = r"(\bribs?\b|costal|pelvi|sacr|pubi|ramus|\brami\b|\bilia|ilium|ischi|acetabul|femur|femoral|\bhip|" \
               r"trochant|coccy|stern|scapul|clavic|humer|\bs[1-5]\b|iliac)"
VERT = r"(\b[tl]\d{1,2}\b|vertebra|spine|spinal|thoracic|lumbar|endplate|end plate|vertebral)"
BOWEL_OBS = r"(ileus|transition point|\bsbo\b|\blbo\b|volvulus|closed[- ]loop|small bowel feces|feculent|" \
            r"air-fluid level|pseudo-?obstruct)"
BOWEL_CTX = r"(bowel|colon|colonic|loop|jejun|ileum|ileal|cecum|cecal|duoden|small|large|sigmoid|rectum|gastric outlet|" \
            r"stomach|gastric|transition|enteric)"
NONBOWEL_OBS = r"(ureter|urinar|renal|kidney|biliar|bile|duct|ureteropelvic|\bupj\b|stone|calcul|bladder outlet|" \
               r"vascular|vein|venous|arter|aort|lymph|airway|bronch)"
DILAT = r"((dilat|distend|distension|distention|decompress|caliber)\w*)"


def reasons(it):
    t = " ".join([it["q"], it["a"], it.get("finding", ""), it.get("organ", "")]).lower()
    attr, flag = it["attr"], it.get("flag", "none")
    r = []
    # Qwen flag: honoured as a removal reason, except two over-flag patterns seen in the 200-report dev check
    # (11-26): ascites presence / amount / location items (not the held-out character) and vertebral-only fracture
    # items (the design keeps vertebral-level questions, as the X arms' --aux-fx-other neg)
    if flag == "ascites_character" and attr in ("presence", "size", "extent", "severity", "location", "count"):
        pass
    elif flag == "fracture_site" and re.search(VERT, t) and not re.search(NONVERT_BONE, t):
        pass
    elif flag != "none":
        r.append("qwen_flag:" + flag)
    # 腹水出血性
    if re.search(r"hemoperiton|hemorrhagic (ascit|fluid|free fluid)|intraperitoneal (hemorrhage|blood)", t):
        r.append("asc:hemo_word")
    if re.search(r"(intraperitoneal|intrapelvic|pelvic|peritoneal|intra-abdominal|abdominal|perihepatic|perisplenic|"
                 r"paracolic|retroperitoneal|mesenteric)\W+(\w+\W+){0,2}(hemorrhag|hematoma|blood)|"
                 r"(high|increased)[- ]density fluid|hyperdense fluid|hemorrhage in the (abdomen|pelvis)", t):
        r.append("asc:cavity_hemorrhage")
    if re.search(FLUID, t) and (re.search(FLUID_CHAR, t) or attr in ("character", "density", "type", "cause",
                                                                       "complication", "status", "other")):
        r.append("asc:fluid_character")
    # 闌尾炎穿孔
    if re.search(APPX, t):
        if re.search(APPX_COMP, t) or attr not in ("presence",) and not re.search(r"appendicolith|fecalith", t):
            r.append("app:appendix_non_presence")
    # 膽管擴張部位
    if re.search(BIL, t) and (re.search(BIL_SITE, t) or attr in ("location", "extent", "type", "level", "side")):
        r.append("bil:site")
    if re.search(r"intrahepatic|extrahepatic|intra-hepatic|extra-hepatic", t) and re.search(r"duct|biliar|dilat", t):
        r.append("bil:intra_extra_word")
    # 骨折部位－非椎體
    if re.search(FX, t):
        if re.search(NONVERT_BONE, t):
            r.append("fx:nonvertebral_bone")
        elif attr in ("location", "level", "extent", "side", "count") and not re.search(VERT, it["a"].lower()):
            r.append("fx:site_answer_not_vertebral")
        elif flag == "fracture_site" and not re.search(VERT, t):
            r.append("fx:flag_not_vertebral")
    # 腸阻塞類型
    if re.search(BOWEL_OBS, t):
        r.append("bo:obstruction_word")
    if re.search(r"obstruct", t) and re.search(BOWEL_CTX, t) and not re.search(NONBOWEL_OBS, t):
        r.append("bo:bowel_obstruction")
    if re.search(r"obstruct", t) and not re.search(NONBOWEL_OBS, t) and attr in ("type", "location", "level", "cause"):
        r.append("bo:obstruction_site")
    if re.search(DILAT, t) and re.search(r"(bowel|loop|colon|jejun|ileum|ileal|cecum|cecal|duoden|small intestin)", t) \
            and not re.search(r"(appendi|ureter|duct)", t):
        r.append("bo:bowel_dilation")
    if re.search(r"((colonic|bowel|small bowel|cecal|jejunal|ileal) (gas|air)|gas[- ]filled|air[- ]filled|fluid[- ]filled "
                 r"(bowel|loops?|cecum|colon|small)|gaseous distension)", t):
        r.append("bo:bowel_gas_fluid")
    return r


def ho_of(reason):
    return {"qwen_flag:ascites_character": "ascites.hemorrhagic", "qwen_flag:appendicitis_complication":
            "appendicitis.perforated", "qwen_flag:biliary_dilation_site": "biliary_ductal_dilation.site",
            "qwen_flag:fracture_site": "fracture.sites_nonvert", "qwen_flag:bowel_obstruction_type":
            "bowel_obstruction.type"}.get(reason, {"asc": "ascites.hemorrhagic", "app": "appendicitis.perforated",
                                                   "bil": "biliary_ductal_dilation.site", "fx": "fracture.sites_nonvert",
                                                   "bo": "bowel_obstruction.type"}.get(reason.split(":")[0]))


def norm_item(it):
    a = it["a"].strip()
    if a and a[-1] not in ".?!":
        a += "."
    return {"q": it["q"].strip(), "a": a[0].upper() + a[1:] if a else a, "attr": it["attr"], "organ": it["organ"],
            "finding": it["finding"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--val600", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--val600-per-case", type=int, default=3)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    out = Path(a.out)
    train_ids = [json.loads(l)["case_id"] for l in open(a.train)]
    val_ids = [json.loads(l)["case_id"] for l in open(a.val)]
    v600 = set(open(a.val600).read().split())
    tr_set = set(train_ids)
    labels = {}
    for l in open(a.labels):
        r = json.loads(l)
        if r["split"] not in ("train", "val"):
            raise SystemExit("test split is locked")
        labels[r["study_id"]] = r["answer"]
    raw = {}
    for l in open(a.raw):
        r = json.loads(l)
        if r["split"] not in ("train", "val"):
            raise SystemExit("test split is locked")
        raw[r["case_id"]] = r
    st = collections.Counter()
    by_reason, by_ho = collections.Counter(), collections.Counter()
    by_attr_z1, by_attr_all = collections.Counter(), collections.Counter()
    organ_attr = collections.Counter()
    z1, z2, removed, v600_eval = {}, {}, [], []
    for cid, r in raw.items():
        if r["split"] == "train" and cid not in tr_set:
            continue
        st[f"{r['split']}_cases"] += 1
        st[f"{r['split']}_ok"] += int(r["ok"])
        keep, drop = [], []
        for it in r["items"]:
            rs = reasons(it)
            n = norm_item(it)
            if rs:
                n["removed_by"] = rs
                drop.append(n)
            else:
                keep.append(n)
        if r["split"] == "train":
            st["train_items"] += len(keep) + len(drop)
            st["train_items_z1"] += len(keep)
            st["train_items_removed"] += len(drop)
            for n in keep:
                by_attr_z1[n["attr"]] += 1
                organ_attr[(n["organ"].lower(), n["attr"])] += 1
            for n in keep + drop:
                by_attr_all[n["attr"]] += 1
            for n in drop:
                for x in n["removed_by"]:
                    by_reason[x] += 1
                for h in sorted({ho_of(x) for x in n["removed_by"]} - {None}):
                    by_ho[h] += 1
                removed.append({"case_id": cid, **n})
            z1[cid] = [{"q": n["q"], "a": n["a"], "attr": n["attr"], "src": "qwen"} for n in keep]
            z2[cid] = [{"q": n["q"], "a": n["a"], "attr": n["attr"], "src": "qwen" if n in keep else "qwen_heldout"}
                       for n in keep + drop]
            # canonical held-out questions from the train labels (Z2 only; must-include)
            for key in HO:
                v = ref_value(labels.get(cid, {}), key)
                if v is None:
                    continue
                z2[cid].append({"q": rnd.choice(Z2_Q[key]), "a": z2_answer(key, v), "attr": key, "src": "label_heldout",
                                "must": 1})
                st[f"z2_canonical_{key}"] += 1
        elif cid in v600:
            pick = keep[:]
            rnd.shuffle(pick)
            for n in pick[:a.val600_per_case]:
                v600_eval.append({"case_id": cid, "q": n["q"], "a": n["a"], "attr": n["attr"], "organ": n["organ"]})
            st["val600_items_removed"] += len(drop)
    with open(out / "qa_train_Z1.jsonl", "w") as f:
        for cid in train_ids:
            if z1.get(cid):
                f.write(json.dumps({"case_id": cid, "items": z1[cid]}) + "\n")
    with open(out / "qa_train_Z2.jsonl", "w") as f:
        for cid in train_ids:
            if z2.get(cid):
                f.write(json.dumps({"case_id": cid, "items": z2[cid]}) + "\n")
    with open(out / "qa_removed_heldout.jsonl", "w") as f:
        for x in removed:
            f.write(json.dumps(x) + "\n")
    with open(out / "qa_val600_trained.jsonl", "w") as f:
        for x in v600_eval:
            f.write(json.dumps(x) + "\n")
    # held-out direct-question eval set: full val (5,055), cases whose reference states the attribute
    ho_rows, ho_n = [], collections.Counter()
    maj = {}
    for key in HO:
        c = collections.Counter()
        for cid in train_ids:
            v = ref_value(labels.get(cid, {}), key)
            if v is not None:
                c[json.dumps(v)] += 1
        maj[key] = {"value": json.loads(c.most_common(1)[0][0]), "train_dist": dict(c.most_common())}
    for cid in val_ids:
        for key in HO:
            v = ref_value(labels.get(cid, {}), key)
            if v is None:
                continue
            ho_rows.append({"case_id": cid, "key": key, "q": EVAL_Q[key], "ref": v})
            ho_n[key] += 1
    with open(out / "heldout_val_questions.jsonl", "w") as f:
        for x in ho_rows:
            f.write(json.dumps(x) + "\n")
    n_types = sum(1 for k, v in organ_attr.items() if v >= 50)
    stats = {"counts": dict(st), "removed_by_reason": dict(by_reason.most_common()),
             "removed_items_by_heldout_attr": {f"{k} {HO_ZH[k]}": v for k, v in by_ho.items()},
             "z1_items_by_attr_type": dict(by_attr_z1.most_common()), "all_items_by_attr_type": dict(by_attr_all.most_common()),
             "z1_organ_attr_types_ge50": n_types,
             "z1_top_organ_attr": [[f"{o}|{t}", n] for (o, t), n in organ_attr.most_common(60)],
             "z1_cases_with_qa": sum(1 for v in z1.values() if v), "z2_cases_with_qa": sum(1 for v in z2.values() if v),
             "z1_items_per_case_mean": st["train_items_z1"] / max(1, sum(1 for v in z1.values() if v)),
             "heldout_val_questions": {f"{k} {HO_ZH[k]}": ho_n[k] for k in HO}, "majority": maj,
             "val600_trained_items": len(v600_eval)}
    (out / "qa_build_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    # 200 random kept Z1 items for the manual leak check
    flat = [(cid, x) for cid, v in z1.items() for x in v]
    rnd.shuffle(flat)
    with open(out / "qa_z1_sample200.md", "w") as f:
        f.write("| # | attr | question | answer |\n|---|---|---|---|\n")
        for i, (cid, x) in enumerate(flat[:200]):
            f.write(f"| {i + 1} | {x['attr']} | {x['q']} | {x['a']} |\n")
    print(json.dumps(stats, indent=1, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()

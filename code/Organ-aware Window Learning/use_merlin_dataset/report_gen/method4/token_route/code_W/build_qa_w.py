#!/usr/bin/env python3
"""W arms (2026-11-26, "force the model to read the OWL embeddings"): one-epoch sample plan with answer-balanced QA.

  python build_qa_w.py --arm W1 --qa data_Z/qa_train_Z1.jsonl --labels data_Z/labels_d14_trval.jsonl \
      --train data/train.jsonl --val600 data/val600_ids.txt --out data_W
  python build_qa_w.py --arm W2 --qa data_Z/qa_train_Z2.jsonl ...

Output data_W/plan_<ARM>.jsonl: one line per training sample of the single W epoch
    {"case_id", "mode": "report"}                   report-only sample (Y2 / Z prompt, gt cue line with 30% dropout)
    {"case_id", "mode": "qa", "items": [{q, a, attr, src, tpl}]}   QA-only sample, NO cue line, 6-8 questions
Per-sample choice (the design's fallback for mixed sequences): every train case gets ONE main sample, report-only for a
random 50% and QA-only for the other 50%; minority answer values are oversampled with EXTRA QA-only samples (a case in
report mode that holds a minority value, or a second round for values with fewer cases than the target).

Balanced label templates (labels_d14_trval.jsonl, train split only):
  presence of the 14 cue diseases: Yes = yes / probably_yes; No = no / probably_no first, then not_mentioned (the
      design: non-mention of the 14 diseases counts as absent); unclear never asked. Per disease T = min(600,
      2 * minority count); each value gets T assignments (minority cases asked up to 2x).
      Wording: Yes -> 50% the case's own Qwen presence question on that disease (when it has one), else a template;
      No -> 50% a counterfactual wording = another train case's Qwen presence question on the same disease (no digits,
      <= 80 chars), else a template.
  categorical attributes (detail of a positive disease, value stated): T = min(400, max(2 * n_min, 100)) per value,
      value v gets min(T, 2 * n_v). W1: the 5 held-out attributes are never asked; W2: they are (EVAL wording variants
      of code_Z/build_qa.py, train labels only; Z2's own canonical items are replaced by these).
Filler: the case's Z1 / Z2 Qwen items (minus presence questions on the 14 diseases, now label-driven), at most 2 Qwen
presence items per sample, up to k = randint(6, 8) items per sample.
W1 leakage check: every W1 item goes through code_Z/build_qa.py reasons() (the Z1 held-out filter); flagged items are
dropped and counted (templates on bowel obstruction presence are dropped this way, as in Z1).
Also writes data_W/presence_val600_questions.jsonl (balanced 14-disease presence eval set on val600, template 0) and
data_W/plan_<ARM>_stats.json (aggregates only: answer distributions before / after, counts). Test split refused.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_qa import EVAL_Q, HO, POS, Z2_Q, ref_value, reasons, z2_answer  # noqa: E402

DIS = ["hepatic_steatosis", "surgically_absent_gallbladder", "splenomegaly", "hydronephrosis",
       "abdominal_aortic_aneurysm", "atherosclerosis", "osteopenia", "bowel_obstruction", "appendicitis",
       "ascites", "free_air", "gallstones", "biliary_ductal_dilation", "fracture"]
DIS_RE = {"hydronephrosis": r"hydronephros|hydroureteronephros|pelvicaliectasis|caliectasis",
          "free_air": r"free air|pneumoperitoneum|free intraperitoneal air|free intra-abdominal air",
          "bowel_obstruction": r"bowel obstruction|\bsbo\b|small-bowel obstruction",
          "abdominal_aortic_aneurysm": r"(aort\w*).{0,25}aneurysm|aneurysm.{0,25}aort|\baaa\b",
          "biliary_ductal_dilation": r"(biliary|bile duct|ductal|\bcbd\b|common duct).{0,25}dilat|dilat.{0,30}(biliary|bile duct|\bcbd\b)",
          "ascites": r"ascites", "appendicitis": r"appendicitis",
          "hepatic_steatosis": r"steatosis|fatty liver|fatty infiltration|hepatic fat",
          "osteopenia": r"osteopenia|osteoporosis|demineraliz",
          "fracture": r"fractur", "atherosclerosis": r"atherosclero",
          "splenomegaly": r"splenomegaly|enlarged spleen|spleen (is )?enlarged",
          "gallstones": r"gallstone|cholelithiasis",
          "surgically_absent_gallbladder": r"cholecystectomy|gallbladder.{0,20}(surgically absent|absent|removed)"}
TPL = {"hepatic_steatosis": ["Is there hepatic steatosis?", "Is there fatty infiltration of the liver?",
                             "Does the liver show steatosis?"],
       "surgically_absent_gallbladder": ["Is the gallbladder surgically absent?",
                                         "Has the patient had a cholecystectomy?", "Is the gallbladder removed?"],
       "splenomegaly": ["Is there splenomegaly?", "Is the spleen enlarged?"],
       "hydronephrosis": ["Is there hydronephrosis?", "Is there hydronephrosis in either kidney?"],
       "abdominal_aortic_aneurysm": ["Is there an abdominal aortic aneurysm?", "Is the abdominal aorta aneurysmal?"],
       "atherosclerosis": ["Is there atherosclerosis?", "Is there atherosclerotic calcification of the aorta?"],
       "osteopenia": ["Is there osteopenia?", "Is the bone density decreased?"],
       "bowel_obstruction": ["Is there a bowel obstruction?"],
       "appendicitis": ["Is there appendicitis?", "Is the appendix inflamed?"],
       "ascites": ["Is there ascites?", "Is there ascites in the abdomen or pelvis?"],
       "free_air": ["Is there free air?", "Is there pneumoperitoneum?"],
       "gallstones": ["Are there gallstones?", "Is there cholelithiasis?"],
       "biliary_ductal_dilation": ["Is there biliary ductal dilation?", "Are the bile ducts dilated?"],
       "fracture": ["Is there a fracture?", "Are there any fractures?"]}
# non-held-out categorical attributes: (key, attr type for reasons(), question variants, value -> answer)
YN = {"yes": "Yes.", "no": "No."}
GRADE = {"mild": "Mild.", "moderate": "Moderate.", "severe": "Severe."}
ATTR = {
    "hydronephrosis.grade": ("severity", ["How severe is the hydronephrosis?", "What is the grade of the hydronephrosis?"], GRADE),
    "hydronephrosis.side": ("side", ["Which side is the hydronephrosis on?", "Is the hydronephrosis left, right, or bilateral?"],
                            {"right": "Right.", "left": "Left.", "bilateral": "Bilateral."}),
    "fracture.vertebral_compression": ("type", ["Is there a vertebral compression fracture? Answer yes or no.",
                                                "Is any of the fractures a vertebral compression fracture?"], YN),
    "fracture.acute": ("status", ["Is the fracture acute or chronic?", "Are the fractures acute or old?"],
                       {"yes": "Acute.", "no": "Chronic.", "mixed": "Both acute and chronic fractures."}),
    "ascites.amount": ("size", ["How much ascites is there?", "What is the amount of ascites?"],
                       {"small": "Small.", "moderate": "Moderate.", "large": "Large."}),
    "hepatic_steatosis.grade": ("severity", ["How severe is the hepatic steatosis?", "What is the grade of the hepatic steatosis?"], GRADE),
    "gallstones.calcified": ("character", ["Are the gallstones calcified?", "Are the gallstones radiopaque?"], YN),
    "atherosclerosis.grade": ("severity", ["How severe is the atherosclerosis?", "What is the degree of atherosclerosis?"], GRADE),
    "free_air.postoperative": ("cause", ["Is the free air postoperative?", "Is the free air expected after surgery?"], YN),
    "appendicitis.appendicolith": ("presence", ["Is there an appendicolith?", "Is an appendicolith present?"], YN),
    "abdominal_aortic_aneurysm.repaired": ("status", ["Has the aortic aneurysm been repaired?",
                                                      "Is there an endograft or repair of the aneurysm?"], YN),
}
T_PRES, T_ATTR, OS_MAX = 600, 400, 2


def pos_neg(ans, d):
    c = (ans.get(d) or {}).get("category")
    if c in POS:
        return "yes"
    if c in ("no", "probably_no"):
        return "no_exp"
    if c == "not_mentioned":
        return "no_nm"
    return None


def attr_value(ans, key):
    if key in HO:
        v = ref_value(ans, key)
        return None if v is None else json.dumps(v)
    d, f = key.split(".")
    a = ans.get(d) or {}
    if a.get("category") not in POS:
        return None
    v = (a.get("detail") or {}).get(f)
    return v if v in ATTR[key][2] else None


def attr_answer(key, v):
    if key in HO:
        return z2_answer(key, json.loads(v))
    return ATTR[key][2][v]


def attr_questions(key):
    return Z2_Q[key] if key in HO else ATTR[key][1]


def leak(q, a, attr):
    return reasons({"q": q, "a": a, "attr": attr, "finding": "", "organ": "", "flag": "none"})


def yn_of(a):
    w = re.sub(r"[^a-z ]", " ", a.lower()).split()
    return w[0] if w and w[0] in ("yes", "no") else "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["W1", "W2"])
    ap.add_argument("--qa", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val600", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--qa-frac", type=float, default=0.5)
    ap.add_argument("--kmin", type=int, default=6)
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--max-qwen-pres-yes", type=int, default=1, help="Qwen presence items answered yes per sample")
    ap.add_argument("--max-qwen-pres-no", type=int, default=2, help="Qwen presence items answered no per sample")
    ap.add_argument("--t-pres", type=int, default=600)
    ap.add_argument("--t-attr", type=int, default=400)
    a = ap.parse_args()
    global T_PRES, T_ATTR
    T_PRES, T_ATTR = a.t_pres, a.t_attr
    rnd = random.Random(a.seed + (0 if a.arm == "W1" else 1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w1 = a.arm == "W1"
    train_ids = []
    for l in open(a.train):
        r = json.loads(l)
        if r["split"] != "train":
            raise SystemExit("train rows only")
        train_ids.append(r["case_id"])
    tr = set(train_ids)
    labels, val_labels = {}, {}
    for l in open(a.labels):
        r = json.loads(l)
        if r["split"] not in ("train", "val"):
            raise SystemExit("test split is locked")
        (labels if r["split"] == "train" else val_labels)[r["study_id"]] = r["answer"]
    qa = {}
    for l in open(a.qa):
        r = json.loads(l)
        if r["case_id"] in tr:
            qa[r["case_id"]] = r["items"]
    st = collections.Counter()

    # ---------------------------------------------------------------- "before": what the Z sampler sees per item
    before = collections.defaultdict(collections.Counter)
    for cid, items in qa.items():
        for it in items:
            if it["attr"] == "presence":
                before["presence_all"][yn_of(it["a"])] += 1
                ds = [d for d in DIS if re.search(DIS_RE[d], it["q"].lower())]
                if ds:
                    before["presence_cue14"][yn_of(it["a"])] += 1
            else:
                before["detail_all"]["n"] += 1
            if it.get("src") == "label_heldout":
                before["label:" + it["attr"]][it["a"]] += 1
    # Z sampler: must items always, else k ~ U{3..6} of the case's items -> expected per-epoch counts
    exp_before = collections.defaultdict(float)
    for cid, items in qa.items():
        must = [x for x in items if x.get("must")]
        rest = [x for x in items if not x.get("must")]
        k = 4.5
        f = min(1.0, max(0.0, (k - len(must)) / len(rest))) if rest else 0
        for it in must:
            exp_before[("must", it["attr"], it["a"])] += 2      # 2 epochs in Z
        for it in rest:
            g = "presence_cue14" if it["attr"] == "presence" and any(re.search(DIS_RE[d], it["q"].lower()) for d in DIS) \
                else "presence_other" if it["attr"] == "presence" else "detail"
            exp_before[(g, yn_of(it["a"]) if g.startswith("presence") else "-")] += 2 * f

    # ---------------------------------------------------------------- mode assignment
    cases = train_ids[:]
    rnd.shuffle(cases)
    n_qa = int(round(len(cases) * a.qa_frac))
    qa_cases, rep_cases = set(cases[:n_qa]), set(cases[n_qa:])

    # ---------------------------------------------------------------- wording pools
    own_pres = collections.defaultdict(list)            # (case, disease) -> own Qwen presence questions answered yes
    cf_pool = collections.defaultdict(list)             # disease -> other cases' Qwen presence questions
    filler = {}
    for cid, items in qa.items():
        fl = []
        for it in items:
            if it.get("src") == "label_heldout":
                continue                                # Z2 canonical held-out items: replaced by balanced templates
            ql = it["q"].lower()
            ds = [d for d in DIS if re.search(DIS_RE[d], ql)] if it["attr"] == "presence" else []
            if ds:
                if len(ds) == 1:
                    d = ds[0]
                    if yn_of(it["a"]) == "yes":
                        own_pres[(cid, d)].append(it["q"])
                    if len(it["q"]) <= 80 and not re.search(r"\d", it["q"]) and not re.search(r"\bno\b|without", ql):
                        cf_pool[d].append((cid, it["q"]))
                continue                                # presence on the 14 diseases: label-driven now
            fl.append(it)
        filler[cid] = fl

    # ---------------------------------------------------------------- balanced assignments
    assign = collections.defaultdict(list)              # (case, round) -> items
    after = collections.defaultdict(collections.Counter)
    dropped_leak = collections.Counter()
    plan_stats = {}

    def pick(cands, t):
        """t assignments over cands: QA-mode cases first, then report-mode cases, then a second round (<= OS_MAX)."""
        c1 = [c for c in cands if c in qa_cases]
        c2 = [c for c in cands if c in rep_cases]
        rnd.shuffle(c1)
        rnd.shuffle(c2)
        order = c1 + c2
        outp = [(c, 0) for c in order[:t]]
        r = 1
        while len(outp) < t and r < OS_MAX:
            more = order[:]
            rnd.shuffle(more)
            outp += [(c, r) for c in more[:t - len(outp)]]
            r += 1
        return outp

    def add(c, r, item, tag):
        if w1:
            rs = leak(item["q"], item["a"], item["attr"])
            if rs:
                dropped_leak[tag] += 1
                return
        assign[(c, r)].append(item)
        after[tag][item["a"]] += 1

    for d in DIS:
        g = collections.defaultdict(list)
        for c in train_ids:
            v = pos_neg(labels.get(c, {}), d)
            if v:
                g[v].append(c)
        n_pos, n_neg = len(g["yes"]), len(g["no_exp"]) + len(g["no_nm"])
        t = min(T_PRES, 2 * min(n_pos, n_neg))
        yes = pick(g["yes"], t)
        # No: explicit negatives first; not-mentioned only when explicit ones run short
        neg_exp = pick(g["no_exp"], min(t, len(g["no_exp"])))
        neg = neg_exp + (pick(g["no_nm"], t - len(neg_exp)) if len(neg_exp) < t else [])
        pool = cf_pool[d]
        n_cf = 0
        for c, r in yes:
            own = own_pres.get((c, d))
            q = rnd.choice(own) if own and rnd.random() < 0.5 else rnd.choice(TPL[d])
            add(c, r, {"q": q, "a": "Yes.", "attr": "presence", "src": "label_pres", "tpl": f"pres:{d}"}, f"pres:{d}")
        for c, r in neg:
            q = None
            if pool and rnd.random() < 0.5:
                for _ in range(5):
                    oc, oq = rnd.choice(pool)
                    if oc != c:
                        q, n_cf = oq, n_cf + 1
                        break
            q = q or rnd.choice(TPL[d])
            add(c, r, {"q": q, "a": "No.", "attr": "presence", "src": "label_pres_neg", "tpl": f"pres:{d}"}, f"pres:{d}")
        plan_stats[f"pres:{d}"] = {"train_pos": n_pos, "train_neg_explicit": len(g["no_exp"]),
                                   "train_neg_not_mentioned": len(g["no_nm"]), "T": t, "yes": len(yes), "no": len(neg),
                                   "no_from_not_mentioned": len(neg) - len(neg_exp), "no_counterfactual_wording": n_cf,
                                   "cf_pool": len(pool)}
    keys = list(ATTR) + ([] if w1 else HO)
    for key in keys:
        g = collections.defaultdict(list)
        for c in train_ids:
            v = attr_value(labels.get(c, {}), key)
            if v is not None:
                g[v].append(c)
        if not g:
            continue
        n_min = min(len(v) for v in g.values())
        T = min(T_ATTR, max(2 * n_min, 100))
        attr_type = key if key in HO else ATTR[key][0]
        tv = {}
        for v, cs in g.items():
            tv[v] = min(T, OS_MAX * len(cs))
            for c, r in pick(cs, tv[v]):
                ans = attr_answer(key, v)
                add(c, r, {"q": rnd.choice(attr_questions(key)), "a": ans, "attr": attr_type, "src": "label_attr",
                           "tpl": f"attr:{key}"}, f"attr:{key}")
        plan_stats[f"attr:{key}"] = {"train_counts": {v: len(cs) for v, cs in g.items()}, "T": T, "targets": tv}

    # ---------------------------------------------------------------- group into samples
    plan = [{"case_id": c, "mode": "report"} for c in train_ids if c in rep_cases]
    n_extra = n_split = 0
    after_all = collections.Counter()
    by_case = collections.defaultdict(dict)
    for (c, r), items in assign.items():
        by_case[c][r] = items
    for c in train_ids:
        groups = []
        r0 = by_case[c].get(0, [])
        if c in qa_cases or r0:
            groups.append(r0)
            if c not in qa_cases:
                n_extra += 1
        for r in sorted(k for k in by_case[c] if k > 0):
            groups.append(by_case[c][r])
            n_extra += 1
        for items in groups:
            items = items[:]
            rnd.shuffle(items)
            chunks = [items[i:i + a.kmax] for i in range(0, len(items), a.kmax)] or [[]]
            n_split += len(chunks) - 1
            n_extra += len(chunks) - 1
            for ch in chunks:
                k = rnd.randint(a.kmin, a.kmax)
                fl = filler.get(c, [])[:]
                rnd.shuffle(fl)
                fl.sort(key=lambda it: 0 if it["attr"] == "presence" and yn_of(it["a"]) == "no" else 1)   # stated absences first
                npres = collections.Counter()
                seen = {x["q"] for x in ch}
                for it in fl:
                    if len(ch) >= k:
                        break
                    if it["q"] in seen:
                        continue
                    if it["attr"] == "presence":
                        yn = yn_of(it["a"])
                        if npres[yn] >= (a.max_qwen_pres_no if yn == "no" else a.max_qwen_pres_yes):
                            continue
                        npres[yn] += 1
                    if w1 and leak(it["q"], it["a"], it["attr"]):
                        dropped_leak["filler"] += 1
                        continue
                    ch.append({"q": it["q"], "a": it["a"], "attr": it["attr"], "src": it.get("src", "qwen"), "tpl": "qwen"})
                    seen.add(it["q"])
                if not ch:
                    continue
                rnd.shuffle(ch)
                plan.append({"case_id": c, "mode": "qa", "items": ch})
                for it in ch:
                    after_all[(it["src"], it["attr"] == "presence", yn_of(it["a"]) if it["attr"] == "presence" or it["a"] in ("Yes.", "No.") else "-")] += 1
    rnd.shuffle(plan)
    with open(out / f"plan_{a.arm}.jsonl", "w") as f:
        for p in plan:
            f.write(json.dumps(p) + "\n")
    n_q = sum(len(p["items"]) for p in plan if p["mode"] == "qa")
    n_qs = sum(1 for p in plan if p["mode"] == "qa")
    # final W1 leak re-check on the written plan
    leak_final = sum(1 for p in plan if p["mode"] == "qa" for it in p["items"] if leak(it["q"], it["a"], it["attr"])) if w1 else None
    ho_keys = [x for x in after if x.split(":", 1)[1] in HO]
    yn_tot = collections.Counter()
    for (src, pres, yn), n in after_all.items():
        if yn in ("yes", "no"):
            yn_tot[yn] += n
    stats = {"arm": a.arm, "args": vars(a), "samples": len(plan), "report_samples": len(plan) - n_qs, "qa_samples": n_qs,
             "qa_extra_samples": n_extra, "qa_split_chunks": n_split, "qa_items": n_q,
             "qa_items_per_sample": n_q / max(1, n_qs), "steps_at_16": len(plan) // 16,
             "label_items_by_template": {k: dict(v) for k, v in sorted(after.items())},
             "items_by_src_presence_yn": {f"{s}|{'presence' if p else 'other'}|{y}": n for (s, p, y), n in sorted(after_all.items())},
             "yes_no_total_after": dict(yn_tot),
             "before_item_counts": {k: dict(v) for k, v in before.items()},
             "before_expected_per_epoch": {"|".join(map(str, k)): round(v) for k, v in sorted(exp_before.items())},
             "template_stats": plan_stats, "w1_dropped_by_heldout_filter": dict(dropped_leak),
             "w1_heldout_leak_final_check": leak_final, "heldout_templates_in_plan": ho_keys,
             "cf_pool_sizes": {d: len(v) for d, v in cf_pool.items()}}
    (out / f"plan_{a.arm}_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    # ---------------------------------------------------------------- val600 balanced presence eval set
    v600 = open(a.val600).read().split()
    vp = out / "presence_val600_questions.jsonl"
    if not vp.exists():
        rv = random.Random(a.seed)
        rows = []
        for d in DIS:
            g = collections.defaultdict(list)
            for c in v600:
                v = pos_neg(val_labels.get(c, {}), d)
                if v:
                    g["yes" if v == "yes" else "no_exp" if v == "no_exp" else "no_nm"].append(c)
            pos = g["yes"][:]
            rv.shuffle(pos)
            pos = pos[:60]
            neg = g["no_exp"][:]
            rv.shuffle(neg)
            if len(neg) < len(pos):
                nm = g["no_nm"][:]
                rv.shuffle(nm)
                neg += nm
            neg = neg[:len(pos)]
            rows += [{"case_id": c, "key": d, "q": TPL[d][0], "ref": "yes"} for c in pos]
            rows += [{"case_id": c, "key": d, "q": TPL[d][0], "ref": "no"} for c in neg]
        with open(vp, "w") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")
        print(f"[presence_val600] {len(rows)} questions", flush=True)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("template_stats",)}, indent=1, ensure_ascii=False)[:5000])


if __name__ == "__main__":
    main()

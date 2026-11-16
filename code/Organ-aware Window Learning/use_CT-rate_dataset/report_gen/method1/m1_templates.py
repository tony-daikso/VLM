#!/usr/bin/env python3
"""CT-RATE method 1 (template baseline) draft: sentence bank picked automatically from TRAIN sentences, provisional
thresholds from TRAIN OOF scores, and dev drafts (oracle = v6 dev labels; 1B = classifier decisions). No Qwen.

Inputs : <prep out>/sent_index_train.jsonl, bank_stats.json, targets_dev.jsonl (build_targets.py);
         <src>/labels_disease18.csv (owl18 v6 binary labels, blank = masked), <src>/radar_organ_gate_{oof,dev}_scores.csv
Bank (train only):
  positive[d] = most frequent train findings sentence cited by d alone as present/probable (no other finding cites it),
                no digits / comparison / '?' / side or lobe words (method 1 cannot know them), no POS_AVOID words
                (fibrotic: reticulonodular / density, read as opacity by the v6 re-extraction); < MIN_POS uses -> generic
  negative    = train findings sentences cited only as `absent`; denial set = findings citing it as absent in >= 20 %
                of its absent citations (conservative); kept when seen >= MIN_NEG times
  silent[d]   = explicit-negative rate absent / (absent + unmentioned) < SILENT_RATE -> no negative sentence for d
  filler      = frequent train findings sentences that none of the 18 findings cites (style skeleton; optional)
Assembly: positives -> their sentence; non-silent negatives -> greedy cover with negative sentences whose whole denial
set is negative in this case (most newly covered findings, then frequency), generic sentence when nothing fits;
uncertain / masked findings -> nothing. Lines ordered by the mean relative position of the sentence in train findings.
Thresholds (provisional, organ_gate linear probe OOF; rank-based, so a later Platt calibration does not change them):
  t_neg (train OOF sensitivity >= .95), t_pos (specificity >= .95), t_f1 (F1-optimal). Labels: v6 binary, masked out.
Outputs (--out): m1_bank.json, m1_bank.md, thresholds_provisional.csv, dev_classifier_reference.csv,
  oracle_dev.jsonl, m1B_dev_organgate.jsonl ({case_id, findings, text, text_filler, decisions}), samples_dev.md
test_locked is never read.
"""
import argparse
import collections
import csv
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prep"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rg_common import FINDINGS, POS, ZH  # noqa: E402

MIN_POS, MIN_NEG, SILENT_RATE, DENY_SHARE = 20, 20, 0.20, 0.20
BAD = re.compile(r"\d|\?|compar|previous|prior\b|stable|unchanged|regress|progress|\bnew\b|newly|control|follow|"
                 r"current examination|present examination|\bsuggest|consider|differential|recommend", re.I)
SIDE = re.compile(r"\bleft\b|\bright\b|\blobe|segment|lingul|apical|basal|\bupper\b|\blower\b|\bmiddle\b|"
                  r"anterior|posterior|lateral|medial|superior|inferior", re.I)
# words a positive template must not carry for a finding, because the v6 re-extraction reads them as another finding.
# 11-14: the fibrotic sentence "...Reticulonodular sequela fibrotic density increases..." next to a nodule sentence was
# re-extracted as lung_opacity (35 / 600 oracle dev600 false positives); with this rule the bank picks
# "There are minimal pleuroparenchymal sequelae changes in both lung apexes." (checked on those 35 + 25 cases: 0 FP).
POS_AVOID = {"pulmonary_fibrotic_sequela": re.compile(r"reticulonodular|densit", re.I)}
GENERIC_POS = {"medical_material": "Medical material is observed.", "arterial_wall_calcification":
               "Atherosclerotic calcifications are observed in the aorta.", "cardiomegaly": "Cardiomegaly.",
               "pericardial_effusion": "Pericardial effusion is observed.",
               "coronary_artery_wall_calcification": "Calcific atherosclerotic changes in the coronary arteries.",
               "hiatal_hernia": "Hiatal hernia.", "lymphadenopathy": "Mediastinal lymphadenopathy.",
               "emphysema": "Emphysematous changes in both lungs.", "atelectasis": "Atelectasis in both lungs.",
               "lung_nodule": "Nodules in both lungs.", "lung_opacity": "Ground glass opacities in both lungs.",
               "pulmonary_fibrotic_sequela": "Fibrotic sequelae in both lungs.",
               "pleural_effusion": "Bilateral pleural effusion.", "mosaic_attenuation_pattern": "Mosaic attenuation pattern.",
               "peribronchial_thickening": "Peribronchial thickening in both lungs.",
               "consolidation": "Consolidation in both lungs.", "bronchiectasis": "Bronchiectasis in both lungs.",
               "interlobular_septal_thickening": "Interlobular septal thickening in both lungs."}
GENERIC_NEG = {d: f"No {ZH_EN} was detected." for d, ZH_EN in
               [(d, d.replace("_", " ")) for d in FINDINGS]}


def build_bank(sidx, stats):
    silent = {d: stats["per_finding"][d]["explicit_negative_rate"] < SILENT_RATE for d in FINDINGS}
    pos_c = {d: [] for d in FINDINGS}
    neg, filler = [], []
    for e in sidx:
        s = e["surface"]
        absent_n = collections.Counter()
        n_abs_only = 0
        for c, n in e["cites"].items():
            items = c.split("|")
            if len(items) == 1:
                d, st = items[0].split(":")
                if st in POS and not BAD.search(s) and not SIDE.search(s) and \
                        not (d in POS_AVOID and POS_AVOID[d].search(s)):
                    pos_c[d].append((n, s, e["pos_mean"]))
            if all(x.endswith(":absent") for x in items):
                n_abs_only += n
                for x in items:
                    absent_n[x.split(":")[0]] += n
        if n_abs_only >= MIN_NEG and not BAD.search(s):
            deny = sorted(d for d, n in absent_n.items() if n >= DENY_SHARE * n_abs_only)
            # never use a sentence that some reports quote for a positive / uncertain status
            other = sum(n for c, n in e["cites"].items() if not all(x.endswith(":absent") for x in c.split("|")))
            if deny and other <= 0.05 * n_abs_only:
                neg.append({"sentence": s, "deny": deny, "n": n_abs_only, "pos_mean": e["pos_mean"]})
        if e["n"] >= 2000 and e["uncited"] >= 0.98 * e["n"] and not BAD.search(s):
            filler.append({"sentence": s, "n": e["n"], "pos_mean": e["pos_mean"]})
    pos = {}
    for d in FINDINGS:
        c = sorted(pos_c[d], reverse=True)
        if c and c[0][0] >= MIN_POS:
            pos[d] = {"sentence": c[0][1], "n": c[0][0], "pos_mean": c[0][2], "alt": [x[1] for x in c[1:4]]}
        else:
            pos[d] = {"sentence": GENERIC_POS[d], "n": 0, "pos_mean": None, "alt": [x[1] for x in c[:3]]}
    neg.sort(key=lambda x: -x["n"])
    filler = sorted(filler, key=lambda x: -x["n"])[:12]
    # default position of a finding = mean position of its negative / positive sentences (for generic sentences)
    dpos = {}
    for d in FINDINGS:
        ps = [x["pos_mean"] for x in neg if d in x["deny"]][:5] + ([pos[d]["pos_mean"]] if pos[d]["pos_mean"] else [])
        dpos[d] = sum(ps) / len(ps) if ps else 0.5
    return {"silent": silent, "positive": pos, "negative": neg, "filler": filler, "finding_pos": dpos,
            "params": {"MIN_POS": MIN_POS, "MIN_NEG": MIN_NEG, "SILENT_RATE": SILENT_RATE, "DENY_SHARE": DENY_SHARE}}


def assemble(bank, pos_set, neg_set):
    """pos_set / neg_set: findings decided positive / negative (others: no sentence) -> (findings dict, lines)."""
    lines = []                                   # (position, sentence, findings)
    for d in FINDINGS:
        if d in pos_set:
            p = bank["positive"][d]
            lines.append((p["pos_mean"] if p["pos_mean"] is not None else bank["finding_pos"][d], p["sentence"], [d]))
    todo = {d for d in neg_set if not bank["silent"][d]}
    while todo:
        best = None
        for c in bank["negative"]:
            dd = set(c["deny"])
            if not dd <= neg_set or not dd & todo:
                continue
            k = (len(dd & todo), c["n"])
            if best is None or k > best[0]:
                best = (k, c)
        if best is None:
            break
        c = best[1]
        lines.append((c["pos_mean"], c["sentence"], sorted(set(c["deny"]) & neg_set, key=FINDINGS.index)))
        todo -= set(c["deny"])
    for d in sorted(todo, key=FINDINGS.index):
        lines.append((bank["finding_pos"][d], GENERIC_NEG[d], [d]))
    lines.sort(key=lambda x: x[0])
    findings = {}
    for _, s, ds in lines:
        for d in ds:
            findings[d] = (findings.get(d, "") + " " + s).strip()
    return findings, lines


def render(lines, filler=None):
    allx = list(lines) + [(f["pos_mean"], f["sentence"], []) for f in (filler or [])]
    allx.sort(key=lambda x: x[0])
    out = []
    for _, s, _ in allx:
        if s not in out:
            out.append(s)
    return " ".join(out)


def pick(s, y, sens=0.95, spec=0.95):
    pos = sorted(v for v, t in zip(s, y) if t == 1)
    neg = sorted((v for v, t in zip(s, y) if t == 0), reverse=True)
    t_neg = pos[int((1 - sens) * len(pos))]
    t_pos = neg[int((1 - spec) * len(neg))]
    o = sorted(zip(s, y), key=lambda x: -x[0])
    P = sum(y)
    tp = fp = 0
    best = (-1, None)
    for v, t in o:
        tp += t
        fp += 1 - t
        f1 = 2 * tp / (tp + fp + P)
        if f1 > best[0]:
            best = (f1, v)
    return t_neg, t_pos, best[1], best[0]


def prf(pred, y):
    tp = sum(1 for p, t in zip(pred, y) if p and t)
    fp = sum(1 for p, t in zip(pred, y) if p and not t)
    fn = sum(1 for p, t in zip(pred, y) if not p and t)
    tn = len(y) - tp - fp - fn
    return {"n": len(y), "n_pos": tp + fn, "sens": tp / max(tp + fn, 1), "spec": tn / max(tn + fp, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True, help="build_targets.py output dir")
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--oof-scores", default="", help="train OOF scores csv (volume + 18 columns); default "
                                                    "<src>/radar_organ_gate_oof_scores.csv. Thresholds come from it only")
    ap.add_argument("--dev-scores", default="", help="dev scores csv (full-train model); default "
                                                    "<src>/radar_organ_gate_dev_scores.csv")
    ap.add_argument("--tag", default="organgate", help="score-source tag: m1B_dev_<tag>.jsonl, thresholds file name")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sidx = [json.loads(l) for l in open(os.path.join(a.prep, "sent_index_train.jsonl"))]
    stats = json.load(open(os.path.join(a.prep, "bank_stats.json")))
    bank = build_bank(sidx, stats)
    json.dump(bank, open(os.path.join(a.out, "m1_bank.json"), "w"), indent=1, ensure_ascii=False)

    # thresholds (train OOF) + classifier reference on dev
    lab = {r["volume"]: r for r in csv.DictReader(open(os.path.join(a.src, "labels_disease18.csv")))}
    oof = list(csv.DictReader(open(a.oof_scores or os.path.join(a.src, "radar_organ_gate_oof_scores.csv"))))
    dev = list(csv.DictReader(open(a.dev_scores or os.path.join(a.src, "radar_organ_gate_dev_scores.csv"))))
    spl = {r["volume"]: r["split"] for r in csv.DictReader(open(os.path.join(a.src, "split.csv")))}
    assert all(spl.get(r["volume"]) == "train" for r in oof), "--oof-scores must hold train OOF rows only"
    assert all(spl.get(r["volume"]) == "dev" for r in dev), "--dev-scores must hold dev rows only"
    th, ref = {}, []
    for d in FINDINGS:
        s, y = zip(*[(float(r[d]), int(lab[r["volume"]][d])) for r in oof if lab[r["volume"]][d] != ""])
        t_neg, t_pos, t_f1, f1 = pick(list(s), list(y))
        th[d] = {"t_neg": t_neg, "t_pos": t_pos, "t_f1": t_f1, "train_oof_f1": f1}
        sd, yd = zip(*[(float(r[d]), int(lab[r["volume"]][d])) for r in dev if lab[r["volume"]][d] != ""])
        m = prf([v >= t_f1 for v in sd], yd)
        ref.append({"finding": d, "疾病": ZH[d], **{k: round(v, 4) for k, v in th[d].items()},
                    **{f"dev_{k}": (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}})
    thr_name = "thresholds_provisional.csv" if a.tag == "organgate" else f"thresholds_{a.tag}.csv"
    with open(os.path.join(a.out, thr_name), "w", newline="") as f:
        w = csv.DictWriter(f, list(ref[0]))
        w.writeheader()
        w.writerows(ref)
    macro = sum(r["dev_f1"] for r in ref) / len(ref)

    # dev drafts
    devs = {r["volume"]: r for r in dev}
    rows = [json.loads(l) for l in open(os.path.join(a.prep, "targets_dev.jsonl"))]
    assert all(r["split"] == "dev" for r in rows)
    fo = open(os.path.join(a.out, "oracle_dev.jsonl"), "w")
    fb = open(os.path.join(a.out, f"m1B_dev_{a.tag}.jsonl"), "w")
    words_o, words_ref, nline = [], [], []
    keep = {}
    for r in rows:
        st = {d: r["d"][d]["status"] for d in FINDINGS}
        P = {d for d in FINDINGS if st[d] in POS}
        N = {d for d in FINDINGS if st[d] in ("absent", "unmentioned")}
        fd, lines = assemble(bank, P, N)
        txt, txtf = render(lines), render(lines, bank["filler"])
        fo.write(json.dumps({"case_id": r["volume"], "findings": fd, "text": txt, "text_filler": txtf,
                             "system": "oracle_template_v6_dev"}, ensure_ascii=False) + "\n")
        words_o.append(len(txt.split()))
        words_ref.append(len(r["findings"].split()))
        nline.append(len(lines))
        sc = devs.get(r["volume"])
        if sc:
            dec = {d: ("pos" if float(sc[d]) >= th[d]["t_f1"] else "neg") for d in FINDINGS}
            fb_, lb = assemble(bank, {d for d in FINDINGS if dec[d] == "pos"}, {d for d in FINDINGS if dec[d] == "neg"})
            fb.write(json.dumps({"case_id": r["volume"], "findings": fb_, "text": render(lb),
                                 "text_filler": render(lb, bank["filler"]), "decisions": dec,
                                 "system": "m1B_organgate_provisional" if a.tag == "organgate" else f"m1B_{a.tag}"}, ensure_ascii=False) + "\n")
            keep[r["volume"]] = (render(lb), dec)
        r["_oracle"] = txt
    fo.close()
    fb.close()

    # samples: deterministic, stratified by number of positive findings
    rng = random.Random(20261113)
    byk = collections.defaultdict(list)
    for r in rows:
        k = sum(r["d"][d]["status"] in POS for d in FINDINGS)
        byk[min(k, 6) // 2].append(r)
    picks = []
    for g in sorted(byk):
        picks += rng.sample(byk[g], min(2, len(byk[g])))
    picks = picks[: a.n_samples]
    L = ["# CT-RATE 方法一樣板：dev 範例（oracle＝v6 標籤真值套樣板；1B＝organ_gate 暫定 t_f1 決策）", "",
         "只供檢視樣板寫法，沒有跑 Qwen 評估。test_locked 未讀。", ""]
    for r in picks:
        pos = [ZH[d] + ("（probable）" if r["d"][d]["status"] == "probable" else "") for d in FINDINGS
               if r["d"][d]["status"] in POS]
        unc = [ZH[d] for d in FINDINGS if r["d"][d]["status"] == "uncertain"]
        L += [f"## {r['volume']}", "", f"- v6 陽性：{'、'.join(pos) or '無'}；uncertain：{'、'.join(unc) or '無'}"]
        if r["volume"] in keep:
            dec = keep[r["volume"]][1]
            L.append(f"- 1B 決策陽性：{'、'.join(ZH[d] for d in FINDINGS if dec[d] == 'pos') or '無'}")
        L += ["", "**原報告 Findings**", "", "> " + r["findings"], "", "**oracle 樣板**", "", "> " + r["_oracle"], ""]
        if r["volume"] in keep:
            L += ["**1B 樣板（分類器決策）**", "", "> " + keep[r["volume"]][0], ""]
    open(os.path.join(a.out, "samples_dev.md"), "w").write("\n".join(L) + "\n")

    # bank md
    M = ["# CT-RATE 方法一句庫草稿（train 句子自動挑選）", "",
         f"參數：{bank['params']}；陰性句 {len(bank['negative'])} 種；填充句（18 類都不引用的高頻正常句）{len(bank['filler'])} 種。", "",
         "## 每類陽性句與陰性處理", "", "| 疾病 | 陰性不寫（silent） | 陽性樣板句 | 使用次數（0＝通用句） | 陰性時最常用的覆蓋句 |", "|---|---|---|---|---|"]
    for d in FINDINGS:
        c = next((x for x in bank["negative"] if d in x["deny"]), None)
        M.append(f"| {ZH[d]} | {'是' if bank['silent'][d] else '否'} | {bank['positive'][d]['sentence']} | "
                 f"{bank['positive'][d]['n']} | {(c['sentence'] + '（' + str(c['n']) + '）') if c else '—'} |")
    M += ["", "## 陰性句（前 25 種，依次數）", "", "| 次數 | 否定的類別 | 句子 |", "|---|---|---|"]
    for c in bank["negative"][:25]:
        M.append(f"| {c['n']} | {'、'.join(ZH[d] for d in c['deny'])} | {c['sentence']} |")
    M += ["", "## 填充句（可選）", "", "| 次數 | 平均位置 | 句子 |", "|---|---|---|"]
    for c in bank["filler"]:
        M.append(f"| {c['n']} | {c['pos_mean']:.2f} | {c['sentence']} |")
    M += ["", "## 暫定門檻（organ_gate OOF）與分類器在 dev 的參考線", "",
          "| 疾病 | t_neg | t_pos | t_f1 | train OOF F1 | dev 敏感度 | dev 特異度 | dev F1 |", "|---|---|---|---|---|---|---|---|"]
    for r in ref:
        M.append(f"| {r['疾病']} | {r['t_neg']:.3f} | {r['t_pos']:.3f} | {r['t_f1']:.3f} | {r['train_oof_f1']:.3f} | "
                 f"{r['dev_sens']:.3f} | {r['dev_spec']:.3f} | {r['dev_f1']:.3f} |")
    M += ["", f"- 分類器單獨（organ_gate、t_f1）dev macro F1 = **{macro:.3f}**（v6 標籤、uncertain 排除；這是方法一 1B 與方法四疾病有無的參考線，不經 Qwen）。",
          f"- oracle 樣板：dev {len(rows)} 例，平均 {sum(words_o) / len(words_o):.1f} 字、{sum(nline) / len(nline):.1f} 句"
          f"（原 Findings 平均 {sum(words_ref) / len(words_ref):.1f} 字）。"]
    open(os.path.join(a.out, "m1_bank.md"), "w").write("\n".join(M) + "\n")
    print(f"dev classifier macro F1 {macro:.3f}; oracle words {sum(words_o) / len(words_o):.1f}; "
          f"neg sentences {len(bank['negative'])}; filler {len(bank['filler'])}")


if __name__ == "__main__":
    main()

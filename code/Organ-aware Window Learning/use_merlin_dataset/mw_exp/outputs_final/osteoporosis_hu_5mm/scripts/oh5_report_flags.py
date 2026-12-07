"""影像骨質疏鬆 (HU-defined): report-text flags used ONLY for the exclusion / fallback rules (never as the label).

Flags per study (train/val only unless --allow-test):
  cement   : vertebroplasty / kyphoplasty / vertebral augmentation, or cement / PMMA in a sentence with spine context
             (vertebra / spine / lumbar / thoracic / T# / L#; excludes cemented hip arthroplasty), not negated
             (history sentences are KEPT: cement stays in the bone)
  L1_frac / L2_frac : sentence names the level (L1, L-1, first lumbar; or a range like T12-L2 / L1-L3 that spans it)
             and fracture / compression / collapse / wedg* / height loss, not negated
  L1_scl / L2_scl : level named + sclerotic / sclerosis / blastic / bone island / enostosis / dense, not negated
  hardware : pedicle screw / spinal fusion / rods / laminectomy hardware (reported only, not a rule)
Split safety: split.csv read first; reports.json values are json-decoded only for allowed keys
(same key-gated scanner as steatosis_split/scripts/hs_split_labels.py). Output has flags only, no text.
usage: python oh5_report_flags.py --reports reports_trval.jsonl --out report_flags_trval.csv"""
import argparse, json, re, sys
import pandas as pd


CEMENT = re.compile(r"vertebroplast\w*|kyphoplast\w*|vertebral augmentation|vertebral body augmentation", re.I)
# generic cement only counts in a spine sentence (excludes cemented hip/knee arthroplasty)
CEMENT_GEN = re.compile(r"\bcement\w*|\bpmma\b|methylmethacrylate", re.I)
SPINE_CTX = re.compile(r"vertebra\w*|spine|spinal|lumbar|thoracic|\b[TL]\s?-?\d{1,2}\b", re.I)
FRAC = re.compile(r"fractur\w*|compress\w*|collaps\w*|wedg\w*|height loss|loss of (?:\w+\s+){0,2}height|"
                  r"plana|burst", re.I)
SCL = re.compile(r"scleros\w*|sclerotic|blastic|bone island|enostos\w*|\bdense\b|increased (?:density|attenuation)", re.I)
HW = re.compile(r"pedicle screw|spinal fusion|posterior fusion|fusion hardware|\brods?\b|interbody|laminectomy", re.I)
NEGRX = re.compile(r"\b(?:no|not|without|negative for|free of|resolved|absence of|no evidence of)\b", re.I)
CLAUSE = re.compile(r"[;:,]|\bbut\b|\bhowever\b|\bwhich\b", re.I)
LEVEL_TOK = re.compile(r"\b([TL])\s?-?\s?(\d{1,2})\b(?:\s*(?:-|–|to|through)\s*([TL])?\s?-?\s?(\d{1,2})\b)?", re.I)
WORD_LEVEL = {"L1": re.compile(r"first lumbar|\bL1\b", re.I), "L2": re.compile(r"second lumbar|\bL2\b", re.I)}
ORDER = [f"T{i}" for i in range(1, 13)] + [f"L{i}" for i in range(1, 6)]


def negated(sent, start):
    pre = sent[max(0, start - 80):start]
    parts = CLAUSE.split(pre)
    return bool(NEGRX.search(parts[-1] if parts else pre))


def sentences(txt):
    return [s.strip() for s in re.split(r"(?<=[.;])\s+|\n+|(?<=\.)(?=[A-Z])", txt or "") if s.strip()]


def levels_in(sent):
    out = set()
    for m in LEVEL_TOK.finditer(sent):
        a = f"{m.group(1).upper()}{int(m.group(2))}"
        if a not in ORDER:
            continue
        if m.group(4):
            b = f"{(m.group(3) or m.group(1)).upper()}{int(m.group(4))}"
            if b in ORDER:
                i, j = sorted((ORDER.index(a), ORDER.index(b)))
                out.update(ORDER[i:j + 1]); continue
        out.add(a)
    for lv, rx in WORD_LEVEL.items():
        if rx.search(sent):
            out.add(lv)
    return out


def hit(sent, rx):
    return any(not negated(sent, m.start()) for m in rx.finditer(sent))


def flags(txt):
    f = dict(cement=0, L1_frac=0, L2_frac=0, L1_scl=0, L2_scl=0, hardware=0)
    for s in sentences(txt):
        if hit(s, CEMENT) or (SPINE_CTX.search(s) and hit(s, CEMENT_GEN)):
            f["cement"] = 1
        if hit(s, HW):
            f["hardware"] = 1
        lv = levels_in(s)
        for L in ("L1", "L2"):
            if L in lv:
                if hit(s, FRAC):
                    f[f"{L}_frac"] = 1
                if hit(s, SCL):
                    f[f"{L}_scl"] = 1
    return f


def read_reports(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        if d.get("split") in ("train", "val"):
            out[d["case_id"]] = (d["split"], d.get("report", ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", required=True)   # token_route/data_Z/reports_trval.jsonl (train/val only; others dropped)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = read_reports(a.reports)
    rows = [dict(study_id=k, split=v[0], has_report=int(bool(v[1])), **flags(v[1])) for k, v in sorted(rep.items())]
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    print(df.groupby("split")[["has_report", "cement", "L1_frac", "L2_frac", "L1_scl", "L2_scl", "hardware"]].sum())


if __name__ == "__main__":
    main()

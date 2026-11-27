#!/usr/bin/env python3
"""Arm Y1: score the GENERATED "Abnormal units:" list directly (Spark, CPU, aggregates only; val600; test never read).

(1) side / level from the list alone, against the same reference the text metric uses (attr_table.py):
    side  = labels_val hydronephrosis detail.side (reference category yes/probably_yes, side stated);
            list side = {right kidney, left kidney} tagged (hydronephrosis) -> right / left / bilateral; nothing = wrong
    level = evaluate.vertebral_levels(reference fracture target sentence) (exact set); list levels = "<lv> vertebra"
            tagged (fracture); nothing = wrong
    denominators: "ref"  = every reference-positive case with the attribute stated (list judged on its own);
                  "text" = the cases the Y1 TEXT metric counts (attr_per_case elig = 1: reference and Qwen-extracted
                           generation both positive) -> directly comparable to the 21-attribute table.
    Wilson 95% CI; vs A+ text and vs Y1 text: one-sided Fisher on k/n and paired case bootstrap (extra_ci.boot_diff).
(2) per-unit F1 of the list against the generic unit-abnormal labels (aux, --aux-fx-other neg: case-bone positives
    masked), per (unit, disease) pair with masked pairs left out; micro F1, macro over units with >= 5 positives,
    per-disease-group F1, exact-list rate, parse failures.
usage: python score_list_Y1.py --gen gen/Y1_val600.jsonl --aux inputs/Y1/val600_aux.jsonl --layout inputs/Y1/unit_layout.json
         --text results/Y1_val600 --aplus baselines/T_unit_gt_pil_val600 --out results/Y1_list_val600.md [--tag greedy]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import evaluate as E  # noqa: E402
from extra_ci import boot_diff, wilson  # noqa: E402

DIS = ["hepatic_steatosis", "surgically_absent_gallbladder", "splenomegaly", "hydronephrosis",
       "abdominal_aortic_aneurysm", "atherosclerosis", "osteopenia", "bowel_obstruction", "appendicitis",
       "ascites", "free_air", "gallstones", "biliary_ductal_dilation", "fracture"]
NAME = {d: d.replace("_", " ") for d in DIS}
NAME["abdominal_aortic_aneurysm"] = "abdominal aortic aneurysm"
ZH = {"hepatic_steatosis": "脂肪肝", "surgically_absent_gallbladder": "膽囊切除術後", "splenomegaly": "脾腫大",
      "hydronephrosis": "腎水腫", "abdominal_aortic_aneurysm": "腹主動脈瘤", "atherosclerosis": "動脈粥狀硬化",
      "osteopenia": "骨質減少", "bowel_obstruction": "腸阻塞", "appendicitis": "闌尾炎", "ascites": "腹水",
      "free_air": "腹腔游離氣體", "gallstones": "膽結石", "biliary_ductal_dilation": "膽管擴張", "fracture": "骨折"}
HEAD = "Abnormal units:"
ap = argparse.ArgumentParser()
ap.add_argument("--gen", required=True)
ap.add_argument("--aux", required=True)
ap.add_argument("--layout", required=True)
ap.add_argument("--text", required=True, help="Y1 eval dir (attr_per_case.jsonl)")
ap.add_argument("--aplus", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="")
a = ap.parse_args()
Ev = Path(__file__).resolve().parents[2]
lay = json.load(open(a.layout))
U = lay["units"]
lab2u = {u["label"]: i for i, u in enumerate(U)}
name2d = {NAME[d]: i for i, d in enumerate(DIS)}
ids = set(open(Ev / "inputs/val_qwen_subset_ids.txt").read().split())


def parse(line):
    body = line.strip()[len(HEAD):].strip() if line.strip().startswith(HEAD) else None
    if body is None:
        return None, 0
    out, bad = set(), 0
    if body.rstrip(".") == "none":
        return out, 0
    for g in body.split(";"):
        g = g.strip().rstrip(".")
        i = g.rfind("(")
        if i < 0 or not g.endswith(")") or g[i + 1:-1].strip() not in name2d:
            bad += 1
            continue
        di = name2d[g[i + 1:-1].strip()]
        for un in g[:i].split(","):
            if un.strip() in lab2u:
                out.add((lab2u[un.strip()], di))
            elif un.strip():
                bad += 1
    return out, bad


gen = {}
n_missing = n_bad = 0
for l in open(a.gen):
    r = json.loads(l)
    if r["case_id"] not in ids:
        continue
    p, b = parse(r.get("unit_list", ""))
    n_missing += p is None
    n_bad += b > 0
    gen[r["case_id"]] = p or set()
assert len(gen) == 600, len(gen)
labels = {r["study_id"]: r["answer"] for r in E.read_jsonl(Ev / "inputs/labels_val.jsonl") if r.get("split") == "val"}
tgt = {E.case_id_of(r): r for r in E.read_jsonl(Ev / "inputs/targets_val.jsonl")}
txt = {json.loads(l)["case_id"]: json.loads(l) for l in open(Path(a.text) / "attr_per_case.jsonl")}
apl = {json.loads(l)["case_id"]: json.loads(l) for l in open(Path(a.aplus) / "attr_per_case.jsonl")}
KID = {lab2u["right kidney"]: "right", lab2u["left kidney"]: "left"}
VERT = {i: u["label"].split()[0] for i, u in enumerate(U) if u["key"].startswith("vert_")}
H, F = DIS.index("hydronephrosis"), DIS.index("fracture")
rows = {"ref": {}, "text": {}}
outside = 0
for c in sorted(gen):
    lb = labels[c]
    rr = {"ref": {}, "text": {}}
    # side
    side_ok = lb["hydronephrosis"]["category"] in E.POS and E.stated(lb["hydronephrosis"]["detail"].get("side"))
    ks = {KID[u] for u, d in gen[c] if d == H and u in KID}
    gs = "bilateral" if len(ks) == 2 else (ks.pop() if ks else None)
    rv = lb["hydronephrosis"]["detail"].get("side")
    v = [1, int(gs is not None), int(gs == rv), int(gs == rv), 0] if side_ok else [0, 0, 0, 0, 0]
    rr["ref"]["hydronephrosis.side"] = v
    rr["text"]["hydronephrosis.side"] = v if txt[c]["hydronephrosis.side"][0] else [0, 0, 0, 0, 0]
    # level
    v = [0, 0, 0, 0, 0]
    if lb["fracture"]["category"] in E.POS:
        ts = E.target_sentences(tgt[c]).get("fracture") if c in tgt else None
        rl = E.vertebral_levels(ts if ts else " ".join(lb["fracture"].get("quotes", [])))
        if rl:
            gl = {VERT[u] for u, d in gen[c] if d == F and u in VERT}
            outside += bool(rl - set(VERT.values()))
            v = [1, int(bool(gl)), int(gl == rl), int(gl == rl), 0]
    rr["ref"]["fracture.levels"] = v
    rr["text"]["fracture.levels"] = v if txt[c]["fracture.levels"][0] else [0, 0, 0, 0, 0]
    for k in rows:
        rows[k][c] = rr[k]

L = [f"# Y1 生成清單直接評分（val600{(' ' + a.tag) if a.tag else ''}）", "",
     f"清單缺失（沒有 'Abnormal units:' 行）{n_missing}/600；含無法解析項目 {n_bad}/600。", "",
     "## 只看清單的側別／椎體節段", "",
     "分母 ref＝參考陽性且有寫該屬性的全部病例（清單沒寫算錯）；分母 text＝Y1 文字指標所用的病例（參考與 Qwen 反抽生成都陽性），"
     "可直接和 21 屬性表比。參考節段若含 T8–L5 以外的節段（清單無法表達）"
     f"：{outside} 例（仍計入分母）。", "",
     "| 屬性 | 分母 | Y1 清單 | 95% CI（Wilson） | Y1 文字（同分母） | A+ 文字 | 清單 − A+（成對 bootstrap 95% CI） | 單尾 p bootstrap / Fisher |",
     "|---|---|---|---|---|---|---|---|"]
for key, zh in (("hydronephrosis.side", "腎水腫側別"), ("fracture.levels", "骨折椎體節段")):
    for den in ("ref", "text"):
        R = rows[den]
        n = sum(R[c][key][0] for c in R)
        k = sum(R[c][key][2] for c in R)
        lo, hi = wilson(k, n)
        tn = sum(txt[c][key][0] for c in txt if c in gen)
        tk_ = sum(txt[c][key][2] for c in txt if c in gen)
        an = sum(apl[c][key][0] for c in apl if c in gen)
        ak = sum(apl[c][key][2] for c in apl if c in gen)
        blo, bhi, bp = boot_diff(R, apl, key)
        fp = fisher_exact([[k, n - k], [ak, an - ak]], alternative="greater")[1]
        L.append(f"| {zh} | {den} | {k}/{n} = {100 * k / max(n, 1):.1f}% | [{100 * lo:.1f}, {100 * hi:.1f}] | "
                 f"{tk_}/{tn} = {100 * tk_ / max(tn, 1):.1f}% | {ak}/{an} = {100 * ak / max(an, 1):.1f}% | "
                 f"[{100 * blo:+.1f}, {100 * bhi:+.1f}] 點 | {bp:.4f} / {fp:.4f} |")

# (2) per-unit F1 vs aux labels
aux = {}
for l in open(a.aux):
    r = json.loads(l)
    if r["case_id"] in gen:
        y = -np.ones((len(U), len(DIS)), int)
        for u, d, v, s in r["aux"]:
            if s == 2 and v == 1:
                continue                                   # --aux-fx-other neg
            y[u, d] = v
        aux[r["case_id"]] = y
assert len(aux) == 600
tp = np.zeros((len(U), len(DIS)))
fp_ = np.zeros_like(tp)
fn = np.zeros_like(tp)
exact = 0
for c, y in aux.items():
    P = np.zeros_like(y)
    for u, d in gen[c]:
        P[u, d] = 1
    m = y >= 0
    tp += (P == 1) & (y == 1)
    fp_ += (P == 1) & (y == 0)
    fn += (P == 0) & (y == 1)
    exact += {(int(u), int(d)) for u, d in zip(*np.nonzero(y == 1))} == {(u, d) for u, d in gen[c] if y[u, d] >= 0}


def f1(t, p, n):
    return 2 * t / max(2 * t + p + n, 1)


L += ["", "## 清單 vs 單元異常標籤（X2 輔助標籤，--aux-fx-other neg；遮罩的 (單元, 疾病) 不計）", "",
      f"micro F1（所有 (單元, 疾病) 對）：**{f1(tp.sum(), fp_.sum(), fn.sum()):.3f}**（TP {int(tp.sum())}、FP {int(fp_.sum())}、FN {int(fn.sum())}）；"
      f"整份清單與標籤完全一致：{exact}/600 = {100 * exact / 600:.1f}%。", ""]
pu = [(U[i]["label"], f1(tp[i].sum(), fp_[i].sum(), fn[i].sum()), int(tp[i].sum() + fn[i].sum()))
      for i in range(len(U)) if tp[i].sum() + fn[i].sum() >= 5]
L.append(f"單元 macro F1（陽性 ≥ 5 的 {len(pu)} 個單元）：**{np.mean([x[1] for x in pu]):.3f}**")
L += ["", "| 疾病 | 單元對 F1 | 陽性對數 |", "|---|---|---|"]
for d in range(len(DIS)):
    if tp[:, d].sum() + fn[:, d].sum():
        L.append(f"| {ZH[DIS[d]]} | {f1(tp[:, d].sum(), fp_[:, d].sum(), fn[:, d].sum()):.3f} | {int(tp[:, d].sum() + fn[:, d].sum())} |")
L += ["", "| 單元 | F1 | 陽性數 |", "|---|---|---|"] + [f"| {n} | {f:.3f} | {k} |" for n, f, k in pu]
Path(a.out).write_text("\n".join(L) + "\n")
print("\n".join(L[:20]))

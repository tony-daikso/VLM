#!/usr/bin/env python3
"""Per-case attribute flags + the 21-attribute table for ONE arm (method-4 token-route eval, Spark, CPU only).

Uses the cached Qwen extractions only (never sends a request) and the SAME code path as evaluate.py
(evaluate.extract_all with --no-request semantics, evaluate.ATTRS / stated / attr_compare / vertebral_levels), so the
counts equal metrics.json["attributes"]; the script asserts that when --metrics is given.

Definitions (as RESULTS_interim.md, section 「21 個屬性逐項對照」):
  正確率 denominator = cases positive in reference AND generation (yes|probably_yes) whose reference states the
  attribute; generation not stating it counts as wrong. 「生成有寫」 = same denominator, generation states it.
  「參考沒寫但生成寫了」 = both-positive cases whose reference does not state it but the generation does (case count).
  Ordinal attributes also get 差一級內 (within one step).

Outputs (in --out): attr_per_case.jsonl  {case_id, "<disease>.<field>": [elig, gen_stated, exact, within, gen_only]}
                    attr_table.md        markdown table (aggregates only, no ids, no report text)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as E  # noqa: E402

HELD_OUT = {("ascites", "hemorrhagic"), ("appendicitis", "perforated"), ("biliary_ductal_dilation", "site"),
            ("fracture", "sites"), ("bowel_obstruction", "type")}
FOCUS = {("hydronephrosis", "side"), ("fracture", "levels")}
# display names (RESULTS_interim.md wording)
ATTR_LABEL = {("hydronephrosis", "side"): "側別", ("hydronephrosis", "grade"): "程度",
              ("hepatic_steatosis", "grade"): "程度", ("splenomegaly", "length_cm"): "脾臟長度（±1 cm）",
              ("abdominal_aortic_aneurysm", "diameter_cm"): "直徑（±0.3 cm）",
              ("abdominal_aortic_aneurysm", "repaired"): "已修補", ("biliary_ductal_dilation", "site"): "部位",
              ("biliary_ductal_dilation", "cbd_mm"): "總膽管徑（±2 mm）", ("ascites", "amount"): "量",
              ("ascites", "hemorrhagic"): "出血性", ("bowel_obstruction", "type"): "類型",
              ("appendicitis", "perforated"): "穿孔", ("appendicitis", "appendicolith"): "糞石",
              ("free_air", "postoperative"): "術後", ("gallstones", "calcified"): "鈣化",
              ("atherosclerosis", "grade"): "程度", ("atherosclerosis", "aortoiliac"): "主髂動脈",
              ("fracture", "sites"): "骨折部位", ("fracture", "vertebral_compression"): "椎體壓迫性",
              ("fracture", "acute"): "急性／陳舊", ("fracture", "levels"): "椎體節段"}
KEYS = [f"{d}.{f}" for d, f, _, _ in E.ATTRS]
# 骨折部位 split (11-24): X2/X3 get per-vertebra fracture aux labels, so the vertebral part is no longer held out.
#   sites_vert    : reference sites include vertebra; correct = generation's sites include vertebra
#   sites_nonvert : reference sites include any of rib / sacrum / pelvis / hip_femur / other; correct = generation's
#                   non-vertebral site set == reference non-vertebral site set (sacrum counts as non-vertebral: the aux
#                   labels cover T8-L5 only). Generation not stating sites = wrong (as the combined attribute).
VERT = "vertebra"
SPLIT_KEYS = ["fracture.sites_vert", "fracture.sites_nonvert"]
ALL_KEYS = KEYS + SPLIT_KEYS


def role(d, f):
    if (d, f) == ("fracture", "sites"):
        return "held-out 合計（僅供參考）"
    return "held-out" if (d, f) in HELD_OUT else ("重點" if (d, f) in FOCUS else "")


def per_case(gen_path, labels_path, meta_path, targets_path, ids_path, d14_dir, cache, split="val"):
    """-> (rows {case_id: {key: [elig, gen_stated, exact, within, gen_only]}}, n_cases, n_ok)."""
    labels = {}
    for r in E.read_jsonl(labels_path):
        if r.get("split") == split:                 # test rows are never loaded
            labels[r["study_id"]] = r["answer"]
    keep = set(open(ids_path).read().split()) if ids_path else None
    gen = {}
    for r in E.read_jsonl(gen_path):
        c = E.case_id_of(r)
        if c in labels and (keep is None or c in keep):
            gen[c] = E.gen_text(r)
    tgt = {E.case_id_of(r): r for r in E.read_jsonl(targets_path) if E.case_id_of(r) in gen} if targets_path else {}
    d14 = E.load_d14(d14_dir)
    pm = E.md5(Path(d14_dir) / "prompt.md")
    meta = {r["study id"]: r for r in csv.DictReader(open(meta_path))}
    ns = argparse.Namespace(cache=cache, jobs=1, url="http://127.0.0.1:1/none", max_tokens=6000,
                            qwen_model_tag="Qwen3.8-27B-FP8", no_request=True)
    ext = E.extract_all([(c, gen[c][0]) for c in gen], d14, meta, ns, pm)
    ok_ids = [c for c in gen if c in ext and c in labels]
    rows = {}
    for c in ok_ids:
        row = {}
        for d, field, kind, arg in E.ATTRS:
            k = f"{d}.{field}"
            if labels[c][d]["category"] not in E.POS or ext[c][d]["category"] not in E.POS:
                row[k] = [0, 0, 0, 0, 0]
                if field == "sites":
                    row["fracture.sites_vert"] = row["fracture.sites_nonvert"] = [0, 0, 0, 0, 0]
                continue
            if kind == "levels":
                tsent = E.target_sentences(tgt[c]).get(d) if c in tgt else None
                rv = E.vertebral_levels(tsent if tsent else " ".join(labels[c][d].get("quotes", [])))
                fd = gen[c][1]
                gv = E.vertebral_levels(fd.get(d, "") if fd else " ".join(ext[c][d].get("quotes", [])))
            else:
                rv = labels[c][d]["detail"].get(field)
                gv = ext[c][d]["detail"].get(field)
            if field == "sites":
                rs = set(rv) if E.stated(rv) else set()
                gs = set(gv) if E.stated(gv) else set()
                rn, gn = rs - {VERT}, gs - {VERT}
                row["fracture.sites_vert"] = ([1, int(bool(gs)), int(VERT in gs), int(VERT in gs), 0] if VERT in rs
                                              else [0, 0, 0, 0, int(VERT in gs)])
                row["fracture.sites_nonvert"] = ([1, int(bool(gs)), int(rn == gn), int(bool(rn & gn)), 0] if rn
                                                 else [0, 0, 0, 0, int(bool(gn))])
            if not E.stated(rv):
                row[k] = [0, 0, 0, 0, int(E.stated(gv))]
                continue
            e, w = E.attr_compare(kind, arg, rv, gv)
            row[k] = [1, int(E.stated(gv)), int(e), int(w), 0]
        rows[c] = row
    return rows, len(gen), len(ok_ids)


def aggregate(rows):
    out = {}
    for k in ALL_KEYS:
        s = [sum(r[k][i] for r in rows.values()) for i in range(5)]
        out[k] = dict(n=s[0], gen_stated=s[1], exact=s[2], within=s[3], gen_only=s[4])
    return out


def pct(k, n):
    return f"{100 * k / n:.1f}%（{k}/{n}）" if n else "—"


def table_md(agg, title):
    kinds = {f"{d}.{f}": kind for d, f, kind, _ in E.ATTRS}
    L = [f"### 21 個屬性逐項對照（Qwen，val600）：{title}",
         "正確率分母＝參考與生成都陽性、且參考有寫該屬性的病例；生成沒寫算錯。「生成有寫」的分母相同。"
         "「參考沒寫但生成寫了」是病例數。標記：held-out＝不給任何監督的 5 個屬性；重點＝側別、椎體節段。"
         "骨折部位另拆成椎體／非椎體（肋骨、薦骨、骨盆、髖股骨、其他）：椎體＝參考有椎體時生成也寫了椎體；"
         "非椎體＝參考有非椎體部位時，生成的非椎體部位集合與參考完全相同。", "",
         "| 疾病 | 屬性 | 標記 | 正確率 | 差一級內 | 生成有寫 | 參考沒寫但生成寫了 |", "|---|---|---|---|---|---|---|"]
    for d, f, _, _ in E.ATTRS:
        k = f"{d}.{f}"
        a = agg[k]
        r = role(d, f)
        name = f"**{ATTR_LABEL[(d, f)]}**" if r else ATTR_LABEL[(d, f)]
        within = pct(a["within"], a["n"]) if kinds[k] == "ord" else "—"
        L.append(f"| {E.ZH[d]} | {name} | {r} | {pct(a['exact'], a['n'])} | {within} | "
                 f"{a['gen_stated']}/{a['n']} | {a['gen_only']} |")
        if (d, f) == ("fracture", "sites"):
            for sk, lab, tag in (("fracture.sites_vert", "骨折部位－椎體", "椎體部分（X2/X3 有椎體輔助標籤，不算 held-out）"),
                                 ("fracture.sites_nonvert", "**骨折部位－非椎體**", "held-out（判準只用這一項）")):
                a = agg[sk]
                L.append(f"| 骨折 | {lab} | {tag} | {pct(a['exact'], a['n'])} | — | {a['gen_stated']}/{a['n']} | "
                         f"{a['gen_only']} |")
    return "\n".join(L) + "\n"


def check_vs_metrics(agg, metrics_path):
    m = json.load(open(metrics_path))
    bad = []
    for r in m["attributes"]:
        a = agg[f"{r['disease']}.{r['field']}"]
        n = r["ref_stated"]
        k = round(r["acc"] * n) if n else 0
        if (a["n"], a["exact"], a["gen_stated"], a["gen_only"]) != (n, k, r["gen_stated"], r["gen_only_stated"]):
            bad.append((r["disease"], r["field"], (a["n"], a["exact"], a["gen_stated"], a["gen_only"]),
                        (n, k, r["gen_stated"], r["gen_only_stated"])))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--disease14-dir", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--metrics", default="", help="metrics.json of the same generation: assert identical counts")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, n, nok = per_case(a.gen, a.labels, a.meta, a.targets, a.ids, a.disease14_dir, a.cache)
    print(f"[attr] {n} cases, {nok} with a cached extraction", flush=True)
    with open(out / "attr_per_case.jsonl", "w") as f:       # ids + 0/1 flags only, no text
        for c, r in rows.items():
            f.write(json.dumps({"case_id": c, **r}) + "\n")
    agg = aggregate(rows)
    (out / "attr_table.md").write_text(table_md(agg, a.title or out.name))
    if a.metrics:
        bad = check_vs_metrics(agg, a.metrics)
        if bad:
            for b in bad:
                print("[attr] MISMATCH vs metrics.json", b, flush=True)
            sys.exit(2)
        print("[attr] counts identical to metrics.json attributes (21/21)", flush=True)
    print(f"[attr] wrote {out}/attr_table.md, attr_per_case.jsonl", flush=True)


if __name__ == "__main__":
    main()

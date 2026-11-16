# agent L: compact level-gap breakdown for baseline / fb_all / fb_gate (aggregates only). Same regex / reference
# definition as level_gap.py (agent K) and eval/evaluate.py. usage: python level_fb_eval.py <root>:<arm>:<data> ...
import json, re, sys
M4 = "/home/advantech/Desktop/Tony/VLM/OWL/report_gen/m4/"
POS = {"yes", "probably_yes"}
LEVEL_RE = re.compile(r"\b([TLSC])\s?(\d{1,2})(?:\s*(?:-|–|to|through)\s*([TLSC])?\s?(\d{1,2}))?\b")
SPINE = [f"C{i}" for i in range(1, 8)] + [f"T{i}" for i in range(1, 13)] + [f"L{i}" for i in range(1, 6)] + [f"S{i}" for i in range(1, 6)]
UL = ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]
IX = {s: i for i, s in enumerate(SPINE)}
def vl(text):
    out = set()
    for a, i, b, j in LEVEL_RE.findall(text or ""):
        s = f"{a}{int(i)}"
        if s not in SPINE: continue
        if not j: out.add(s); continue
        e = f"{b or a}{int(j)}"
        if e in SPINE and IX[e] >= IX[s] and IX[e] - IX[s] <= 12: out.update(SPINE[IX[s]:IX[e] + 1])
        else: out.add(s)
    return out
def rj(p): return [json.loads(l) for l in open(p)]
def dist(a, b): return min(abs(IX[x] - IX[y]) for x in a for y in b)
tgt = {r["case_id"]: r for r in rj(M4 + "inputs/targets_v2/targets_val.jsonl")}
ids = set(open(M4 + "data_sub/val_qwen_subset_ids.txt").read().split())
labels = {}
for l in open("/home/advantech/Desktop/Tony/VLM/OWL/data/labels_disease14_all.jsonl"):
    if '"val"' not in l: continue
    r = json.loads(l)
    if r.get("split") != "val" or r["study_id"] not in ids: continue
    labels[r["study_id"]] = r["answer"] if isinstance(r["answer"], dict) else json.loads(r["answer"])
base = {r["case_id"]: r for r in rj(M4 + "improve/data/val600_unit_pil.jsonl")}
def vscores(r):
    return {n: v for n, v in zip(UL, r["unit_scores"]["vert"]) if v is not None}
def run(root, arm, data):
    gen = {r["case_id"]: r for r in rj(M4 + f"gen_f/{arm}.jsonl")}
    pc = {r["case_id"]: r for r in rj(M4 + f"eval/{root}/{arm}/per_case_categories.jsonl")}
    dat = {r["case_id"]: r for r in rj(M4 + f"improve/data/{data}")}
    R, G = {}, {}
    for c in pc:
        ts = (tgt[c]["diseases"].get("fracture") or {}) if c in tgt else {}
        s = ts.get("sentence_clean") or ts.get("sentence") or ""
        if isinstance(s, list): s = " ".join(x for x in s if x)
        R[c] = vl(s if s.strip() else " ".join(labels[c]["fracture"].get("quotes", [])))
        G[c] = vl(gen[c]["findings"].get("fracture", ""))
    refpos = [c for c in pc if pc[c]["fracture"][0] in POS]
    refneg = [c for c in pc if pc[c]["fracture"][0] not in POS]
    genpos = [c for c in pc if pc[c]["fracture"][1] in POS]
    both = [c for c in refpos if pc[c]["fracture"][1] in POS]
    el = [c for c in both if R[c]]
    rl = [c for c in refpos if R[c]]
    r0 = [c for c in refpos if not R[c]]
    def nonv(c):
        d = labels[c]["fracture"]["detail"]
        return not (set(d.get("sites") or []) & {"vertebra", "spine", "vertebral", "vertebrae"}) and d.get("vertebral_compression") != "yes"
    fb = [c for c in pc if dat[c]["unit_scores"]["vert"] != base[c]["unit_scores"]["vert"]]
    def top1(c):
        s = vscores(base[c]); return max(s, key=s.get)
    f = lambda a, b: f"{a}/{b}" + (f" ({100*a/b:.1f}%)" if b else "")
    o = [("生成骨折陽性（全 600）", len(genpos)), ("皆陽性", len(both)),
         ("節段完全一致（evaluator 分母：皆陽性且參考有節段）", f(sum(G[c] == R[c] for c in el), len(el))),
         ("節段有重疊（同分母）", f(sum(bool(G[c] & R[c]) for c in el), len(el))),
         ("任一節 ±1 內（同分母）", f(sum(bool(G[c]) and dist(G[c], R[c]) <= 1 for c in el), len(el))),
         ("生成有寫節段（同分母）", f(sum(bool(G[c]) for c in el), len(el))),
         ("固定分母（參考陽性且有節段，不看生成類別）：完全一致", f(sum(G[c] == R[c] for c in rl), len(rl))),
         ("固定分母：有重疊", f(sum(bool(G[c] & R[c]) for c in rl), len(rl))),
         ("固定分母：任一節 ±1 內", f(sum(bool(G[c]) and dist(G[c], R[c]) <= 1 for c in rl), len(rl))),
         ("固定分母：生成有寫節段", f(sum(bool(G[c]) for c in rl), len(rl))),
         ("參考陽性但參考無節段：生成寫了節段（皆陽性內 = gen_only）", f(sum(bool(G[c]) for c in r0 if c in set(both)), sum(c in set(both) for c in r0))),
         ("參考陽性但參考無節段：生成寫了節段（全部）", f(sum(bool(G[c]) for c in r0), len(r0))),
         ("　其中參考為非椎體骨折（sites 無椎體、非壓迫性）", f(sum(bool(G[c]) for c in r0 if nonv(c)), sum(nonv(c) for c in r0))),
         ("參考骨折陰性/未提：生成寫了節段", f(sum(bool(G[c]) for c in refneg), len(refneg))),
         ("全 600 生成有寫節段", sum(bool(G[c]) for c in pc)),
         ("套用 fallback 的病例", len(fb)),
         ("　其中報告寫了 top-1 節段", f(sum(top1(c) in G[c] for c in fb), len(fb))),
         ("　其中參考陽性且有節段 / 參考陽性無節段 / 參考陰性", f"{sum(c in set(rl) for c in fb)} / {sum(c in set(r0) for c in fb)} / {sum(c in set(refneg) for c in fb)}"),
         ("　參考陽性且有節段者：top-1 在參考內", f(sum(top1(c) in R[c] for c in fb if c in set(rl)), sum(c in set(rl) for c in fb))),
         ("　生成骨折類別為陽性", f(sum(c in set(genpos) for c in fb), len(fb)))]
    return o
cols = [a.split(":") for a in sys.argv[1:]]
res = [run(*c) for c in cols]
print("| 項目 | " + " | ".join(f"{c[1]}〔{c[0]}〕" for c in cols) + " |")
print("|---|" + "---|" * len(cols))
for i, (k, _) in enumerate(res[0]):
    print(f"| {k} | " + " | ".join(str(r[i][1]) for r in res) + " |")

"""g2_report: tables for README + review_samples.md (train cases only) for bx_pbt_grade.
Reads labels/grade_labels.csv, work/base.pkl, work/mentions.pkl (all train/dev only).  Writes labels/tables/*.csv,
labels/report_tables.md (pasted into README), labels/review_samples.md."""
import os, re, sys
import numpy as np, pandas as pd

G = "/media/daikso/Tony/CT-rate/owl18/bx_pbt_grade"
LAB = G + "/labels"
os.makedirs(LAB + "/tables", exist_ok=True)
L = pd.read_csv(LAB + "/grade_labels.csv", index_col="volume")
B = pd.read_pickle(G + "/work/base.pkl").reindex(L.index)
MT = pd.read_pickle(G + "/work/mentions.pkl")
assert set(L.split) == {"train", "dev"} and L.index.str.startswith("train_").all()
GR = ["確定", "可能", "不確定", "陰性-明確否認", "陰性-沒提到"]
ZH = {"bx": "支氣管擴張", "pbt": "支氣管周圍增厚"}
FULL = {"bx": "bronchiectasis", "pbt": "peribronchial_thickening"}
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))


def md(df):
    cols = [str(c) for c in df.columns]
    s = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for i, r in df.iterrows():
        s.append("| " + " | ".join([str(i)] + [("" if (isinstance(v, float) and np.isnan(v)) else (f"{v:g}" if isinstance(v, float) else str(v))) for v in r.values]) + " |")
    return "\n".join(s)


# ---------------------------------------------------------------- counts + age
for f in ("bx", "pbt"):
    P(f"\n### {ZH[f]}：各級例數（train / dev）\n")
    c = pd.crosstab(L[f + "_grade"], L.split).reindex(GR).fillna(0).astype(int)[["train", "dev"]]
    c["合計"] = c.sum(1)
    c["train 比例"] = (c.train / c.train.sum()).map(lambda x: f"{100 * x:.1f}%")
    c.index.name = "分級"
    P(md(c)); c.to_csv(LAB + f"/tables/{f}_counts.csv")
    P(f"\n{ZH[f]}：陰性-明確否認 的細分（具體否認句 / 整體肺正常句）：" + ", ".join(
        f"{k} {v}" for k, v in L.loc[L[f + "_grade"] == "陰性-明確否認", f + "_neg_detail"].value_counts().items()))
    P(f"\n### {ZH[f]}：各級年齡中位數（IQR）\n")
    rows = []
    for g in GR:
        r = {"分級": g}
        for sp in ("train", "dev"):
            a = L.loc[(L[f + "_grade"] == g) & (L.split == sp), "age"].dropna()
            r[sp] = f"{a.median():.0f}（{a.quantile(.25):.0f}–{a.quantile(.75):.0f}），n={len(a)}" if len(a) else "–"
        rows.append(r)
    a = pd.DataFrame(rows).set_index("分級"); P(md(a)); a.to_csv(LAB + f"/tables/{f}_age.csv")

P("\n### 支氣管擴張 旗標（確定＋可能＋不確定，train+dev）\n")
pos = L[L.bx_grade.isin(["確定", "可能", "不確定"])]
for col, zh in (("bx_traction", "牽引性"), ("bx_morph", "形態"), ("bx_extent", "範圍")):
    t = pd.crosstab(pos[col], pos.bx_grade).reindex(columns=["確定", "可能", "不確定"]).fillna(0).astype(int)
    t.index.name = zh; P(md(t)); P("")
    t.to_csv(LAB + f"/tables/{col}.csv")
pp = L[L.pbt_grade.isin(["確定", "可能"])]
t = pd.crosstab(pp.pbt_with_bx.astype(str), pp.pbt_grade); t.index.name = "pbt_with_bx"
P("### 支氣管周圍增厚 是否伴隨支擴（增厚 確定／可能 者）\n"); P(md(t))

# ---------------------------------------------------------------- crosstab vs v6
REASON_ZH = {}


def disagreement_reason(f, v):
    g = L.at[v, f + "_grade"]; st = L.at[v, "v6st_" + FULL[f]]
    rule = L.at[v, f + "_rule"]
    if rule == "previous_or_resolved":
        return "v2：只寫前次有、本次已消失／消退（或只講前次），判不確定"
    if rule == "dilat_only":
        return "v2：只寫支氣管口徑增加／擴大、沒寫 bronchiectasis，判不確定（遮罩）"
    if rule == "prominent_only":
        return "v2：只寫支氣管血管構造 prominent／evident，判陰性-沒提到"
    q = str(B.at[v, f + "_v6quotes"]).lower()
    ms = MT[(MT.volume == v) & (MT.finding == f)]
    if g.startswith("陰性") and st == "present":
        if f == "pbt" and re.search(r"ground|glass|consolid|infiltr|densit|nodul|opacit|soft tissue|bud|localiz|area|distribut|pneumon", q):
            return "v6 把「支氣管周圍的毛玻璃／浸潤／實質化／結節」等位置描述當成增厚"
        if re.search(r"endobronch", q):
            return "endobronchiolar prominence（細支氣管內），規則不算"
        if f == "pbt" and re.search(r"calib|enlarg|dilat|ectas|ectat", q):
            return "引句其實是支氣管擴大（屬支擴），不是增厚"
        if re.search(r"sept", q) and f == "pbt":
            return "小葉間隔增厚位在支氣管血管周圍，不是支氣管壁增厚"
        if re.search(r"irregular", q):
            return "支氣管壁不規則，沒寫增厚／擴張"
        if f == "bx" and re.search(r"arter|vascular|cavern|cyst|fibrotic ectatic|splint|clarific", q):
            return "引句是血管／空洞／囊狀構造或翻譯怪句，規則不算支擴"
        if len(ms) and ms.neg.all():
            return "規則判為否定句（前次有、本次消失 等）"
        return "規則漏抓（罕見拼字或句型）"
    if g in ("確定", "可能") and st != "present":
        k = set(ms[~ms.neg].kind)
        if "prominent" in k and len(k) == 1:
            return "只寫支氣管血管構造 prominent／evident，v6 不算，規則算「可能」"
        if "dilat" in k and not ({"bx_word", "signet"} & k):
            return "只寫支氣管口徑增加／擴大，v6 沒算，規則算「可能」"
        if ms[~ms.neg].hedge.all():
            return "保留句（? / may / in terms of），v6 判 uncertain 或沒提"
        if st == "absent":
            return "v6 判否認，但規則認為句中另有肯定描述"
        return "v6 沒抓到（如 thick-walled bronchiectasis、mucosal thickening）"
    if g == "陰性-明確否認" and st == "unmentioned":
        return "整體肺正常句（aeration／ventilation normal），v6 這次沒套用"
    if g == "陰性-沒提到" and st == "absent":
        return "v6 把「no mass／nodule／infiltrative lesion」當成否認；依 v6 prompt 本身，這句只涵蓋結節／浸潤／實質化"
    if g == "不確定":
        return "只寫與前次比較的消退／減少"
    return ""


for f in ("bx", "pbt"):
    F = FULL[f]
    P(f"\n### {ZH[f]}：與 v6 交叉表（train+dev，列 = 新分級，欄 = v6）\n")
    v6b = L["v6_" + F].map({1.0: "v6 陽性(1)", 0.0: "v6 陰性(0)"}).fillna("v6 遮罩(uncertain)")
    t = pd.crosstab(L[f + "_grade"], v6b).reindex(GR).fillna(0).astype(int)
    t.index.name = "新分級"; P(md(t)); t.to_csv(LAB + f"/tables/{f}_vs_v6_binary.csv")
    P(f"\n{ZH[f]}：與 v6 五級狀態交叉表\n")
    t2 = pd.crosstab(L[f + "_grade"], L["v6st_" + F]).reindex(GR).fillna(0).astype(int)
    t2.index.name = "新分級"; P(md(t2)); t2.to_csv(LAB + f"/tables/{f}_vs_v6_status.csv")
    pos_new = L[f + "_grade"].isin(["確定", "可能"]); pos_v6 = L["v6_" + F] == 1; neg_v6 = L["v6_" + F] == 0
    P(f"\n- v6 陽性落在 確定＋可能：{int((pos_v6 & pos_new).sum())} / {int(pos_v6.sum())}"
      f"（{100 * (pos_v6 & pos_new).sum() / pos_v6.sum():.1f}%）；v6 陰性落在兩種陰性："
      f"{int((neg_v6 & L[f + '_grade'].str.startswith('陰性')).sum())} / {int(neg_v6.sum())}"
      f"（{100 * (neg_v6 & L[f + '_grade'].str.startswith('陰性')).sum() / neg_v6.sum():.2f}%）")
    dis = L[(pos_v6 & ~pos_new) | (neg_v6 & pos_new) | (L[f + "_grade"] == "不確定")
            | ((L[f + "_grade"] == "陰性-明確否認") & (L["v6st_" + F] == "unmentioned"))
            | ((L[f + "_grade"] == "陰性-沒提到") & (L["v6st_" + F] == "absent"))].copy()
    dis["reason"] = [disagreement_reason(f, v) for v in dis.index]
    dis["v6_quote"] = B.loc[dis.index, f + "_v6quotes"].str.slice(0, 200)
    dis[["split", f + "_grade", f + "_rule", "v6st_" + F, "reason", "v6_quote"]].to_csv(LAB + f"/tables/{f}_v6_disagreements.csv")
    P(f"\n{ZH[f]}：不一致原因（train+dev；每類一例 v6 引句）\n")
    P("| 方向 | 原因 | 例數 | 例子（volume：v6 引句） |\n|---|---|---|---|")
    dis["dir"] = np.where(dis[f + "_grade"].isin(["確定", "可能"]), "v6 陰性 → 新 陽性",
                          np.where(dis[f + "_grade"] == "不確定", "不確定",
                                   np.where(L.loc[dis.index, "v6_" + F] == 1, "v6 陽性 → 新 陰性", "陰性子類別不同")))
    for (d, r), gdf in dis.groupby(["dir", "reason"]):
        v = gdf.index[0]
        ex = str(B.at[v, f + "_v6quotes"])[:150] or "（v6 無引句）"
        if not B.at[v, f + "_v6quotes"]:
            mm = MT[(MT.volume == v) & (MT.finding == f)]
            ex = ("規則句：" + mm.sentence.iloc[0][:150]) if len(mm) else ex
        P(f"| {d} | {r} | {len(gdf)} | {v}：{ex.replace('|', '/')} |")

# ---------------------------------------------------------------- v1 -> v2 changes
V1 = LAB + "/grade_labels_v1.csv"
if os.path.exists(V1):
    L1 = pd.read_csv(V1, index_col="volume").reindex(L.index)
    for f in ("bx", "pbt"):
        P(f"\n### {ZH[f]}：v1 → v2 變動（train+dev，列 = v1，欄 = v2）\n")
        t = pd.crosstab(L1[f + "_grade"], L[f + "_grade"]).reindex(index=GR, columns=GR).fillna(0).astype(int)
        t.index.name = "v1 \\ v2"; P(md(t)); t.to_csv(LAB + f"/tables/{f}_v1_to_v2.csv")
        ch = L.index[L1[f + "_grade"] != L[f + "_grade"]]
        d = pd.DataFrame({"split": L.loc[ch, "split"], "v1": L1.loc[ch, f + "_grade"], "v1_rule": L1.loc[ch, f + "_rule"],
                          "v2": L.loc[ch, f + "_grade"], "v2_rule": L.loc[ch, f + "_rule"]})
        d.to_csv(LAB + f"/tables/{f}_v1_to_v2_changes.csv")
        P(f"\n{ZH[f]}：變動 {len(d)} 例（train {int((d.split == 'train').sum())}、dev {int((d.split == 'dev').sum())}），依 v2 規則：" +
          "，".join(f"{k} {v}" for k, v in d.groupby(["v1", "v2", "v2_rule"]).size().items()))
open(LAB + "/report_tables.md", "w").write("\n".join(out) + "\n")
if "--no-review" in sys.argv:
    print("\n".join(out)); sys.exit(0)
print("\n".join(out))

# ---------------------------------------------------------------- review samples (train only)
RULE_ZH = {"strong": "確定", "plain": "確定", "mild": "可能", "mixed_plain_mild": "可能", "hedge": "可能"}


def reason_zh(f, v):
    g, rule = L.at[v, f + "_grade"], L.at[v, f + "_rule"]
    ms = MT[(MT.volume == v) & (MT.finding == f)]
    pm = ms[~ms.neg]
    if rule == "strong":
        m = pm[pm.strong | (pm.morph != "")].iloc[0]
        what = m.strong_why or m.morph
        what = what.replace("mucus", "黏液栓／分泌物").strip()
        return f"寫出「{what}」（形態或明確程度描述），即使有輕度字眼也判確定。"
    if rule == "plain":
        return "直接寫出" + ("bronchiectasis／bronchiectatic" if f == "bx" else "支氣管周圍／支氣管壁增厚") + "，沒有輕度或保留字眼。"
    if rule == "mixed_plain_mild":
        w = pm[pm.mild].mild_word.iloc[0]
        return f"一句寫「{w}」、另一句（多為結論）只寫病名；以較具體的輕度描述為準，判可能。"
    if rule == "mild":
        m = pm[(pm.mild) | pm.kind.isin(["ectasia", "dilat", "prominent"])].iloc[0]
        if m.mild:
            return f"帶輕度字眼「{m.mild_word}」，判可能。"
        return {"ectasia": "只寫 ectasia（擴張慣用句），沒寫 bronchiectasis，判可能。",
                "dilat": "只寫支氣管擴大／口徑增加，沒寫 bronchiectasis 也沒寫明顯，判可能。",
                "prominent": "只寫支氣管血管構造／支氣管壁 prominent，判可能。"}[m.kind]
    if rule == "hedge":
        return f"有保留字眼「{pm.hedge_word.iloc[0]}」，判可能。"
    if rule == "specific_denial":
        return "報告明確否認：" + ("bronchiectasis" if f == "bx" else "支氣管壁增厚") + " 被否定或寫明本次已消失。"
    if rule == "blanket_normal":
        return "沒有單獨提到此病，但有整體肺正常句（aeration／ventilation normal），依 v6 規則涵蓋所有肺部發現，判明確否認（整體正常句）。"
    if rule == "silent":
        return "報告完全沒提，也沒有整體肺正常句。"
    if rule == "previous_or_regressed_only":
        return "只描述與前次比較已消退／減少，無法判定本次程度，判不確定。"
    return rule


def sents_for(f, v):
    ms = MT[(MT.volume == v) & (MT.finding == f)]
    s = list(dict.fromkeys(ms.sentence))
    if not s and L.at[v, f + "_rule"] == "silent" and str(B.at[v, f + "_v6quotes"]):
        return ["（規則沒抓到相關句；以下為 v6 引句）" + q.strip() for q in str(B.at[v, f + "_v6quotes"]).split("||")][:2]
    if not s and L.at[v, f + "_rule"] == "blanket_normal":
        import importlib; sys.path.insert(0, G + "/src"); R = importlib.import_module("rules")
        s = [x for x in R.sentences(B.at[v, "findings"] + "\n" + B.at[v, "impression"]) if R.BLANKET.search(x)][:1]
    return s[:3]


def flags(f, v):
    if f == "bx":
        if L.at[v, "bx_grade"] in ("確定", "可能", "不確定"):
            return f"traction={L.at[v, 'bx_traction']}; morph={L.at[v, 'bx_morph']}; extent={L.at[v, 'bx_extent']}"
        return "–"
    w = L.at[v, "pbt_with_bx"]
    return f"with_bx={int(w) if pd.notna(w) and str(w) != '' else '–'}"


rng = 20261125
R_out = ["# 支氣管擴張／支氣管周圍增厚 分級標籤：審核樣本\n",
         "只用 train 病例（不含 dev、不含 test_locked）。同一份報告文字只抽一次。每例列出 volume、相關英文原句（只摘相關句）、判定分級與旗標、一句中文理由；"
         "「v6」欄是既有 v6 LLM（Qwen）抽取的狀態，用來找規則與 LLM 不一致的邊界案例（本次沒有新跑 LLM，見 README）。\n",
         "審核方式：在每例最後的「審核：」後面寫 ✓ 或正確分級即可。\n"]
T = L[L.split == "train"].copy()
T = T[~B.loc[T.index, "text_id"].duplicated()]
for f in ("bx", "pbt"):
    F = FULL[f]; used = set()

    def pick(mask, n, strat=None):
        c = T[mask & ~T.index.isin(used)]
        if strat is not None:
            parts = []
            for key, k in strat:
                cc = c[c[f + "_rule"] == key] if not callable(key) else c[key(c)]
                cc = cc[~cc.index.isin([x for p in parts for x in p])]
                parts.append(list(cc.sample(min(k, len(cc)), random_state=rng).index))
            sel = [x for p in parts for x in p]
            if len(sel) < n:
                rest = c[~c.index.isin(sel)]
                sel += list(rest.sample(min(n - len(sel), len(rest)), random_state=rng).index)
        else:
            sel = list(c.sample(min(n, len(c)), random_state=rng).index)
        used.update(sel)
        return sel[:n]

    g = T[f + "_grade"]; st = T["v6st_" + F]; agree_pos = st == "present"
    sec = []
    if f == "bx":
        sec.append(("確定", pick((g == "確定") & agree_pos, 10, [(lambda c: c.bx_traction == "explicit", 2), (lambda c: c.bx_morph.str.contains("cystic|varicose"), 2),
                                                                ("strong", 3), ("plain", 3)])))
        sec.append(("可能", pick((g == "可能") & agree_pos, 15, [(lambda c: c.bx_rule.eq("mild") & B.loc[c.index, "bx_v6quotes"].str.contains("ectasia", case=False), 4),
                                                                ("mild", 6), ("mixed_plain_mild", 3), ("hedge", 2)])))
    else:
        sec.append(("確定", pick((g == "確定") & agree_pos, 10, [("plain", 10)])))
        sec.append(("可能", pick((g == "可能") & agree_pos, 15, [("mild", 9), ("mixed_plain_mild", 3), ("hedge", 2)])))
    sec.append(("明確否認", pick(g == "陰性-明確否認", 5, [("specific_denial", 3), ("blanket_normal", 2)])))
    # 邊界：規則與 v6 LLM 不一致，或剛好在分界上（不確定 / 混合）
    dis_pos = g.isin(["確定", "可能"]) & (st != "present")
    dis_neg = g.str.startswith("陰性") & (st == "present")
    sec.append(("邊界", pick(dis_pos | dis_neg | (g == "不確定") | (T[f + "_rule"] == "mixed_plain_mild"), 10,
                           [(lambda c: c[f + "_grade"] == "不確定", 2), (lambda c: c[f + "_grade"].str.startswith("陰性") & (c["v6st_" + F] == "present"), 4),
                            (lambda c: c[f + "_grade"].isin(["確定", "可能"]) & (c["v6st_" + F] != "present"), 4)])))
    R_out.append(f"\n## {ZH[f]}（{F}）\n")
    k = 0
    for name, ids in sec:
        R_out.append(f"\n### {name}（{len(ids)} 例）\n")
        for v in ids:
            k += 1
            st_v = L.at[v, "v6st_" + F]
            extra = ""
            if name == "邊界":
                gg = L.at[v, f + "_grade"]
                why = "規則判不確定" if gg == "不確定" else ("規則與 v6 不一致" if (gg.startswith("陰性") == (st_v == "present")) else "落在分界（同時有病名與輕度字眼）")
                extra = f"；邊界原因：{why}" + (f"（{disagreement_reason(f, v)}）" if why == "規則與 v6 不一致" else "")
            R_out.append(f"**{k}. {v}** — 分級：**{L.at[v, f + '_grade']}**（規則 {L.at[v, f + '_rule']}）；旗標：{flags(f, v)}；v6：{st_v}{extra}\n")
            for s in sents_for(f, v):
                R_out.append(f"> {s}\n")
            R_out.append(f"- 理由：{reason_zh(f, v)}\n- 審核：\n")
open(LAB + "/review_samples.md", "w").write("\n".join(R_out))
print("review samples written", LAB + "/review_samples.md")
